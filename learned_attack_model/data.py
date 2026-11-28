"""The features of one role (fit, dev, test or validation), read from the feature stores. Only the step differences
(`<vector>_delta`) are cached on disk; everything else is read from the chunks on each run.

    data = load_for_run(cfg, model)      # {role: FeatureData} with exactly the run's pools, blocks and scalars

Stores (roots: `feature_dirs` in config.json; folders <root>/<model>/<split>_<eval_set>/ with meta.json + chunk_*.npz):
    hidden        pooled hidden vectors per (file, block): mean_pool, weighted_pool, last_token
                  + `<vector>_delta` of each of them: step t = h(blocks[t]) - h(blocks[t-1]) over the run's blocks,
                  step 0 = 0, in the store's dtype; built on first use and cached per (split, vector, blocks) as
                  <root>/<model>/derived/<split>_<eval_set>_<vector>_delta_b<blocks>.npy (+ _ids.npz)
    logit_lens    per-token signals -> scalars loss_mean, loss_mink, loss_std, entropy_mean, minkpp
    block_change  per-token signals -> scalars norm_mean, step_mean, cos_mean
A scalar store is read only when the run asks for one of its scalars. Labels come from the partitions (fit, dev,
test = the labelled validation rows); the validation role (every validation row, the submission) gets none.
"""
from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from filelock import FileLock
from numpy.lib.format import open_memmap

from utilities.config import get_seed
from utilities.feature_store import FeatureStore, feature_dirs, store_dir
from utilities.model import model_name
from utilities.splits import load_partition_ids

log = logging.getLogger(__name__)
ROLES = ("fit", "dev", "test", "validation")
STORE_SPLIT = {"fit": "fit", "dev": "dev", "test": "validation", "validation": "validation"}  # role -> store folder
PARTITION = {"fit": "fit", "dev": "dev", "test": "test"}  # role -> partition of its labels (validation: unlabelled)
K = 0.2  # fraction of tokens for the Min-K% style scalars
DELTA_SUFFIX = "_delta"  # pool name <vector>_delta = step differences of a stored vector


def _k_mean(a, frac, largest):
    # Mean of the `frac` largest (or smallest) values over tokens (axis 0); a is [tokens, blocks].
    k = max(1, int(len(a) * frac))
    a = np.sort(a, axis=0)
    return (a[-k:] if largest else a[:k]).mean(axis=0)


def _minkpp(r):
    z = (-r["logit_lens/nll"] + r["logit_lens/entropy"]) / np.maximum(r["logit_lens/logp_std"], 1e-2)
    return _k_mean(z, K, largest=False)


# Scalar features: name -> (store, one value per stored block from a per-token record of float32 arrays)
SCALAR_POOLS = {
    "loss_mean": ("logit_lens", lambda r: r["logit_lens/nll"].mean(0)),
    "loss_mink": ("logit_lens", lambda r: _k_mean(r["logit_lens/nll"], K, largest=True)),
    "loss_std": ("logit_lens", lambda r: r["logit_lens/nll"].std(0)),
    "entropy_mean": ("logit_lens", lambda r: r["logit_lens/entropy"].mean(0)),
    "minkpp": ("logit_lens", _minkpp),
    "norm_mean": ("block_change", lambda r: np.log(r["block_change/norm"].mean(0))),
    "step_mean": ("block_change", lambda r: r["block_change/step"].mean(0)),
    "cos_mean": ("block_change", lambda r: r["block_change/cos"].mean(0)),
}


def select_layers(L: int, n: int) -> list:
    """n blocks evenly by relative depth, 1-based: ceil(i*L/n) for i = 1..n (all blocks if n >= L)."""
    return list(range(1, L + 1)) if n >= L else [-(-i * L // n) for i in range(1, n + 1)]


@dataclass
class FeatureData:
    """One role's features. Rows are files; steps are the run's blocks (ascending, 1-based).

    hid:   pool -> [files, N, H] in the store's dtype
    x:     [files, N, F] float32 scalars, columns `scalar_names` (NaN where a store lacks a block), or None
    valid: bool [files], the file has a record in every store read (files under 2 tokens get NaN scores)
    y:     bool [files] membership labels, or None (the validation role)
    """
    ids: np.ndarray
    blocks: list
    hid: dict
    x: np.ndarray | None
    scalar_names: list
    valid: np.ndarray
    y: np.ndarray | None

    def __len__(self):
        return len(self.ids)

    @property
    def inputs(self):
        return {"pools": list(self.hid), "scalars": list(self.scalar_names), "blocks": list(self.blocks)}

    def batch(self, rows):
        # (hid [b, N, P*H] with the pools side by side, x [b, N, F] or None) of `rows` (an index array or a slice)
        h = np.concatenate([a[rows] for a in self.hid.values()], axis=-1)
        return h, (None if self.x is None else self.x[rows])


def _store(root, model, split, eval_set):
    store = FeatureStore(store_dir(root, model_name(model), split, eval_set))
    if store.meta is None:
        raise FileNotFoundError(f"No feature store at {store.root}")
    return store


def stored_blocks(meta):
    # (1-based blocks held in a store, L) from its meta.json.
    L = meta.get("model_config", {}).get("num_hidden_layers")
    n = meta.get("n_layers", "all")
    return (list(range(1, L + 1)) if n in (None, "all") else select_layers(L, int(n))), int(L)


def delta_base(pool):
    # The stored vector a pool is computed from: mean_pool_delta -> mean_pool; a stored vector -> None.
    return pool[:-len(DELTA_SUFFIX)] if pool.endswith(DELTA_SUFFIX) else None


def _delta_paths(hstore, vector, blocks):
    # (array, ids) cache files of <vector>_delta at `blocks`, next to the store's folder: <root>/<model>/derived/
    stem = hstore.root.parent / "derived" / f"{hstore.root.name}_{vector}{DELTA_SUFFIX}_b{'-'.join(map(str, blocks))}"
    return stem.with_name(stem.name + ".npy"), stem.with_name(stem.name + "_ids.npz")


def _cached_delta(arr_path, ids_path, store_ids):
    # The cached array (memmap) if it holds exactly the store's files in the store's order, else None.
    if not (arr_path.exists() and ids_path.exists()):
        return None
    with np.load(ids_path) as f:
        if not np.array_equal(f["ids"], store_ids):
            return None
    return np.load(arr_path, mmap_mode="r")


def delta_array(hstore, vector, blocks, cols, store_ids):
    """[files, N, H] memmap of `vector`'s step differences at `blocks` for every file of `hstore`, in chunk order.

    Step t = h(blocks[t]) - h(blocks[t-1]) (computed in float32), step 0 = 0, NaN rows for files without a record;
    stored in the vector's own dtype. Built once and cached (see the module doc); rebuilt when the store's files
    change. A file lock lets parallel jobs share one build.
    """
    arr_path, ids_path = _delta_paths(hstore, vector, blocks)
    arr = _cached_delta(arr_path, ids_path, store_ids)
    if arr is not None:
        return arr
    arr_path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(f"{arr_path}.lock"):
        arr = _cached_delta(arr_path, ids_path, store_ids)  # another job may have built it while we waited
        if arr is not None:
            return arr
        ids_path.unlink(missing_ok=True)  # the ids file marks a complete cache: remove it before rewriting the array
        t0, key, out, i = time.time(), f"{vector}/hidden", None, 0
        tmp = arr_path.with_name(arr_path.name + ".tmp")
        for path in hstore.chunk_paths():
            with np.load(path) as c:
                data, offsets, ok = c[key + "__data"], c[key + "__offsets"], c["valid"]
                if out is None:
                    out = open_memmap(tmp, mode="w+", dtype=data.dtype, shape=(len(store_ids), len(blocks), data.shape[1]))
                d = np.full((len(ok), len(blocks), data.shape[1]), np.nan, np.float32)
                h = data[offsets[:-1][ok][:, None] + cols[None, :]].astype(np.float32)  # [valid files, N, H]
                d[ok] = 0.0
                d[ok, 1:] = h[:, 1:] - h[:, :-1]
                out[i:i + len(ok)] = d
                i += len(ok)
        if i != len(store_ids):
            raise RuntimeError(f"{hstore.root}: chunks changed while building {arr_path.name}")
        out.flush()
        del out
        os.replace(tmp, arr_path)
        tmp_ids = ids_path.with_name(ids_path.name + ".tmp.npz")
        np.savez(tmp_ids, ids=store_ids)
        os.replace(tmp_ids, ids_path)  # written last: marks the cache complete
        log.info("cached %s%s of %s (%d files, blocks %s) in %.0fs -> %s", vector, DELTA_SUFFIX, hstore.root.name,
                 len(store_ids), blocks, time.time() - t0, arr_path)
    return np.load(arr_path, mmap_mode="r")


def load_for_run(cfg, model, roles=ROLES, eval_set="all", fit_limit=None) -> dict:
    """{role: FeatureData} with exactly the pools, blocks and scalars of run config `cfg`.

    inputs.pools None = every vector of the hidden store (`<vector>_delta` only when named); inputs.scalars None = every logit_lens scalar; inputs.blocks
    None / "all" = every block of the hidden store, an int N = select_layers(L, N), or a list of 1-based blocks.
    fit_limit: train on a random subset of fit (seed: the config's seed).
    """
    dirs = feature_dirs()
    hmeta = _store(dirs["hidden"], model, STORE_SPLIT[roles[0]], eval_set).meta
    stored, L = stored_blocks(hmeta)
    pools = hmeta["features"] if cfg.inputs.pools is None else cfg.inputs.pools
    scalars = ([n for n, (s, _) in SCALAR_POOLS.items() if s == "logit_lens"] if cfg.inputs.scalars is None
               else cfg.inputs.scalars)
    unknown = ([p for p in pools if (delta_base(p) or p) not in hmeta["features"]]
               + [s for s in scalars if s not in SCALAR_POOLS])
    if unknown:
        raise ValueError(f"unknown inputs {unknown}: pools {hmeta['features']} (+ {DELTA_SUFFIX} of each), "
                         f"scalars {list(SCALAR_POOLS)}")
    b = cfg.inputs.blocks
    blocks = stored if b is None else select_layers(L, b) if isinstance(b, int) else sorted(b)
    missing = [x for x in blocks if x not in stored]
    if missing:
        raise ValueError(f"blocks {missing} are not in the hidden store (it holds {stored})")
    seed = get_seed()
    out = {}
    for role in roles:
        d = out[role] = _load_role(role, model, dirs, eval_set, pools, blocks, scalars, fit_limit, seed)
        log.info("%-10s %6d files (%s), no record %d, blocks %s, pools %s (%.2f GB), scalars %s", role, len(d),
                 "unlabelled" if d.y is None else f"members {d.y.mean():.1%}", (~d.valid).sum(), blocks, pools,
                 sum(a.nbytes for a in d.hid.values()) / 2 ** 30, scalars)
    return out


def _load_role(role, model, dirs, eval_set, pools, blocks, scalars, fit_limit, seed):
    split = STORE_SPLIT[role]
    hstore = _store(dirs["hidden"], model, split, eval_set)
    stored, _ = stored_blocks(hstore.meta)
    cols = np.asarray([stored.index(b) for b in blocks])

    labels = None
    if role != "validation":
        labels = load_partition_ids(PARTITION[role])["membership"].dropna()
        if role == "fit" and fit_limit and fit_limit < len(labels):  # a random subset (the notebooks' FIT_LIMIT)
            labels = labels.iloc[np.sort(np.random.default_rng(seed).choice(len(labels), fit_limit, replace=False))]

    # stored vectors, chunk by chunk: keep the wanted files and blocks
    stored_pools = [p for p in pools if delta_base(p) is None]
    ids, valid, pos, store_ids, hid, n = [], [], [], [], {p: [] for p in stored_pools}, 0
    for path in hstore.chunk_paths():
        with np.load(path) as c:
            chunk_ids = c["sample_ids"]
            store_ids.append(chunk_ids)
            n += len(chunk_ids)
            keep = np.ones(len(chunk_ids), bool) if labels is None else np.isin(chunk_ids, labels.index)
            if not keep.any():
                continue
            rows = np.flatnonzero(keep)
            ok = c["valid"][rows]
            ids.append(chunk_ids[rows])
            valid.append(ok)
            pos.append(n - len(chunk_ids) + rows)  # rows in the store's file order (the delta caches)
            for p in stored_pools:
                data, offsets = c[f"{p}/hidden__data"], c[f"{p}/hidden__offsets"]
                h = np.full((len(rows), len(blocks), data.shape[1]), np.nan, data.dtype)
                h[ok] = data[offsets[rows[ok]][:, None] + cols[None, :]]  # a file's rows are its stored blocks
                hid[p].append(h)
    ids, valid, pos = np.concatenate(ids), np.concatenate(valid), np.concatenate(pos)
    hid = {p: np.concatenate(v) for p, v in hid.items()}
    store_ids = np.concatenate(store_ids)
    for p in pools:  # step differences, from their disk caches
        if delta_base(p) is not None:
            hid[p] = np.asarray(delta_array(hstore, delta_base(p), blocks, cols, store_ids)[pos])
    hid = {p: hid[p] for p in pools}  # the run's pool order
    if labels is not None and len(ids) < len(labels):
        log.warning("%s: %d of the partition's files are not in the hidden store", role, len(labels) - len(ids))

    # scalars, from the per-token store(s) they come from
    x = None
    if scalars:
        x = np.full((len(ids), len(blocks), len(scalars)), np.nan, np.float32)
        row_of = {sample_id: i for i, sample_id in enumerate(ids)}
        for kind in dict.fromkeys(SCALAR_POOLS[s][0] for s in scalars):
            store = _store(dirs[kind], model, split, eval_set)
            s_blocks, _ = stored_blocks(store.meta)
            have = [t for t, b in enumerate(blocks) if b in s_blocks]
            s_cols = [s_blocks.index(blocks[t]) for t in have]
            names = [(f, s) for f, s in enumerate(scalars) if SCALAR_POOLS[s][0] == kind]
            seen = np.zeros(len(ids), bool)
            for sample_id, record in store.iter_records(ids=row_of):
                i = row_of[sample_id]
                seen[i] = record is not None
                if record is not None:
                    r = {k: v.astype(np.float32) for k, v in record.items()}
                    for f, s in names:
                        x[i, have, f] = SCALAR_POOLS[s][1](r)[s_cols]
            valid &= seen  # a file needs a record in every store read
    y = None if labels is None else (labels.loc[ids] == "member").to_numpy()
    return FeatureData(ids=ids, blocks=list(blocks), hid=hid, x=x, scalar_names=list(scalars), valid=valid, y=y)
