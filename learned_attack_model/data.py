"""The features of one role (fit, dev, test or validation), read straight from the feature stores. Nothing is cached:
each run reads the chunks it needs.

    data = load_for_run(cfg, model)      # {role: FeatureData} with exactly the run's pools, blocks and scalars

Stores (roots: `feature_dirs` in config.json; folders <root>/<model>/<split>_<eval_set>/ with meta.json + chunk_*.npz):
    hidden        pooled hidden vectors per (file, block): mean_pool, weighted_pool, last_token
    logit_lens    per-token signals -> scalars loss_mean, loss_mink, loss_std, entropy_mean, minkpp
    block_change  per-token signals -> scalars norm_mean, step_mean, cos_mean
A scalar store is read only when the run asks for one of its scalars. Labels come from the partitions (fit, dev,
test = the labelled validation rows); the validation role (every validation row, the submission) gets none.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from utilities.config import CONFIG_PATH, get_seed
from utilities.feature_store import FeatureStore, feature_dirs, store_dir
from utilities.model import model_name
from utilities.splits import load_partition_ids

log = logging.getLogger(__name__)
ROLES = ("fit", "dev", "test", "validation")
STORE_SPLIT = {"fit": "fit", "dev": "dev", "test": "validation", "validation": "validation"}  # role -> store folder
PARTITION = {"fit": "fit", "dev": "dev", "test": "test"}  # role -> partition of its labels (validation: unlabelled)
K = 0.2  # fraction of tokens for the Min-K% style scalars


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


def load_for_run(cfg, model, roles=ROLES, eval_set="all", fit_limit=None, config_path=CONFIG_PATH) -> dict:
    """{role: FeatureData} with exactly the pools, blocks and scalars of run config `cfg`.

    inputs.pools None = every pool of the hidden store; inputs.scalars None = every logit_lens scalar; inputs.blocks
    None / "all" = every block of the hidden store, an int N = select_layers(L, N), or a list of 1-based blocks.
    fit_limit: train on a random subset of fit (seed: the config's seed).
    """
    dirs = feature_dirs(config_path)
    hmeta = _store(dirs["hidden"], model, STORE_SPLIT[roles[0]], eval_set).meta
    stored, L = stored_blocks(hmeta)
    pools = hmeta["features"] if cfg.inputs.pools is None else cfg.inputs.pools
    scalars = ([n for n, (s, _) in SCALAR_POOLS.items() if s == "logit_lens"] if cfg.inputs.scalars is None
               else cfg.inputs.scalars)
    unknown = [p for p in pools if p not in hmeta["features"]] + [s for s in scalars if s not in SCALAR_POOLS]
    if unknown:
        raise ValueError(f"unknown inputs {unknown}: pools {hmeta['features']}, scalars {list(SCALAR_POOLS)}")
    b = cfg.inputs.blocks
    blocks = stored if b is None else select_layers(L, b) if isinstance(b, int) else sorted(b)
    missing = [x for x in blocks if x not in stored]
    if missing:
        raise ValueError(f"blocks {missing} are not in the hidden store (it holds {stored})")
    seed = get_seed(config_path)
    out = {}
    for role in roles:
        d = out[role] = _load_role(role, model, dirs, eval_set, pools, blocks, scalars, fit_limit, seed, config_path)
        log.info("%-10s %6d files (%s), no record %d, blocks %s, pools %s (%.2f GB), scalars %s", role, len(d),
                 "unlabelled" if d.y is None else f"members {d.y.mean():.1%}", (~d.valid).sum(), blocks, pools,
                 sum(a.nbytes for a in d.hid.values()) / 2 ** 30, scalars)
    return out


def _load_role(role, model, dirs, eval_set, pools, blocks, scalars, fit_limit, seed, config_path):
    split = STORE_SPLIT[role]
    hstore = _store(dirs["hidden"], model, split, eval_set)
    stored, _ = stored_blocks(hstore.meta)
    cols = np.asarray([stored.index(b) for b in blocks])

    labels = None
    if role != "validation":
        labels = load_partition_ids(PARTITION[role], config_path=config_path)["membership"].dropna()
        if role == "fit" and fit_limit and fit_limit < len(labels):  # a random subset (the notebooks' FIT_LIMIT)
            labels = labels.iloc[np.sort(np.random.default_rng(seed).choice(len(labels), fit_limit, replace=False))]

    # hidden vectors, chunk by chunk: keep the wanted files and blocks
    ids, valid, hid = [], [], {p: [] for p in pools}
    for path in hstore.chunk_paths():
        with np.load(path) as c:
            chunk_ids = c["sample_ids"]
            keep = np.ones(len(chunk_ids), bool) if labels is None else np.isin(chunk_ids, labels.index)
            if not keep.any():
                continue
            rows = np.flatnonzero(keep)
            ok = c["valid"][rows]
            ids.append(chunk_ids[rows])
            valid.append(ok)
            for p in pools:
                data, offsets = c[f"{p}/hidden__data"], c[f"{p}/hidden__offsets"]
                h = np.full((len(rows), len(blocks), data.shape[1]), np.nan, data.dtype)
                h[ok] = data[offsets[rows[ok]][:, None] + cols[None, :]]  # a file's rows are its stored blocks
                hid[p].append(h)
    ids, valid = np.concatenate(ids), np.concatenate(valid)
    hid = {p: np.concatenate(v) for p, v in hid.items()}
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
