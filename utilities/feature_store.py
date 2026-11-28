"""Feature store: per-file records of numpy arrays, saved in chunks, one folder per (model, split, eval set).

Layout: <store root>/<model>/<split>_<eval_set>/ (the roots: `feature_dirs` in config.json, one per store)
    meta.json          settings the records were made with (checked when a run resumes)
    chunk_00000.npz    many files per chunk

A record is a dict {name: array} (first axis may differ per file, e.g. tokens; the other axes and the
dtype must match within a chunk), or None for a file with nothing to store (e.g. under 2 tokens). A
chunk holds `sample_ids`, `valid` (record not None) and, per name, `<name>__data` (the files' arrays
concatenated on axis 0) and `<name>__offsets` (n_files + 1). Chunks are written to a .tmp file and then
renamed, so a crash never leaves a half-written chunk; readers ignore *.tmp. No labels are stored.
"""
import json
import logging
import os
from pathlib import Path
from typing import Iterable, Iterator, Optional

import numpy as np

from .config import CONFIG_PATH, load_config
from .utils import PROJECT_ROOT

logger = logging.getLogger(__name__)

META_FILE = "meta.json"
DATA, OFFSETS = "__data", "__offsets"


STORES = ("hidden", "logit_lens", "block_change")
# which store each extractor feature belongs to; a new kind of feature needs an entry here and in feature_dirs
FEATURE_STORE = {"logit_lens": "logit_lens", "block_change": "block_change", "mean_pool": "hidden",
                 "weighted_pool": "hidden", "last_token": "hidden"}


def feature_dirs(config_path: Path = CONFIG_PATH) -> dict:
    """{"hidden" | "logit_lens" | "block_change": store root} from `feature_dirs` in config.json (relative paths
    resolve against the project root)."""
    dirs = load_config(Path(config_path)).get("feature_dirs") or {}
    missing = [k for k in STORES if not dirs.get(k)]
    if missing:
        raise ValueError(f"set feature_dirs.{missing[0]} in config.json (see config.example.json); missing: {missing}")
    out = {}
    for kind in STORES:
        p = Path(dirs[kind]).expanduser()
        out[kind] = p if p.is_absolute() else PROJECT_ROOT / p
    return out


def store_dir(root: Path, model: str, split: str, eval_set: str) -> Path:
    return Path(root) / model / f"{split}_{eval_set}"


class FeatureStore:
    """One store folder: meta, chunks, done ids, reading and writing."""

    def __init__(self, root: Path):
        self.root = Path(root)

    @property
    def meta(self) -> Optional[dict]:
        path = self.root / META_FILE
        return json.loads(path.read_text()) if path.exists() else None

    def write_meta(self, meta: dict) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        _atomic_write(self.root / META_FILE, lambda f: f.write(json.dumps(meta, indent=2, default=str).encode()))

    def check_meta(self, expected: dict) -> list:
        """Keys whose stored value differs from `expected` (a JSON round trip makes tuples equal lists)."""
        stored = self.meta or {}
        expected = json.loads(json.dumps(expected, default=str))
        return [k for k, v in expected.items() if k in stored and stored[k] != v]

    def chunk_paths(self) -> list:
        return sorted(self.root.glob("chunk_*.npz"))

    def done_ids(self) -> set:
        done = set()
        for path in self.chunk_paths():
            with np.load(path, allow_pickle=False) as chunk:
                done.update(chunk["sample_ids"].tolist())
        return done

    def clear(self) -> None:
        """Delete every chunk and the meta (for --overwrite)."""
        for path in self.chunk_paths() + list(self.root.glob("*.tmp")):
            path.unlink()
        (self.root / META_FILE).unlink(missing_ok=True)

    def write_chunk(self, ids: list, records: list) -> Path:
        """Save one chunk of (id, record) pairs; returns its path."""
        arrays = {"sample_ids": np.asarray(ids, dtype=str),
                  "valid": np.asarray([r is not None for r in records], dtype=bool)}
        names = sorted({name for r in records if r is not None for name in r})
        for name in names:
            parts = []
            for sample_id, record in zip(ids, records):
                if record is not None and name not in record:
                    raise ValueError(f"Record of {sample_id} has no {name!r} (other records do)")
                parts.append(np.asarray(record[name]) if record is not None else None)
            template = next(p for p in parts if p is not None)
            empty = np.zeros((0,) + template.shape[1:], dtype=template.dtype)
            parts = [empty if p is None else np.atleast_1d(p) for p in parts]
            arrays[name + DATA] = np.concatenate(parts, axis=0)
            arrays[name + OFFSETS] = np.concatenate([[0], np.cumsum([len(p) for p in parts])]).astype(np.int64)
        self.root.mkdir(parents=True, exist_ok=True)
        existing = [int(p.stem.split("_")[1]) for p in self.chunk_paths()]
        path = self.root / f"chunk_{(max(existing) + 1) if existing else 0:05d}.npz"
        _atomic_write(path, lambda f: np.savez(f, **arrays))
        return path

    def iter_records(self, ids: Optional[Iterable[str]] = None) -> Iterator[tuple]:
        """(sample_id, record or None) in chunk order; only `ids` if given (ids not stored are skipped)."""
        wanted = set(ids) if ids is not None else None
        for path in self.chunk_paths():
            with np.load(path, allow_pickle=False) as chunk:
                names = [k[:-len(DATA)] for k in chunk.files if k.endswith(DATA)]
                data = {n: (chunk[n + DATA], chunk[n + OFFSETS]) for n in names}
                for i, (sample_id, valid) in enumerate(zip(chunk["sample_ids"].tolist(), chunk["valid"])):
                    if wanted is not None and sample_id not in wanted:
                        continue
                    yield sample_id, ({n: d[o[i]:o[i + 1]] for n, (d, o) in data.items()} if valid else None)


class ChunkWriter:
    """Buffers records and writes a chunk every `files_per_chunk` files (and on close)."""

    def __init__(self, store: FeatureStore, files_per_chunk: int = 256):
        self.store, self.files_per_chunk = store, files_per_chunk
        self.ids, self.records, self.written = [], [], []

    def add(self, ids, records) -> None:
        self.ids += list(ids)
        self.records += list(records)
        if len(self.ids) >= self.files_per_chunk:
            self.flush()

    def flush(self) -> None:
        if self.ids:
            self.written.append(self.store.write_chunk(self.ids, self.records))
            self.ids, self.records = [], []

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.flush()  # also on an exception: what was extracted is kept


def _atomic_write(path: Path, write) -> None:
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "wb") as f:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
