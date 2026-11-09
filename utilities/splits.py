"""Partitions of the Poisoned Chalice data, one CSV of sample ids each in <cache_dir>/splits/.

Local experiments (train attacks on fit, select on dev, report on test):
- test: every labelled row of the HF validation split (2,500).
- dev:  rows of the HF train split with the same count per (language, membership) as test.
- fit:  the rest of the HF train split (46,540).
Stage 2 / final notebook only (never used locally):
- calib: up to CALIB_MAX_PER_STRATUM rows per (language, membership) from train + labelled
  validation. Rows carry a `rank`; rank < K gives K per stratum, nested (K=50 is inside K=100).

Rows are picked inside each (language, membership) stratum in the order of
sha256(f"{salt}:{sample_id}"), with the global seed (`seed` in config.json) in the salt, so a
build is deterministic and independent of the dataset's row order. The final deliverable is not
a partition: attacks score all 5,000 validation rows (`--split validation`).

Build or check the files: python -m utilities.splits [--overwrite]
"""
import argparse
import hashlib
import logging
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd

from .config import CONFIG_PATH, get_path_setting, get_seed
from .data import LANGUAGES, load_hf_token, load_split
from .log import setup_logging
from .utils import OUTPUT_DIR

logger = logging.getLogger(__name__)

PARTITIONS = ("fit", "dev", "test")
HF_SPLIT_OF = {"test": "validation", "dev": "train", "fit": "train"}
STRATUM = ["language", "membership"]
CALIB_MAX_PER_STRATUM = 500
CALIB_DEFAULT_K = 50


def splits_dir(cache_dir: Optional[Path] = None, config_path: Path = CONFIG_PATH) -> Path:
    """<cache_dir>/splits: the given cache_dir, else cache_dir from config.json (default .cache)."""
    if cache_dir is None:
        cache_dir = get_path_setting("cache_dir", ".cache", config_path)
    return Path(cache_dir) / "splits"


def partition_path(name: str, seed: int, directory: Path) -> Path:
    return Path(directory) / f"{name}_seed{seed}.csv"


def hash_key(sample_id: str, salt: str) -> str:
    return hashlib.sha256(f"{salt}:{sample_id}".encode()).hexdigest()


def _labelled(df: pd.DataFrame) -> pd.DataFrame:
    return df.loc[df["membership"].notna(), ["language", "membership"]]


def stratified_pick(df: pd.DataFrame, counts: dict, salt: str) -> pd.DataFrame:
    """The first n rows by hash of every (language, membership) stratum in `counts` ({stratum: n}).

    Returns [language, membership, rank] indexed by sample_id, ordered by (language, membership, rank).
    """
    keyed = _labelled(df)
    keyed = keyed.assign(_key=[hash_key(i, salt) for i in keyed.index])
    parts = []
    for (language, membership), n in sorted(counts.items()):
        group = keyed[(keyed["language"] == language) & (keyed["membership"] == membership)]
        if not 0 <= n <= len(group):
            raise ValueError(f"Cannot pick {n} rows from stratum ({language}, {membership}) of {len(group)}")
        group = group.rename_axis("sample_id").reset_index().sort_values(["_key", "sample_id"]).head(n)
        parts.append(group.assign(rank=range(n)).set_index("sample_id"))
    return pd.concat(parts)[["language", "membership", "rank"]]


def build_partitions(train: pd.DataFrame, validation: pd.DataFrame, seed: int) -> dict:
    """{test, dev, fit: DataFrame[language, membership] indexed by sample_id}."""
    test = _labelled(validation).sort_values(STRATUM, kind="stable")
    counts = test.groupby(STRATUM).size().to_dict()
    dev = stratified_pick(train, counts, f"dev:{seed}")[["language", "membership"]]
    fit = _labelled(train).drop(index=dev.index).sort_values(STRATUM, kind="stable")
    return {"test": test, "dev": dev, "fit": fit}


def build_calib(train: pd.DataFrame, validation: pd.DataFrame, seed: int,
                max_per_stratum: int = CALIB_MAX_PER_STRATUM) -> pd.DataFrame:
    """Up to max_per_stratum rows per stratum of train + labelled validation, ranked (nested by rank)."""
    pool = pd.concat([_labelled(train), _labelled(validation)])
    sizes = pool.groupby(STRATUM).size()
    return stratified_pick(pool, {k: min(max_per_stratum, n) for k, n in sizes.items()}, f"calib:{seed}")


def check_partitions(parts: dict, train: pd.DataFrame, validation: pd.DataFrame) -> list:
    """Problems with a build (empty list = fine)."""
    test, dev, fit = parts["test"], parts["dev"], parts["fit"]
    problems = []
    if set(test.index) != set(_labelled(validation).index):
        problems.append("test is not exactly the labelled validation rows")
    if not dev.groupby(STRATUM).size().equals(test.groupby(STRATUM).size()):
        problems.append("dev counts per (language, membership) differ from test")
    if set(dev.index) & set(fit.index):
        problems.append("dev and fit overlap")
    if set(dev.index) | set(fit.index) != set(_labelled(train).index):
        problems.append("dev + fit is not the labelled train split")
    if set(test.index) & (set(dev.index) | set(fit.index)):
        problems.append("test overlaps dev or fit")
    return problems


def _read(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: build it with `python -m utilities.splits`")
    return pd.read_csv(path, index_col="sample_id", dtype={"language": str, "membership": str})


def load_partition_ids(name: str, seed: Optional[int] = None, config_path: Path = CONFIG_PATH,
                       cache_dir: Optional[Path] = None) -> pd.DataFrame:
    """[language, membership] of partition `name` (fit, dev, test), indexed by sample_id."""
    if name not in PARTITIONS:
        raise ValueError(f"Unknown partition {name!r}; expected one of {PARTITIONS}")
    seed = get_seed(config_path) if seed is None else seed
    return _read(partition_path(name, seed, splits_dir(cache_dir, config_path)))


def load_calib_ids(k: int = CALIB_DEFAULT_K, seed: Optional[int] = None,
                   config_path: Path = CONFIG_PATH, cache_dir: Optional[Path] = None) -> pd.DataFrame:
    """[language, membership, rank] of the calib rows with rank < k (k per stratum)."""
    if not 1 <= k <= CALIB_MAX_PER_STRATUM:
        raise ValueError(f"k must be in 1..{CALIB_MAX_PER_STRATUM}, got {k}")
    seed = get_seed(config_path) if seed is None else seed
    calib = _read(partition_path("calib", seed, splits_dir(cache_dir, config_path)))
    return calib[calib["rank"] < k]


def load_partition(name: str, languages: Iterable[str], cache_dir: Path, token: Optional[str] = None,
                   sample_limit: Optional[int] = None, seed: Optional[int] = None,
                   config_path: Path = CONFIG_PATH) -> pd.DataFrame:
    """The HF rows (content included) of partition `name`, in the HF split's row order.

    The partition ids come from <cache_dir>/splits. Rows are filtered to those ids first, then
    `sample_limit` keeps the first rows per language. Without a limit every id of the requested
    languages must be found, or ValueError.
    """
    languages = list(languages)
    ids = load_partition_ids(name, seed, config_path, cache_dir)
    ids = ids[ids["language"].isin(languages)]
    frame = load_split(languages, HF_SPLIT_OF[name], cache_dir, token, sample_limit, ids=ids.index)
    if sample_limit is None and len(frame) != len(ids):
        raise ValueError(f"Partition {name!r}: found {len(frame):,} of its {len(ids):,} rows for {languages} in the "
                         f"{HF_SPLIT_OF[name]} split; the id files may come from another dataset version "
                         "(rebuild them with `python -m utilities.splits --overwrite`)")
    return frame


def _write_or_check(frame: pd.DataFrame, path: Path, overwrite: bool) -> bool:
    """Write `frame` to `path` if missing or --overwrite; else compare. Returns False if it differs."""
    if path.exists() and not overwrite:
        if _read(path).equals(frame.astype({c: str for c in ("language", "membership")})):
            logger.info("%s is up to date (%s rows)", path, f"{len(frame):,}")
            return True
        logger.error("%s differs from a fresh build; pass --overwrite to replace it", path)
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, lineterminator="\n")
    logger.info("Wrote %s (%s rows)", path, f"{len(frame):,}")
    return True


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Build or check the test/dev/fit/calib id files in <cache_dir>/splits.")
    p.add_argument("--overwrite", action="store_true", help="rewrite all four files from a fresh build")
    p.add_argument("--config", type=Path, default=CONFIG_PATH)
    p.add_argument("--cache-dir", type=Path, default=None,
                   help="dataset cache; the files go to <cache-dir>/splits (default: cache_dir in --config, else .cache)")
    args = p.parse_args(argv)
    seed = get_seed(args.config)
    setup_logging(OUTPUT_DIR / "Logs" / f"splits_seed{seed}.log")
    cache_dir = args.cache_dir or get_path_setting("cache_dir", ".cache", args.config)
    token = load_hf_token(args.config)
    directory = splits_dir(cache_dir)
    logger.info("Seed %d (config %s); writing to %s", seed, args.config, directory)

    train = load_split(LANGUAGES, "train", cache_dir, token)
    validation = load_split(LANGUAGES, "validation", cache_dir, token)
    parts = build_partitions(train, validation, seed)
    problems = check_partitions(parts, train, validation)
    if problems:
        for problem in problems:
            logger.error("Check failed: %s", problem)
        return 1
    parts["calib"] = build_calib(train, validation, seed)

    table = pd.DataFrame({name: frame.groupby(STRATUM).size() for name, frame in parts.items()})
    logger.info("Rows per (language, membership):\n%s", table.to_string())
    logger.info("Totals: %s", ", ".join(f"{name} {len(frame):,}" for name, frame in parts.items()))
    ok = [_write_or_check(frame, partition_path(name, seed, directory), args.overwrite)
          for name, frame in parts.items()]
    return 0 if all(ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
