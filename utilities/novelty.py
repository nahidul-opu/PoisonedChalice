"""Running reference set for estimating S_nov locally.

One CSV per (model, eval set) in NoveltyBaseline/. Rows are the true members
of the eval set; each reference attack owns one 0/1 column (1 = caught at 1%
FPR). `k_i` and `N` are recomputed on every write.

    S_nov = (1/|T|) * sum_{i in M} (1 - k_i / N)

An attack is always scored against the *other* columns (leave-one-out), since
the competition's reference set never contains your own submission.
"""
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

META_COLS = ["language", "k_i", "N"]


def novelty_path(root: Path, model: str, split: str, eval_set: str) -> Path:
    return Path(root) / "NoveltyBaseline" / f"{model}_{split}_{eval_set}.csv"


def attack_columns(novelty: pd.DataFrame) -> list:
    return [c for c in novelty.columns if c not in META_COLS]


def load_novelty(path: Path, members: pd.Series) -> pd.DataFrame:
    """Load the file, or start one from `members` (language Series indexed by sample_id)."""
    path = Path(path)
    if not path.exists():
        return pd.DataFrame({"language": members}).rename_axis("sample_id")
    novelty = pd.read_csv(path, index_col="sample_id")
    if set(novelty.index) != set(members.index):
        raise ValueError(
            f"{path} was built for a different set of members; "
            "delete it or use a matching --split/--languages/--sample-limit."
        )
    return novelty.loc[members.index]


def s_nov(caught: pd.Series, novelty: pd.DataFrame, exclude: str = None) -> tuple:
    """S_nov of one attack against the reference columns (excluding `exclude`).

    `caught`: boolean Series indexed by sample_id (members flagged at 1% FPR).
    Returns (s_nov, N). s_nov is NaN when there are no reference attacks.
    """
    refs = [c for c in attack_columns(novelty) if c != exclude]
    n_ref = len(refs)
    if n_ref == 0:
        return float("nan"), 0
    k = novelty[refs].sum(axis=1)
    caught = caught.reindex(novelty.index).fillna(False).astype(bool)
    return float(((1 - k / n_ref) * caught).sum() / len(novelty)), n_ref


def all_s_nov(novelty: pd.DataFrame) -> dict:
    """Leave-one-out S_nov for every attack stored in the file: {attack: (s_nov, N)}."""
    return {a: s_nov(novelty[a].astype(bool), novelty, exclude=a) for a in attack_columns(novelty)}


def update_novelty(novelty: pd.DataFrame, attack: str, caught: pd.Series, path: Path) -> pd.DataFrame:
    """Add/overwrite `attack`'s column, recompute k_i and N, and save."""
    novelty = novelty.copy()
    novelty[attack] = caught.reindex(novelty.index).fillna(False).astype(int)
    attacks = attack_columns(novelty)
    novelty["k_i"] = novelty[attacks].sum(axis=1).astype(int)
    novelty["N"] = len(attacks)
    novelty = novelty[["language"] + attacks + ["k_i", "N"]]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    novelty.to_csv(path)
    logger.info("Novelty reference set: N=%d attacks (%s), |T|=%d members",
                len(attacks), ", ".join(attacks), len(novelty))
    return novelty


def caught_series(index, mask: np.ndarray) -> pd.Series:
    return pd.Series(np.asarray(mask, dtype=bool), index=index)
