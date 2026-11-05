"""Novelty reference set for estimating S_nov locally.

Built by compute_novelty.py from the finished baseline submissions, never by
the baseline runs themselves. One CSV per (model, split, eval set) in
Output/NoveltyBaseline/: rows are the true members; each reference attack owns one
0/1 column (1 = caught at 1% FPR); `k_i` and `N` follow.

    S_nov = (1/|T|) * sum_{i in M} (1 - k_i / N)

A reference attack is scored leave-one-out (against the other N-1), since the
competition's reference set never contains your own submission. Any other
attack is scored against all N.
"""
from pathlib import Path

import pandas as pd

META_COLS = ["language", "k_i", "N"]


def novelty_path(root: Path, model: str, split: str, eval_set: str) -> Path:
    return Path(root) / "NoveltyBaseline" / f"{model}_{split}_{eval_set}.csv"


def attack_columns(novelty: pd.DataFrame) -> list:
    return [c for c in novelty.columns if c not in META_COLS]


def build_novelty(members: pd.Series, caught: dict) -> pd.DataFrame:
    """Reference table from scratch.

    `members`: language Series indexed by the sample_ids of the true members.
    `caught`: {reference attack: boolean Series indexed by sample_id}.
    """
    novelty = pd.DataFrame({"language": members}).rename_axis("sample_id")
    for attack, mask in caught.items():
        novelty[attack] = mask.reindex(novelty.index).fillna(False).astype(int)
    attacks = list(caught)
    novelty["k_i"] = novelty[attacks].sum(axis=1).astype(int) if attacks else 0
    novelty["N"] = len(attacks)
    return novelty


def s_nov(caught: pd.Series, novelty: pd.DataFrame, exclude: str = None) -> tuple:
    """S_nov of one attack against the reference columns, leaving out `exclude`.

    `caught`: boolean Series indexed by sample_id (members flagged at 1% FPR).
    Returns (s_nov, N). s_nov is NaN when there are no reference attacks.
    """
    refs = [c for c in attack_columns(novelty) if c != exclude]
    if not refs:
        return float("nan"), 0
    k = novelty[refs].sum(axis=1)
    caught = caught.reindex(novelty.index).fillna(False).astype(bool)
    return float(((1 - k / len(refs)) * caught).sum() / len(novelty)), len(refs)
