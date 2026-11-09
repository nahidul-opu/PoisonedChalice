from pathlib import Path
from typing import Collection, Iterable, Optional

import pandas as pd
from datasets import load_dataset

from .config import load_config

DATASET_ID = "Poisoned-Chalice/ICSE-2027-public"
LANGUAGES = ["Go", "Java", "Python", "Ruby", "Rust"]


def eval_set_name(languages: Iterable[str], sample_limit: Optional[int] = None) -> str:
    """Tag for the evaluated subset (languages, limit), so smoke tests never mix with full runs."""
    langs = "all" if sorted(languages) == sorted(LANGUAGES) else "-".join(languages)
    limit = f"_limit{sample_limit}" if sample_limit is not None else ""
    return f"{langs}{limit}"


def run_name(model: str, attack: str, split: str, eval_set: str) -> str:
    """Stem shared by a run's submission and log files."""
    return f"{model}_{attack}_{split}_{eval_set}"


def load_hf_token(config_path: Path) -> Optional[str]:
    """Read the HF token from config.json; None if the file or key is missing."""
    return load_config(config_path).get("hf_token")


def load_split(
    languages: Iterable[str],
    split: str,
    cache_dir: Path,
    token: Optional[str] = None,
    sample_limit: Optional[int] = None,
    ids: Optional[Collection[str]] = None,
) -> pd.DataFrame:
    """Load one split for the given languages, indexed by sample_id.

    Adds a `language` column and a boolean `label` column (True = member) when
    the split has membership labels. `ids` keeps only those sample_ids (applied
    first); `sample_limit` then caps rows per language.
    """
    ids = set(ids) if ids is not None else None
    frames = []
    for lan in languages:
        ds = load_dataset(DATASET_ID, lan, split=split, cache_dir=str(cache_dir), token=token)
        if ids is not None:
            ds = ds.select([i for i, sample_id in enumerate(ds["sample_id"]) if sample_id in ids])
        if sample_limit is not None:
            ds = ds.select(range(min(sample_limit, len(ds))))
        df = ds.to_pandas().set_index("sample_id")
        df["language"] = lan
        frames.append(df)
    df = pd.concat(frames)
    if "membership" in df.columns:
        df["label"] = df["membership"].map(lambda x: x == "member" if pd.notna(x) else pd.NA)
    return df
