import json
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd
from datasets import load_dataset

DATASET_ID = "Poisoned-Chalice/ICSE-2027-public"
LANGUAGES = ["Go", "Java", "Python", "Ruby", "Rust"]


def load_hf_token(config_path: Path) -> Optional[str]:
    """Read the HF token from config.json; None if the file is missing."""
    config_path = Path(config_path)
    if not config_path.exists():
        return None
    with open(config_path) as f:
        return json.load(f).get("hf_token")


def load_split(
    languages: Iterable[str],
    split: str,
    cache_dir: Path,
    token: Optional[str] = None,
    sample_limit: Optional[int] = None,
) -> pd.DataFrame:
    """Load one split for the given languages, indexed by sample_id.

    Adds a `language` column and a boolean `label` column (True = member) when
    the split has membership labels. `sample_limit` caps rows per language.
    """
    frames = []
    for lan in languages:
        ds = load_dataset(DATASET_ID, lan, split=split, cache_dir=str(cache_dir), token=token)
        if sample_limit is not None:
            ds = ds.select(range(min(sample_limit, len(ds))))
        df = ds.to_pandas().set_index("sample_id")
        df["language"] = lan
        frames.append(df)
    df = pd.concat(frames)
    if "membership" in df.columns:
        df["label"] = df["membership"].map(lambda x: x == "member" if pd.notna(x) else pd.NA)
    return df
