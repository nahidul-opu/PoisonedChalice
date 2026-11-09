"""Novelty reference set and S_nov / S_final estimates on the dev and test partitions.

build_novelty_baseline.py builds one reference table per (model, partition, eval set) in
Output/NoveltyBaseline/ from the baseline score files in Output/Baselines/: rows are the true
members; each reference attack owns one 0/1 column (1 = caught at 1% FPR on that partition);
`k_i` and `N` follow. On test, the SERSEM and CalibratedProbs flags (0/1 per sample_id in the
flags file) are references too. evaluate.py scores any attack against that table.

    S_nov = (1/|T|) * sum_{i in M} (1 - k_i / N)        S_final = (AUC + S_nov) / 2

A reference attack is scored leave-one-out (against the other N-1). Any other attack is scored against all N.
"""
import logging
from pathlib import Path
from typing import Optional

import pandas as pd

from .config import CONFIG_PATH
from .data import run_name
from .metrics import auc_roc, caught_members, threshold_at_fpr, tpr_at_fpr
from .reporting import load_results, results_lock, results_path, save_results, upsert_results
from .splits import HF_SPLIT_OF, load_partition
from .utils import BASELINES_DIR, OUTPUT_DIR, read_scores, relative_path, submission_path, timestamp

logger = logging.getLogger(__name__)

META_COLS = ["language", "k_i", "N"]
FLAGS_FILE = BASELINES_DIR / "validation_with_baseline_predictions.csv"
# Reference name -> 0/1 column of FLAGS_FILE. The flags cover validation rows only, so they are used on test.
# The _FLAG suffix keeps them apart from score baselines of the same method (e.g. a SERSEM score file).
FLAG_REFERENCES = {"SERSEM_FLAG": "sersem_membership", "CALIBRATED_PROBS_FLAG": "calibrated_probs_membership"}
FLAG_PARTITIONS = ("test",)
RUNTIME_COLS = ("max_length", "dtype", "ms_per_sample", "peak_mem_mb")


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


def partition_labels(partition: str, languages, cache_dir, token=None, sample_limit: Optional[int] = None,
                     config_path: Path = CONFIG_PATH) -> pd.DataFrame:
    """[language, label] of the partition's rows in the eval set (same rows as a runner run), by sample_id."""
    frame = load_partition(partition, languages, cache_dir, token, sample_limit, config_path=config_path)
    return frame[["language", "label"]].astype({"label": bool})


def caught(frame: pd.DataFrame, scores: pd.Series) -> pd.Series:
    """Members of `frame` flagged at 1% FPR by `scores` (threshold set on this frame)."""
    return pd.Series(caught_members(frame["label"], scores.reindex(frame.index)), index=frame.index)


def discover_attacks(directory: Path, model: str, split: str, eval_set: str) -> list:
    """Attacks with a score file `submission_<model>_<attack>_<split>_<eval_set>.csv` in `directory`."""
    prefix, suffix = f"submission_{model}_", f"_{split}_{eval_set}.csv"
    names = [p.name[len(prefix):-len(suffix)] for p in Path(directory).glob(f"{prefix}*{suffix}")]
    return sorted(n for n in names if n)


def discover_partition_attacks(directory: Path, model: str, partition: str, eval_set: str) -> list:
    """Attacks `score_file` can find for the partition: a score file of the partition or of its HF split."""
    return sorted(set(discover_attacks(directory, model, partition, eval_set))
                  | set(discover_attacks(directory, model, HF_SPLIT_OF[partition], eval_set)))


def score_file(directory: Path, model: str, attack: str, partition: str, eval_set: str) -> Optional[Path]:
    """The partition's own score file, else the score file of its HF split (test -> validation, dev -> train)."""
    for split in (partition, HF_SPLIT_OF[partition]):
        path = submission_path(run_name(model, attack, split, eval_set), directory)
        if path.exists():
            return path
    return None


def load_scores(path: Optional[Path], index: pd.Index) -> tuple:
    """(score Series over `index`, problem or None). A problem: no file, or ids of `index` it has not scored."""
    if path is None:
        return None, "no score file"
    saved = read_scores(path)
    missing = index.difference(list(saved))
    if len(missing):
        return None, f"{relative_path(path)} lacks {len(missing):,} of {len(index):,} ids (e.g. {missing[0]})"
    return pd.Series(saved).reindex(index).astype(float), None


def load_flags(names, index: pd.Index, path: Path = FLAGS_FILE) -> dict:
    """{reference name: boolean Series over `index`} from the 0/1 flag columns, joined by sample_id."""
    if not names:
        return {}
    flags = pd.read_csv(path, index_col="sample_id", usecols=["sample_id"] + [FLAG_REFERENCES[n] for n in names])
    if flags.index.duplicated().any():
        raise ValueError(f"{path} repeats sample_ids")
    missing = index.difference(flags.index)
    if len(missing):
        raise ValueError(f"{path} has no flags for {len(missing):,} ids (e.g. {missing[0]})")
    out = {}
    for name in names:
        column = flags.loc[index, FLAG_REFERENCES[name]]
        if not column.isin([0, 1]).all():
            raise ValueError(f"{path}: column {FLAG_REFERENCES[name]} has values other than 0/1 for these ids")
        out[name] = column.astype(bool)
    return out


def metric_rows(attack: str, partition: str, eval_set: str, frame: pd.DataFrame, scores: pd.Series,
                snov: float, n_ref: int, submission_file: Path) -> list:
    """Results rows (ALL first, then each language); S_nov / S_final only on the ALL row."""
    rows = []
    for lan, g in [("ALL", frame)] + list(frame.groupby("language")):
        s = scores.reindex(g.index)
        row = dict(attack=attack, split=partition, eval_set=eval_set, language=lan, n_samples=len(g),
                   n_members=int(g["label"].sum()), auc_roc=auc_roc(g["label"], s),
                   tpr_at_1pct_fpr=tpr_at_fpr(g["label"], s), threshold_1pct_fpr=threshold_at_fpr(g["label"], s),
                   timestamp=timestamp(), submission_file=relative_path(submission_file))
        if lan == "ALL":
            row.update(s_nov_est=snov, n_ref_attacks=n_ref, s_final_est=0.5 * (row["auc_roc"] + snov))
        rows.append(row)
    return rows


def source_split(row: dict) -> str:
    """The split whose score file `row` was computed from: its partition, or the partition's HF split."""
    name = Path(str(row["submission_file"])).name
    for split in (row["split"], HF_SPLIT_OF.get(row["split"])):
        if split and name.endswith(f"_{split}_{row['eval_set']}.csv"):
            return split
    return row["split"]


def write_rows(model: str, rows: list) -> pd.DataFrame:
    """Upsert `rows` into Results under the lock. Runtime columns come from the same attack's row of the split
    whose score file was read: the row being replaced (partition file) or the HF split's runner row (e.g.
    validation for test). NaN if that row does not exist. No rows: Results is left untouched."""
    path = results_path(OUTPUT_DIR, model)
    with results_lock(path):
        results = load_results(path)
        if not rows:
            return results
        for row in rows:
            old = results[(results["attack"] == row["attack"]) & (results["split"] == source_split(row))
                          & (results["eval_set"] == row["eval_set"]) & (results["language"] == row["language"])]
            if len(old):
                row.update({col: old.iloc[0][col] for col in RUNTIME_COLS})
        results = upsert_results(results, rows)
        save_results(results, path)
    return results
