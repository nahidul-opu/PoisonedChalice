"""Results CSV (one per model), figures (pdf+png) and tables (tex+pdf)."""
import logging
from contextlib import contextmanager
from pathlib import Path

from filelock import FileLock, Timeout

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .data import LANGUAGES  # noqa: E402
from .metrics import TARGET_FPR, roc_points  # noqa: E402

logger = logging.getLogger(__name__)
LOCK_TIMEOUT_S = 600

RESULT_KEY = ["attack", "split", "eval_set", "language"]
RESULT_COLS = RESULT_KEY + [
    "n_samples", "n_members", "auc_roc", "tpr_at_1pct_fpr", "threshold_1pct_fpr",
    "s_nov_est", "s_final_est", "n_ref_attacks", "max_length", "dtype",
    "ms_per_sample", "peak_mem_mb", "timestamp", "submission_file",
]


def results_path(root: Path, model: str) -> Path:
    return Path(root) / "Results" / f"{model}.csv"


@contextmanager
def results_lock(path: Path):
    """Exclusive access to a model's Results CSV and tables (parallel array jobs share them)."""
    lock = FileLock(f"{path}.lock", timeout=LOCK_TIMEOUT_S)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    try:
        lock.acquire(timeout=0)
    except Timeout:
        logger.info("Waiting for lock on %s (another job is writing it)", path)
        lock.acquire()
    try:
        yield
    finally:
        lock.release()


def load_results(path: Path) -> pd.DataFrame:
    if Path(path).exists():
        return pd.read_csv(path).reindex(columns=RESULT_COLS)
    return pd.DataFrame(columns=RESULT_COLS)


def upsert_results(results: pd.DataFrame, rows: list) -> pd.DataFrame:
    """Replace rows with the same (attack, split, eval_set, language)."""
    new = pd.DataFrame(rows, columns=RESULT_COLS)
    if not results.empty:
        key = results[RESULT_KEY].astype(str).agg("|".join, axis=1)
        new_key = set(new[RESULT_KEY].astype(str).agg("|".join, axis=1))
        results = results[~key.isin(new_key)]
    parts = [df for df in (results, new) if not df.empty]
    return pd.concat(parts, ignore_index=True)[RESULT_COLS]


def refresh_s_nov(results: pd.DataFrame, split: str, eval_set: str, scores: dict) -> pd.DataFrame:
    """Write leave-one-out S_nov ({attack: (s_nov, N)}) into the ALL rows of this eval set."""
    results = results.copy()
    for attack, (snov, n_ref) in scores.items():
        mask = (
            (results["attack"] == attack) & (results["split"] == split)
            & (results["eval_set"] == eval_set) & (results["language"] == "ALL")
        )
        results.loc[mask, "s_nov_est"] = snov
        results.loc[mask, "n_ref_attacks"] = n_ref
        results.loc[mask, "s_final_est"] = 0.5 * (results.loc[mask, "auc_roc"].astype(float) + snov)
    return results


def save_results(results: pd.DataFrame, path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    order = {name: i for i, name in enumerate(["ALL"] + LANGUAGES)}
    results = results.sort_values(
        ["split", "eval_set", "attack", "language"],
        key=lambda col: col.map(order) if col.name == "language" else col,
    )
    results.to_csv(path, index=False)


def _save_fig(fig, stem: Path) -> list:
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = [stem.with_suffix(".pdf"), stem.with_suffix(".png")]
    fig.savefig(paths[0], dpi=300, bbox_inches="tight")
    fig.savefig(paths[1], dpi=300, bbox_inches="tight")
    plt.close(fig)
    return paths


def save_roc_figure(root: Path, model: str, attack: str, split: str, eval_set: str,
                    df: pd.DataFrame, score_col: str = "membership_score") -> list:
    """ROC on linear and log-FPR axes, overall plus per language."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    groups = [("ALL", df)] + [(lan, g) for lan, g in df.groupby("language")] if df["language"].nunique() > 1 \
        else [("ALL", df)]
    for name, g in groups:
        fpr, tpr = roc_points(g["label"], g[score_col])
        style = dict(lw=2.2, color="black") if name == "ALL" else dict(lw=1.1, alpha=0.8)
        for ax in axes:
            ax.plot(fpr, tpr, label=name, **style)
    for ax in axes:
        ax.plot([1e-4, 1], [1e-4, 1], "--", color="0.6", lw=1, label="random")
        ax.axvline(TARGET_FPR, color="tab:red", ls=":", lw=1)
        ax.set(xlabel="False-positive rate", ylabel="True-positive rate")
        ax.grid(alpha=0.25)
    axes[0].set(xlim=(0, 1), ylim=(0, 1), title=f"{attack} on {model} ({split})")
    axes[1].set(xscale="log", yscale="log", xlim=(1e-3, 1), ylim=(1e-3, 1), title="Log scale (1% FPR marked)")
    axes[1].legend(loc="lower right", fontsize=8)
    stem = Path(root) / "Figures" / f"{model}_{attack}_{split}_{eval_set}_roc"
    return _save_fig(fig, stem)


def results_table(results: pd.DataFrame, split: str, eval_set: str) -> pd.DataFrame:
    """One row per attack: AUC per language + overall AUC, TPR@1%FPR, S_nov, S_final."""
    sub = results[(results["split"] == split) & (results["eval_set"] == eval_set)]
    auc = sub.pivot(index="attack", columns="language", values="auc_roc")
    langs = [lan for lan in LANGUAGES if lan in auc.columns]
    table = auc[langs].add_prefix("AUC ")
    overall = sub[sub["language"] == "ALL"].set_index("attack")
    table["AUC"] = overall["auc_roc"]
    table["TPR@1%FPR"] = overall["tpr_at_1pct_fpr"]
    table["S_nov"] = overall["s_nov_est"]
    table["S_final"] = overall["s_final_est"]
    return table.astype(float).rename_axis("Attack").reset_index()


def save_results_table(root: Path, model: str, split: str, eval_set: str, results: pd.DataFrame) -> list:
    table = results_table(results, split, eval_set)
    stem = Path(root) / "Tables" / f"{model}_{split}_{eval_set}_results"
    stem.parent.mkdir(parents=True, exist_ok=True)

    tex_path = stem.with_suffix(".tex")
    caption = f"Membership inference results on {model} ({split}, {eval_set})."
    tex = table.to_latex(index=False, float_format="%.4f", na_rep="--", escape=True,
                         caption=caption.replace("_", r"\_"), label=f"tab:{model}_{split}_{eval_set}")
    tex_path.write_text(tex)

    cells = [[row["Attack"]] + ["--" if pd.isna(v) else f"{v:.4f}" for v in row.iloc[1:]]
             for _, row in table.iterrows()]
    fig, ax = plt.subplots(figsize=(max(6, 1.15 * len(table.columns)), 0.45 * (len(table) + 2)))
    ax.axis("off")
    tbl = ax.table(cellText=cells, colLabels=list(table.columns), loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.scale(1, 1.3)
    ax.set_title(caption, fontsize=9)
    pdf_path = stem.with_suffix(".pdf")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return [tex_path, pdf_path]
