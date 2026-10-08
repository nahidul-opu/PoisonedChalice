"""Shared CLI and pipeline for baseline attacks.

A baseline only defines `score_fn(texts, ctx) -> list[float]` (higher = more
likely member, NaN for inputs under 2 tokens) and calls `run_attack`.
Attack-specific CLI args go in `add_args(parser)`; they are available as
`ctx.args`. `attack` may be a callable `args -> name` when the name depends on
those args (e.g. MINK20).
"""
import argparse
import sys
import time
from types import SimpleNamespace

import torch
from tqdm.auto import tqdm

from .data import LANGUAGES, load_hf_token, load_split
from .metrics import auc_roc, caught_members, threshold_at_fpr, tpr_at_fpr
from .model import default_max_length, get_device, load_model, model_name
from .novelty import all_s_nov, caught_series, load_novelty, novelty_path, s_nov, update_novelty
from .reporting import (
    load_results, refresh_s_nov, results_path, save_results, save_results_table, save_roc_figure,
    upsert_results,
)
from .utils import PROJECT_ROOT, append_scores, read_scores, submission_path, timestamp


def build_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--model", required=True, help="HF model id or local path")
    p.add_argument("--split", default="validation", choices=["train", "validation"])
    p.add_argument("--languages", nargs="+", default=LANGUAGES, choices=LANGUAGES)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--sample-limit", type=int, default=None, help="rows per language (smoke tests)")
    p.add_argument("--max-length", type=int, default=None, help="default: the model's context length")
    p.add_argument("--cache-dir", default=str(PROJECT_ROOT / ".cache"))
    p.add_argument("--config", default=str(PROJECT_ROOT / "config.json"), help="JSON with hf_token")
    p.add_argument("--no-novelty-update", action="store_true",
                   help="score S_nov against the reference set without adding this attack to it")
    p.add_argument("--overwrite", action="store_true",
                   help="re-score from scratch if the submission file is already complete "
                        "(a partial file is always resumed)")
    return p


def eval_set_name(args) -> str:
    """Tag identifying the evaluated subset (languages, limit), so smoke tests never mix with full runs."""
    langs = "all" if sorted(args.languages) == sorted(LANGUAGES) else "-".join(args.languages)
    limit = f"_limit{args.sample_limit}" if args.sample_limit else ""
    return f"{langs}{limit}"


def _peak_mem_mb(device) -> float:
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated() / 2**20
    if device.type == "mps":
        return torch.mps.driver_allocated_memory() / 2**20
    return float("nan")


def run_attack(attack, score_fn, add_args=None, argv=None) -> None:
    doc = sys.modules[score_fn.__module__].__doc__ or "Membership inference baseline."
    parser = build_parser(doc.strip().split("\n\n")[0])
    if add_args is not None:
        add_args(parser)
    args = parser.parse_args(argv)
    attack = attack(args) if callable(attack) else attack
    token = load_hf_token(args.config)
    device = get_device()
    name = model_name(args.model)
    eval_set = eval_set_name(args)

    # The submission file is the run's output, saved after every batch.
    # Exists and complete: skip (or re-score with --overwrite). Exists and partial: resume.
    length_tag = f"_len{args.max_length}" if args.max_length else ""
    submission_file = submission_path(f"{name}_{attack}_{args.split}_{eval_set}{length_tag}")
    df = load_split(args.languages, args.split, args.cache_dir, token, args.sample_limit)
    done = read_scores(submission_file)
    complete = len(done) > 0 and df.index.isin(list(done)).all()
    if complete and args.overwrite:
        print(f"--overwrite: re-scoring {submission_file.name}")
        submission_file.unlink()
        done = {}
    elif complete:
        print(f"{attack} already complete: {submission_file}\n"
              "Nothing to do. Pass --overwrite to score again.")
        return
    elif done:
        print(f"Resuming {submission_file.name}: {len(done)}/{len(df)} files already scored")
    todo = df.index[~df.index.isin(list(done))]

    tokenizer, model = load_model(args.model, device, token)
    max_length = args.max_length or default_max_length(model, tokenizer)
    dtype = str(next(model.parameters()).dtype).replace("torch.", "")
    print(f"model={args.model} device={device} dtype={dtype} max_length={max_length} "
          f"split={args.split} eval_set={eval_set} attack={attack} n={len(df)} to_score={len(todo)}")
    ctx = SimpleNamespace(model=model, tokenizer=tokenizer, device=device, max_length=max_length, args=args)

    # Score the remaining files, appending each batch to the submission file
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    texts = df.loc[todo, "content"].tolist()
    peak = 0.0
    start = time.perf_counter()
    for i in tqdm(range(0, len(texts), args.batch_size), desc=f"Scoring ({attack})"):
        append_scores(submission_file, todo[i:i + args.batch_size], score_fn(texts[i:i + args.batch_size], ctx))
        peak = max(peak, _peak_mem_mb(device))
    ms_per_sample = 1000 * (time.perf_counter() - start) / max(len(texts), 1)  # this session only
    df["membership_score"] = df.index.map(read_scores(submission_file)).astype(float)
    print(f"Submission: {submission_file}")

    if "label" not in df.columns or df["label"].isna().all():
        print("No labels in this split: skipping metrics, novelty, figures and tables.")
        return

    # Metrics per language + overall
    common = dict(attack=attack, split=args.split, eval_set=eval_set, max_length=max_length, dtype=dtype,
                  ms_per_sample=ms_per_sample, peak_mem_mb=peak, timestamp=timestamp(),
                  submission_file=str(submission_file.relative_to(PROJECT_ROOT)))
    rows = []
    for lan, g in [("ALL", df)] + list(df.groupby("language")):
        labels, s = g["label"], g["membership_score"]
        rows.append(dict(common, language=lan, n_samples=len(g), n_members=int(labels.fillna(False).sum()),
                         auc_roc=auc_roc(labels, s), tpr_at_1pct_fpr=tpr_at_fpr(labels, s),
                         threshold_1pct_fpr=threshold_at_fpr(labels, s)))

    # Novelty (S_nov against the other reference attacks, then update the running file)
    members = df.loc[df["label"].fillna(False).astype(bool), "language"]
    nov_path = novelty_path(PROJECT_ROOT, name, args.split, eval_set)
    novelty = load_novelty(nov_path, members)
    caught = caught_series(df.index, caught_members(df["label"], df["membership_score"]))
    snov, n_ref = s_nov(caught, novelty, exclude=attack)
    if not args.no_novelty_update:
        novelty = update_novelty(novelty, attack, caught, nov_path)
        print(f"Novelty baseline: {nov_path}")

    results_file = results_path(PROJECT_ROOT, name)
    results = upsert_results(load_results(results_file), rows)
    loo = all_s_nov(novelty)
    loo[attack] = (snov, n_ref)
    results = refresh_s_nov(results, args.split, eval_set, loo)
    save_results(results, results_file)
    print(f"Results: {results_file}")

    # Figures and tables
    for path in save_roc_figure(PROJECT_ROOT, name, attack, args.split, eval_set, df):
        print(f"Figure: {path}")
    for path in save_results_table(PROJECT_ROOT, name, args.split, eval_set, results):
        print(f"Table: {path}")

    overall = rows[0]
    print(f"\n{attack}: AUC={overall['auc_roc']:.4f}  TPR@1%FPR={overall['tpr_at_1pct_fpr']:.4f}  "
          f"S_nov={snov:.4f} (N={n_ref})  S_final={0.5 * (overall['auc_roc'] + snov):.4f}")
