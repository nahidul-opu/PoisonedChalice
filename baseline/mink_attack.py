"""Min-K% Prob attack (Shi et al., ICLR 2024): score = mean log-prob of the
k% least likely tokens in the file. Members have fewer very surprising tokens.

The attack name includes k (e.g. MINK20), so different k values are separate
baselines in Output/Results/ and Output/NoveltyBaseline/.

Usage:
    python baseline/mink_attack.py --model bigcode/starcoder2-3b
    python baseline/mink_attack.py --model bigcode/starcoderbase-1b --k 10 --languages Python --sample-limit 50
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utilities.attack import run_attack
from utilities.scoring import token_logprobs
from utilities.utils import BASELINES_DIR


def add_args(parser):
    parser.add_argument("--k", type=int, default=20, help="percent of lowest-probability tokens to average")


def attack_name(args) -> str:
    return f"MINK{args.k}"


def score_fn(texts, ctx):
    out = token_logprobs(texts, ctx)
    if out is None:
        return [float("nan")] * len(texts)
    logprobs, mask = out

    scores = []
    for lp, m in zip(logprobs, mask):
        lp = lp[m]
        if lp.numel() == 0:  # fewer than 2 tokens
            scores.append(float("nan"))
            continue
        n = max(1, math.floor(lp.numel() * ctx.args.k / 100))
        scores.append(lp.topk(n, largest=False).values.mean().item())
    return scores


if __name__ == "__main__":
    run_attack(attack_name, score_fn, add_args=add_args, output_dir=BASELINES_DIR, default_splits=("dev", "test"))
