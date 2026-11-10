"""Loss attack: score = -mean token NLL under the target model.

Usage:
    python baseline/loss_attack.py --model bigcode/starcoder2-3b
    python baseline/loss_attack.py --model bigcode/starcoderbase-1b --languages Python --sample-limit 50
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utilities.attack import run_attack
from utilities.scoring import token_logprobs
from utilities.utils import BASELINES_DIR

ATTACK = "LOSS"


def score_fn(texts, ctx):
    out = token_logprobs(texts, ctx)
    if out is None:
        return [float("nan")] * len(texts)
    logprobs, mask = out

    # Per-sample mean log-prob (= -loss) over real (non-pad) next-token targets.
    n_targets = mask.sum(dim=1)
    score = (logprobs * mask).sum(dim=1) / n_targets.clamp(min=1)
    score[n_targets < 1] = float("nan")  # fewer than 2 tokens
    return score.tolist()


if __name__ == "__main__":
    run_attack(ATTACK, score_fn, output_dir=BASELINES_DIR, default_splits=("dev", "test"))
