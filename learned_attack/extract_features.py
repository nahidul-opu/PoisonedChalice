"""Extract per-file features from the target model's transformer blocks into the feature store.

One forward pass per batch (with output_hidden_states) feeds every selected feature function, so
several features are extracted together. A feature function takes the batch's `Forward` and returns
one dict {name: array} per file; the dicts of all selected functions are merged under
"<function>/<name>" keys. Files under 2 tokens get no record (None).

Register a feature function with @feature("name"); --features picks which ones run (default: all).

Usage:
    python learned_attack/extract_features.py --model bigcode/starcoder2-3b                 # fit, dev, validation
    python learned_attack/extract_features.py --model bigcode/starcoder2-3b --split dev --languages Python --sample-limit 20
"""
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from utilities.extraction import run_extraction

FEATURES: dict = {}  # name -> fn(fwd: Forward, ctx) -> list[dict[str, np.ndarray]] (one dict per file)


def feature(name: str) -> Callable:
    """Decorator that registers a feature function under `name`."""
    def register(fn: Callable) -> Callable:
        if name in FEATURES:
            raise ValueError(f"Feature {name!r} is registered twice")
        FEATURES[name] = fn
        return fn
    return register


@dataclass
class Forward:
    """One batch after the forward pass (right-padded)."""
    input_ids: torch.Tensor  # [B, T]
    attention_mask: torch.Tensor  # [B, T]
    lengths: list  # real tokens per file
    hidden_states: tuple  # L + 1 tensors [B, T, H]: [0] = embeddings, [1..L] = transformer-block outputs
    logits: torch.Tensor  # [B, T, V]

    @property
    def blocks(self) -> tuple:
        """Transformer-block outputs only: hidden_states[1..L]."""
        return self.hidden_states[1:]


# --- Feature functions ------------------------------------------------------------------------------------
# Example:
#
# @feature("my_feature")
# def my_feature(fwd: Forward, ctx) -> list:
#     return [{"values": ...} for i in range(len(fwd.lengths))]


@torch.inference_mode()
def forward(texts, ctx) -> Optional[Forward]:
    """Tokenize (right padding, truncation at the model's context length) and run one forward pass.

    Returns None, without running the model, when no text has 2 tokens.
    """
    tokens = ctx.tokenizer(texts, return_tensors="pt", padding=True,
                           truncation=ctx.max_length is not None, max_length=ctx.max_length).to(ctx.device)
    lengths = tokens["attention_mask"].sum(dim=1).tolist()
    if max(lengths, default=0) < 2:
        return None
    out = ctx.model(**tokens, output_hidden_states=True, use_cache=False)
    return Forward(tokens["input_ids"], tokens["attention_mask"], lengths, out.hidden_states, out.logits)


@torch.inference_mode()
def run_features(fwd: Forward, ctx, names) -> list:
    """One merged dict per file: the outputs of the feature functions `names`, under "<function>/<key>"."""
    records = [{} for _ in fwd.lengths]
    for name in names:
        outputs = FEATURES[name](fwd, ctx)
        if len(outputs) != len(records):
            raise ValueError(f"Feature {name!r} returned {len(outputs)} dicts for {len(records)} files")
        for record, values in zip(records, outputs):
            record.update({f"{name}/{key}": value for key, value in values.items()})
    return records


def extract_fn(texts, ctx) -> list:
    """One record per text: the merged outputs of the selected feature functions, or None under 2 tokens."""
    fwd = forward(texts, ctx)
    if fwd is None:
        return [None] * len(texts)
    records = run_features(fwd, ctx, ctx.args.features)
    return [record if n >= 2 else None for record, n in zip(records, fwd.lengths)]


def add_args(parser) -> None:
    parser.add_argument("--features", nargs="+", default=list(FEATURES), choices=list(FEATURES) or None,
                        help=f"feature functions to run (default: all: {' '.join(FEATURES) or 'none registered'})")


if __name__ == "__main__":
    if not FEATURES:
        raise SystemExit("No feature functions are registered yet: add one with @feature(...) in this file.")
    run_extraction(extract_fn, add_args=add_args, meta_args=("features",))
