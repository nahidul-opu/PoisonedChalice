"""Extract per-file features from the target model's transformer blocks into the feature store.

One forward pass per batch (with output_hidden_states) feeds every selected feature function, so
several features are extracted together. A feature function takes the batch's `Forward` and returns
one dict {name: array} per file; the dicts of all selected functions are merged under
"<function>/<name>" keys. Files under 2 tokens get no record (None).

Register a feature function with @feature("name"); --features picks which ones run (default: all).
--n-layers N (default 10) keeps N blocks picked evenly by relative depth, ceil(i*L/N) for i = 1..N
(`select_layers`), so every model gives N columns; "all" keeps every block. The blocks of a store are
select_layers(L, n_layers), with L in meta.json's model_config.

Features (per file, one row per token, one column per kept block):
- block_change/norm, /step, /cos: [n, N]: norm of the block output, relative step ‖h_l − h_(l−1)‖/‖h_(l−1)‖
  from the block's input, and the cosine between the two.
- logit_lens/nll, /entropy, /logp_std: [n − 1, N]: the block read through the final norm and LM head (the
  last block: the model's own logits); row t predicts token t+1: loss −log p(next), entropy, std of log p.

Usage:
    python learned_attack/extract_features.py --model bigcode/starcoder2-3b                 # fit, dev, validation
    python learned_attack/extract_features.py --model bigcode/starcoder2-3b --split dev --languages Python --sample-limit 20
"""
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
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


NORM_NAMES = ("norm", "ln_f", "final_layernorm", "final_layer_norm", "norm_f")
LENS_CHUNK = 256  # tokens per lens projection: bounds the [chunk, vocab] logits


def select_layers(L: int, n: int) -> list:
    """n blocks evenly by relative depth, 1-based: ceil(i*L/n) for i = 1..n (all blocks if n >= L)."""
    return list(range(1, L + 1)) if n >= L else [-(-i * L // n) for i in range(1, n + 1)]


def selected_blocks(fwd: "Forward", ctx) -> list:
    """1-based blocks to keep: select_layers(L, --n-layers), or all with "all" (or no such option)."""
    L = len(fwd.blocks)
    n = getattr(ctx.args, "n_layers", "all")
    return list(range(1, L + 1)) if n in (None, "all") else select_layers(L, int(n))


def final_norm(model) -> torch.nn.Module:
    """The norm the model applies before its LM head (GPTBigCode: transformer.ln_f; Llama/StarCoder2: model.norm)."""
    base = model.base_model
    for name in NORM_NAMES:
        module = getattr(base, name, None)
        if isinstance(module, torch.nn.Module):
            return module
    raise RuntimeError(f"No final norm ({', '.join(NORM_NAMES)}) on {type(base).__name__}")


# --- Feature functions: fn(fwd, ctx) -> one dict {key: array} per file ----------------------------------------

@feature("block_change")
@torch.inference_mode()
def block_change(fwd: "Forward", ctx) -> list:
    """Per token and kept block l: norm of h_l, relative step ‖h_l − h_(l−1)‖/‖h_(l−1)‖, cos(h_l, h_(l−1)).

    h_0 is the embedding output, so block 1 is compared with its input too. Norm is float32 (activations can
    exceed the float16 range); step and cos are float16.
    """
    blocks = selected_blocks(fwd, ctx)
    out = []
    for i, n in enumerate(fwd.lengths):
        norm, step, cos = [], [], []
        for l in blocks:
            cur, prev = fwd.hidden_states[l][i, :n].float(), fwd.hidden_states[l - 1][i, :n].float()
            norm.append(cur.norm(dim=-1))
            step.append((cur - prev).norm(dim=-1) / prev.norm(dim=-1).clamp_min(1e-6))
            cos.append(torch.nn.functional.cosine_similarity(cur, prev, dim=-1))
        out.append({"norm": torch.stack(norm, 1).cpu().numpy().astype(np.float32),
                    "step": torch.stack(step, 1).cpu().numpy().astype(np.float16),
                    "cos": torch.stack(cos, 1).cpu().numpy().astype(np.float16)})
    return out


@feature("logit_lens")
@torch.inference_mode()
def logit_lens(fwd: "Forward", ctx) -> list:
    """Per predicted token (row t predicts token t+1) and kept block: loss, entropy and std of log p (float16).

    A block below the last is read through the final norm and the LM head; the last block uses the model's
    own logits (transformers already normalises hidden_states[-1]).
    """
    norm, head = final_norm(ctx.model), ctx.model.get_output_embeddings()
    blocks, L = selected_blocks(fwd, ctx), len(fwd.blocks)
    out = []
    for i, n in enumerate(fwd.lengths):
        targets = fwd.input_ids[i, 1:n]                                   # next tokens, [n-1]
        values = torch.empty(3, n - 1, len(blocks), device=targets.device)  # nll, entropy, logp_std
        for j, l in enumerate(blocks):
            for s in range(0, n - 1, LENS_CHUNK):
                e = min(s + LENS_CHUNK, n - 1)
                logits = fwd.logits[i, s:e] if l == L else head(norm(fwd.hidden_states[l][i, s:e]))
                logp = torch.log_softmax(logits.float(), dim=-1)
                p = logp.exp()
                entropy = -(p * logp).sum(-1)
                values[0, s:e, j] = -logp.gather(-1, targets[s:e, None])[:, 0]
                values[1, s:e, j] = entropy
                values[2, s:e, j] = (p * (logp + entropy[:, None]) ** 2).sum(-1).sqrt()
        values = values.cpu().numpy().astype(np.float16)
        out.append({"nll": values[0], "entropy": values[1], "logp_std": values[2]})
    return out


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


def _n_layers(value: str):
    if value == "all":
        return value
    if not value.isdigit() or int(value) < 1:
        raise ValueError(f"expected 'all' or a positive integer, got {value!r}")
    return int(value)


def add_args(parser) -> None:
    parser.add_argument("--features", nargs="+", default=list(FEATURES), choices=list(FEATURES) or None,
                        help=f"feature functions to run (default: all: {' '.join(FEATURES) or 'none registered'})")
    parser.add_argument("--n-layers", type=_n_layers, default=10,
                        help="blocks to keep, evenly by relative depth (default 10; 'all' = every block)")


if __name__ == "__main__":
    if not FEATURES:
        raise SystemExit("No feature functions are registered yet: add one with @feature(...) in this file.")
    run_extraction(extract_fn, add_args=add_args, meta_args=("features", "n_layers"))
