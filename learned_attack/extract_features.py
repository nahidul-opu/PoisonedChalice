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
  from the block's input, and the cosine between the two (raw block outputs: the last block before the final norm).
- logit_lens/nll, /entropy, /logp_std: [n − 1, N]: the block read through the final norm, LM head and the
  model's logit post-processing (the last block: the model's own logits); row t predicts token t+1:
  loss −log p(next), entropy, std of log p.
- lens_dynamics/settle, /first_correct: [n − 1] int16: over all L blocks, the first block from which the top-1
  prediction is the next token and stays so (settling depth), and the first block where it is the next token
  (L + 1 = never). /log_rank, /kl_final (float16), /top1_target, /top1_final (uint8): [n − 1, N]: per kept block,
  log rank of the next token, KL to the final distribution, top-1 = next token, top-1 = the final top-1.

Pooled features (per file, one row per kept block; independent of each other):
- mean_pool/hidden: [N, H] float32: mean of the raw block output over the file's tokens.
- weighted_pool/hidden: [N, H] float32: SERSEM-weighted mean (utilities/token_weights.py, dictionary rule off).
  Size: N·H·4 bytes per file and feature (StarCoder2-3B, N = 10: 123 KB; about 5.7 GB for fit).
- last_token/hidden: [N, H] float32: the raw block output at the file's last real token (the state that predicts the
  token after the file; for a truncated file, the cut point). Same size as a pool.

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
    """One batch after the forward pass (right-padded).

    transformers returns the last entry of hidden_states after the final norm, so the raw output of the last
    block is captured separately (`last_block`, the final norm's input); `states` and `blocks` use it.
    """
    input_ids: torch.Tensor  # [B, T]
    attention_mask: torch.Tensor  # [B, T]
    lengths: list  # real tokens per file
    hidden_states: tuple  # as transformers returns them: [0] = embeddings, [L] = final norm(last block output)
    logits: torch.Tensor  # [B, T, V]
    last_block: torch.Tensor  # [B, T, H]: raw output of block L (before the final norm)
    texts: Optional[list] = None  # the batch's source files (for features that need the text, e.g. token weights)

    @property
    def states(self) -> tuple:
        """L + 1 raw residual states: [0] = embeddings, [l] = output of block l (no final norm)."""
        return self.hidden_states[:-1] + (self.last_block,)

    @property
    def blocks(self) -> tuple:
        """Raw transformer-block outputs only: states[1..L]."""
        return self.states[1:]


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


def logit_postprocess(model, logits: torch.Tensor) -> torch.Tensor:
    """What the model's forward does to lm_head's output: Cohere logit_scale, Granite logits_scaling, Gemma 2/3
    final_logit_softcapping. Applied to the lens logits of lower blocks so they match the model's own logits."""
    config = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    scale = getattr(config, "logit_scale", None)
    if scale is not None:
        logits = logits * scale
    scaling = getattr(config, "logits_scaling", None)
    if scaling is not None:
        logits = logits / scaling
    cap = getattr(config, "final_logit_softcapping", None)
    if cap is not None:
        logits = torch.tanh(logits / cap) * cap
    return logits


# --- Feature functions: fn(fwd, ctx) -> one dict {key: array} per file ----------------------------------------

@feature("block_change")
@torch.inference_mode()
def block_change(fwd: "Forward", ctx) -> list:
    """Per token and kept block l: norm of h_l, relative step ‖h_l − h_(l−1)‖/‖h_(l−1)‖, cos(h_l, h_(l−1)).

    h_0 is the embedding output, so block 1 is compared with its input too; h_L is the raw last block output
    (before the final norm). Norm is float32 (activations can exceed the float16 range); step and cos are float16.
    """
    blocks, states = selected_blocks(fwd, ctx), fwd.states
    out = []
    for i, n in enumerate(fwd.lengths):
        norm, step, cos = [], [], []
        for l in blocks:
            cur, prev = states[l][i, :n].float(), states[l - 1][i, :n].float()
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

    A block below the last is read through the final norm, the LM head and the model's logit post-processing
    (`logit_postprocess`); the last block uses the model's own logits. Files under 2 tokens get 0 rows.
    """
    blocks, L = selected_blocks(fwd, ctx), len(fwd.blocks)
    out = []
    for i, n in enumerate(fwd.lengths):
        m = max(n - 1, 0)                                                 # predicted tokens
        targets = fwd.input_ids[i, 1:1 + m]                               # next tokens, [m]
        values = torch.empty(3, m, len(blocks), device=targets.device)    # nll, entropy, logp_std
        for j, l in enumerate(blocks):
            for s in range(0, m, LENS_CHUNK):
                e = min(s + LENS_CHUNK, m)
                logits = fwd.logits[i, s:e] if l == L else lens_logits(ctx.model, fwd.blocks[l - 1][i, s:e])
                logp = torch.log_softmax(logits.float(), dim=-1)
                p = logp.exp()
                entropy = -(p * logp).sum(-1)
                values[0, s:e, j] = -logp.gather(-1, targets[s:e, None])[:, 0]
                values[1, s:e, j] = entropy
                values[2, s:e, j] = (p * (logp + entropy[:, None]) ** 2).sum(-1).sqrt()
        values = values.cpu().numpy().astype(np.float16)
        out.append({"nll": values[0], "entropy": values[1], "logp_std": values[2]})
    return out


@feature("lens_dynamics")
@torch.inference_mode()
def lens_dynamics(fwd: "Forward", ctx) -> list:
    """How early in depth each next token is settled (logit lens of every block; row t predicts token t+1).

    Per predicted token, over ALL L blocks (independent of --n-layers), int16 block numbers 1..L, L + 1 = never:
    - settle: first block from which the block's top-1 equals the target and stays so through block L
    - first_correct: first block whose top-1 equals the target
    Per predicted token and kept block, [n − 1, N]:
    - log_rank: log of the target's rank in the block's distribution (0 = top-1; float16)
    - top1_target, top1_final: the block's top-1 equals the target / the model's final top-1 (uint8)
    - kl_final: KL(p_block ‖ p_final) in nats (float16; 0 at the last block)
    Blocks below the last are read as in logit_lens (final norm, LM head, logit post-processing); the last block
    is the model's own logits. Divide block numbers by L (meta.json model_config) for a model-free relative depth.
    """
    kept, L = selected_blocks(fwd, ctx), len(fwd.blocks)
    col = {l: j for j, l in enumerate(kept)}
    out = []
    for i, n in enumerate(fwd.lengths):
        m = max(n - 1, 0)
        targets = fwd.input_ids[i, 1:1 + m]
        dev = targets.device
        settle = torch.empty(m, dtype=torch.int16, device=dev)
        first = torch.empty(m, dtype=torch.int16, device=dev)
        log_rank = torch.empty(m, len(kept), device=dev)
        top1_target = torch.empty(m, len(kept), dtype=torch.uint8, device=dev)
        top1_final = torch.empty(m, len(kept), dtype=torch.uint8, device=dev)
        kl_final = torch.empty(m, len(kept), device=dev)
        for s in range(0, m, LENS_CHUNK):
            e = min(s + LENS_CHUNK, m)
            tgt = targets[s:e, None]
            logp_final = torch.log_softmax(fwd.logits[i, s:e].float(), dim=-1)
            top_final = logp_final.argmax(-1)
            correct = torch.empty(e - s, L, dtype=torch.bool, device=dev)
            for l in range(1, L + 1):
                if l == L:
                    logp = logp_final
                else:
                    logp = torch.log_softmax(lens_logits(ctx.model, fwd.blocks[l - 1][i, s:e]).float(), dim=-1)
                top = logp.argmax(-1)
                correct[:, l - 1] = top == tgt[:, 0]
                if l in col:
                    j = col[l]
                    rank = (logp > logp.gather(-1, tgt)).sum(-1)              # tokens strictly above the target
                    log_rank[s:e, j] = torch.log1p(rank.float())
                    top1_target[s:e, j] = correct[:, l - 1].to(torch.uint8)
                    top1_final[s:e, j] = (top == top_final).to(torch.uint8)
                    kl_final[s:e, j] = (logp.exp() * (logp - logp_final)).sum(-1)
            # settle: the trailing run of correct blocks; stable[k] = all of correct[k:]
            stable = correct.flip(-1).to(torch.int8).cumprod(-1).flip(-1)
            settle[s:e] = (L + 1 - stable.sum(-1)).to(torch.int16)
            any_correct = correct.any(-1)
            first[s:e] = torch.where(any_correct, correct.to(torch.int8).argmax(-1) + 1,
                                     torch.full_like(any_correct, L + 1, dtype=torch.long)).to(torch.int16)
        out.append({"settle": settle.cpu().numpy(), "first_correct": first.cpu().numpy(),
                    "log_rank": log_rank.cpu().numpy().astype(np.float16),
                    "top1_target": top1_target.cpu().numpy(), "top1_final": top1_final.cpu().numpy(),
                    "kl_final": kl_final.cpu().numpy().astype(np.float16)})
    return out


def _pool_blocks(fwd: "Forward", ctx, pool) -> list:
    """[N, H] float32 per file: pool(h) [B, H] of every kept raw block output h [B, T, H]."""
    pooled = torch.stack([pool(fwd.blocks[l - 1]) for l in selected_blocks(fwd, ctx)], dim=1)  # [B, N, H]
    return list(pooled.cpu().numpy().astype(np.float32))


@feature("mean_pool")
@torch.inference_mode()
def mean_pool(fwd: "Forward", ctx) -> list:
    """Per kept block: mean of the raw block output over the file's tokens (padding excluded).

    hidden: [N, H] float32 (row j = block select_layers(L, N)[j]; the last block before the final norm).
    """
    mask = fwd.attention_mask.unsqueeze(-1).float()                                # [B, T, 1]
    count = mask.sum(dim=1).clamp_min(1)

    def pool(h):
        return (h.float() * mask).sum(dim=1) / count

    return [{"hidden": hidden} for hidden in _pool_blocks(fwd, ctx, pool)]


@feature("last_token")
@torch.inference_mode()
def last_token(fwd: "Forward", ctx) -> list:
    """Per kept block: the raw block output at the file's last real token.

    Under causal attention this position has seen the whole file; its state predicts the token after the file. For a
    file truncated at the context length it is the cut point. hidden: [N, H] float32, rows as in mean_pool.
    """
    mask = fwd.attention_mask
    pos = torch.arange(mask.shape[1], device=mask.device)
    last = (mask * pos).argmax(dim=1)                       # index of the last real token (either padding side)
    rows = torch.arange(len(last), device=mask.device)

    def pool(h):
        return h[rows, last].float()

    return [{"hidden": hidden} for hidden in _pool_blocks(fwd, ctx, pool)]


TOKEN_WEIGHTER = None  # utilities.token_weights.TokenWeighter, created on first use


@feature("weighted_pool")
@torch.inference_mode()
def weighted_pool(fwd: "Forward", ctx) -> list:
    """Per kept block: SERSEM-weighted mean of the raw block output over the file's tokens.

    Token weights from utilities/token_weights.py (computed once per batch from the source texts; language detected
    from the parse). The dictionary rule is off so that every machine gives the same weights (it needs the enchant
    C library). hidden: [N, H] float32, rows as in mean_pool.
    """
    global TOKEN_WEIGHTER
    if fwd.texts is None:
        raise ValueError("weighted_pool needs the source texts in Forward.texts (use forward(texts, ctx))")
    if TOKEN_WEIGHTER is None:
        from utilities.token_weights import TokenWeighter
        TOKEN_WEIGHTER = TokenWeighter(dictionary=False)
    tw = TOKEN_WEIGHTER.prepare(fwd.texts, ctx.tokenizer, fwd.input_ids, fwd.attention_mask,
                                max_length=ctx.max_length)
    return [{"hidden": hidden} for hidden in _pool_blocks(fwd, ctx, tw.pool)]


def lens_logits(model, h: torch.Tensor) -> torch.Tensor:
    """Logit lens of raw block outputs h [..., H]: final norm, LM head, logit post-processing."""
    return logit_postprocess(model, model.get_output_embeddings()(final_norm(model)(h)))


@torch.inference_mode()
def forward(texts, ctx) -> Optional[Forward]:
    """Tokenize (right padding, truncation at the model's context length) and run one forward pass.

    The final norm's input (the raw last block output) is captured with a pre-hook during the pass.
    Returns None, without running the model, when no text has 2 tokens.
    """
    tokens = ctx.tokenizer(texts, return_tensors="pt", padding=True,
                           truncation=ctx.max_length is not None, max_length=ctx.max_length).to(ctx.device)
    lengths = tokens["attention_mask"].sum(dim=1).tolist()
    if max(lengths, default=0) < 2:
        return None
    captured = []

    def capture(module, args, kwargs):
        captured.append(args[0] if args else next(iter(kwargs.values())))

    handle = final_norm(ctx.model).register_forward_pre_hook(capture, with_kwargs=True)
    try:
        out = ctx.model(**tokens, output_hidden_states=True, use_cache=False)
    finally:
        handle.remove()
    if len(captured) != 1 or captured[0].shape != out.hidden_states[-1].shape:
        raise RuntimeError(f"Expected one call of the final norm on [B, T, H] during the forward pass, got "
                           f"{[tuple(c.shape) for c in captured]}")
    return Forward(tokens["input_ids"], tokens["attention_mask"], lengths, out.hidden_states, out.logits,
                   captured[0], list(texts))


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
