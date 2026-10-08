"""Token-level signals shared by the baseline attacks."""
from typing import Optional, Tuple

import torch
import torch.nn.functional as F


@torch.inference_mode()
def token_logprobs(texts, ctx) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Log-prob of each next token under the target model.

    Returns (logprobs, mask), both [batch, seq_len - 1]; `mask` is True on real
    (non-pad) targets. Returns None when the batch has fewer than 2 tokens.
    """
    tokens = ctx.tokenizer(
        texts, return_tensors="pt", padding=True,
        truncation=ctx.max_length is not None, max_length=ctx.max_length,
    ).to(ctx.device)
    if tokens["input_ids"].shape[1] < 2:
        return None
    logits = ctx.model(**tokens, use_cache=False).logits
    targets = tokens["input_ids"][:, 1:]
    logprobs = -F.cross_entropy(logits[:, :-1].float().transpose(1, 2), targets, reduction="none")
    mask = tokens["attention_mask"][:, 1:].bool()
    return logprobs, mask
