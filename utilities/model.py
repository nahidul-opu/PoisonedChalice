import logging
from pathlib import Path
from typing import Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)

# Config attributes that hold the context length, in order of preference.
_CONTEXT_ATTRS = ("max_position_embeddings", "n_positions", "max_sequence_length", "seq_length")


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def model_name(model_id: str) -> str:
    """Filesystem-safe name: HF id with '/' -> '_', or the folder name of a local path."""
    path = Path(model_id)
    if path.exists():
        return path.resolve().name
    return model_id.replace("/", "_")


def default_max_length(model, tokenizer) -> Optional[int]:
    """Context length from the model config, falling back to the tokenizer."""
    for attr in _CONTEXT_ATTRS:
        value = getattr(model.config, attr, None)
        if isinstance(value, int) and value > 0:
            return value
    tok_max = getattr(tokenizer, "model_max_length", None)
    if isinstance(tok_max, int) and 0 < tok_max < 1_000_000:  # some tokenizers use a huge sentinel
        return tok_max
    logger.warning("No context length found in the model config or tokenizer: inputs will not be truncated")
    return None


def load_model(model_id: str, device: torch.device, token: Optional[str] = None) -> Tuple:
    """Load tokenizer and model in the checkpoint's own dtype."""
    tokenizer = AutoTokenizer.from_pretrained(model_id, token=token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        logger.info("Tokenizer has no pad token: using EOS (%r) for padding", tokenizer.eos_token)
    tokenizer.padding_side = "right"  # per-sample losses rely on the attention mask with right padding
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype="auto", token=token).to(device).eval()
    return tokenizer, model
