"""SERSEM token weights for source code, ported for our pipeline.

Ported from the SERSEM competition code (Dikici et al., FSE Companion '26; BaseModels/SERSEM-Poisoned-Chalice-
Competition-2026-main/code: ASTExtractor.extract_weights, LumiaAttack.generate_char_weight_mask and the token loop
in LumiaAttack._extract_activations, LinterExtractor). Only the weighting is ported, not their probes.

Every character gets a weight from a tree-sitter parse, a few regex overrides and formatting errors; each token takes
the max weight of its characters (via the tokenizer's offset mapping); the file's weights are divided by their max.

    weight  what
    10      comments; TODO / FIXME / HACK / "Note to self"; identifiers made mostly of non-English words (dictionary)
    5       strings longer than 15 characters; characters near a formatting error
    3       identifiers longer than 10 characters
    1       other identifier-like tokens (regex, 4+ characters)
    0.1     everything else: keywords, punctuation, whitespace, special tokens (boilerplate)
    0       padding

Differences from the original:
- The language is used. SERSEM calls generate_char_weight_mask(text) without it, so its tree-sitter path never ran and
  every file got the regex fallback. Here the language is given, or detected from the parse with the fewest errors
  (Stage 2's membership_score(text) gets no language).
- Byte -> character offsets come from a lookup table (the original decoded the prefix for every AST node, quadratic in
  the file size) and the AST walk is iterative (no recursion limit). Same weights.
- flake8 (Python only, one subprocess per file) is off by default (`flake8=False`); the generic formatting check runs
  for every language. SERSEM never reached flake8 either, since the language was missing.
- The dictionary rule needs pyenchant and the enchant C library. `dictionary="auto"` uses it when available and warns
  once otherwise; weights then differ for such identifiers, so keep the setting fixed across machines (`config`).

Usage (one batch; weights computed once, then applied to every layer)::

    from utilities.token_weights import TokenWeighter

    weighter = TokenWeighter()
    tw = weighter.prepare(texts, tokenizer, input_ids, attention_mask, languages=None, max_length=ctx.max_length)
    for h in hidden_states:              # [B, T, H]
        pooled = tw.pool(h)              # [B, H]: weighted mean over each file's tokens
        scaled = tw.apply(h)             # [B, T, H]: every token scaled by its weight
    loss_w = tw.pool(nll, shift=True)    # [B]: per-token signals over the predicted tokens 1..T-1
"""

from __future__ import annotations

import logging
import re
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import torch

logger = logging.getLogger(__name__)

LANGUAGES = ("Go", "Java", "Python", "Ruby", "Rust")

W_PAD = 0.0
W_BOILERPLATE = 0.1
W_STANDARD = 1.0
W_IDENTIFIER_LONG = 3.0
W_STRING = 5.0
W_FORMATTING_ERROR = 5.0
W_COMMENT = 10.0
W_MULTILINGUAL = 10.0
W_REGEX_TARGET = 10.0

_REGEX_COMMENT = re.compile(r'(//[^\n]*|#[^\n]*|/\*.*?\*/)', re.DOTALL)
_REGEX_STRING = re.compile(r'(".*?"|\'.*?\')', re.DOTALL)
_REGEX_IDENTIFIER = re.compile(r'\b[A-Za-z_][A-Za-z0-9_]{3,}\b')
_REGEX_PSYCH = re.compile(r'(TODO|FIXME|HACK|Note to self)', re.IGNORECASE)
_ERRATIC_SPACING = re.compile(r'([^ ]  +[^ ])')
_MIXED_INDENT = re.compile(r'^(\t+ +| +\t+)', re.MULTILINE)

_PARSERS = None
_DICTIONARY = None


def _parsers() -> dict:
    """tree-sitter parsers of the 5 languages ({} if tree-sitter is not installed; warns once)."""
    global _PARSERS
    if _PARSERS is None:
        try:
            import tree_sitter
            import tree_sitter_go
            import tree_sitter_java
            import tree_sitter_python
            import tree_sitter_ruby
            import tree_sitter_rust

            modules = {"Go": tree_sitter_go, "Java": tree_sitter_java, "Python": tree_sitter_python,
                       "Ruby": tree_sitter_ruby, "Rust": tree_sitter_rust}
            _PARSERS = {lang: tree_sitter.Parser(tree_sitter.Language(m.language())) for lang, m in modules.items()}
        except ImportError as e:
            logger.warning("tree-sitter parsers unavailable (%s): every file uses the regex fallback", e)
            _PARSERS = {}
    return _PARSERS


def _dictionary():
    """pyenchant en_US dictionary, or False if unavailable (warns once)."""
    global _DICTIONARY
    if _DICTIONARY is None:
        try:
            import enchant

            _DICTIONARY = enchant.Dict("en_US")
        except Exception as e:  # ImportError, or the enchant C library / en_US dictionary is missing
            logger.warning("pyenchant unavailable (%s): the non-English identifier rule (weight %s) is off",
                           str(e).splitlines()[0], W_MULTILINGUAL)
            _DICTIONARY = False
    return _DICTIONARY


def split_identifier(ident: str) -> list:
    """camelCase / snake_case parts of an identifier (as in SERSEM)."""
    words = []
    for p in ident.split('_'):
        parts = re.findall(r'[A-Za-z][a-z0-9]*|[A-Z]+(?=[A-Z][a-z0-9]|\b)', p)
        if parts:
            words.extend(parts)
        elif p:
            words.append(p)
    return words


def _is_multilingual(ident: str, dictionary) -> bool:
    words = split_identifier(ident)
    unknown = sum(1 for w in words if len(w) >= 4 and not dictionary.check(w))
    return bool(words) and unknown > 0 and unknown / len(words) >= 0.5


def _byte_to_char(text: str) -> np.ndarray:
    """Lookup table: UTF-8 byte offset -> character offset (length = n_bytes + 1)."""
    sizes = np.fromiter((len(c.encode("utf-8")) for c in text), dtype=np.int64, count=len(text))
    # Every byte of a character maps to that character; the byte after the last maps to len(text).
    return np.append(np.repeat(np.arange(len(text), dtype=np.int64), sizes), len(text))


def _tree(text: str, language: str):
    return _parsers()[language].parse(text.encode("utf-8"))


def _count_errors(tree) -> int:
    n, stack = 0, [tree.root_node]
    while stack:
        node = stack.pop()
        if node.type == "ERROR" or node.is_missing:
            n += 1
        if node.has_error:
            stack.extend(node.children)
    return n


def detect_language(text: str, candidates: Sequence[str] = LANGUAGES) -> Optional[str]:
    """The candidate whose tree-sitter parse has the fewest ERROR / MISSING nodes (first on ties); None without parsers."""
    parsers = _parsers()
    best, best_errors = None, None
    for lang in candidates:
        if lang not in parsers:
            continue
        errors = _count_errors(_tree(text, lang))
        if best_errors is None or errors < best_errors:
            best, best_errors = lang, errors
            if errors == 0:
                break
    return best


def _ast_weights(text: str, language: str, w: np.ndarray, dictionary) -> None:
    """SERSEM's AST pass, in place on the character weights w (pre-order: children overwrite their parent)."""
    tree = _tree(text, language)
    b2c = _byte_to_char(text)
    stack = [tree.root_node]
    while stack:
        node = stack.pop()
        node_type = node.type
        start, end = int(b2c[node.start_byte]), int(b2c[node.end_byte])
        if 'comment' in node_type:
            w[start:end] = W_COMMENT
        elif 'string' in node_type:
            if end - start > 15:
                w[start:end] = W_STRING
        elif 'identifier' in node_type:
            span = w[start:end]
            mask = span == W_STANDARD
            if dictionary and _is_multilingual(text[start:end], dictionary):
                span[mask] = W_MULTILINGUAL
            elif end - start > 10:
                span[mask] = W_IDENTIFIER_LONG
        stack.extend(reversed(node.children))


def _regex_weights(text: str, w: np.ndarray) -> None:
    """SERSEM's regex fallback, in place."""
    for m in _REGEX_COMMENT.finditer(text):
        w[m.start():m.end()] = W_COMMENT
    for m in _REGEX_STRING.finditer(text):
        if m.end() - m.start() > 15:
            w[m.start():m.end()] = W_STRING
    for m in _REGEX_IDENTIFIER.finditer(text):
        if m.end() - m.start() > 10:
            span = w[m.start():m.end()]
            span[span == W_STANDARD] = W_IDENTIFIER_LONG


def _flake8_errors(text: str) -> list:
    with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=True) as f:
        f.write(text)
        f.flush()
        try:
            res = subprocess.run(['flake8', f.name], capture_output=True, text=True)
        except Exception:
            return []
    errors = []
    for line in res.stdout.splitlines():
        m = re.match(r'^.+?:(\d+):(\d+): (.+)', line)
        if m:
            errors.append((int(m.group(1)), int(m.group(2))))
    return errors


def _generic_formatting_errors(text: str) -> list:
    errors = []
    for i, line in enumerate(text.splitlines()):
        m = _MIXED_INDENT.match(line)
        if m:
            errors.append((i + 1, m.start() + 1))
        for m in _ERRATIC_SPACING.finditer(line):
            if '//' not in line[:m.start()] and '#' not in line[:m.start()]:
                errors.append((i + 1, m.start() + 2))
    return errors


def formatting_errors(text: str, language: Optional[str], flake8: bool = False) -> list:
    """(line, column) of formatting anomalies, 1-based: flake8 for Python if enabled and it finds any, else generic."""
    if flake8 and language == 'Python':
        errors = _flake8_errors(text)
        if errors:
            return errors
    return _generic_formatting_errors(text)


@dataclass
class TokenWeights:
    """Token weights of one batch [B, T] (0 on padding) and the helpers that apply them to [B, T, ...] tensors."""
    weights: torch.Tensor          # [B, T] float32
    languages: list                # language used per file (None = regex fallback)

    def _w(self, x: torch.Tensor, shift: bool) -> torch.Tensor:
        w = self.weights[:, 1:] if shift else self.weights
        if x.shape[:2] != w.shape:
            raise ValueError(f"Expected x of shape [{w.shape[0]}, {w.shape[1]}, ...] (shift={shift}), "
                             f"got {tuple(x.shape)}")
        w = w.to(x.device)
        return w.reshape(*w.shape, *([1] * (x.dim() - 2)))

    def apply(self, x: torch.Tensor, shift: bool = False) -> torch.Tensor:
        """x [B, T, ...] with every token scaled by its weight (padding -> 0), in x's dtype.

        shift=True for per-token signals of the predicted tokens 1..T-1 (x [B, T-1, ...], e.g. logit-lens losses):
        each value gets the weight of the token it predicts.
        """
        return (x.float() * self._w(x, shift)).to(x.dtype)

    def pool(self, x: torch.Tensor, shift: bool = False) -> torch.Tensor:
        """Weighted mean over tokens: x [B, T, ...] -> [B, ...] (float32). NaN for a file whose weights sum to 0.

        shift: as in `apply`.
        """
        w = self._w(x, shift)
        total = w.sum(dim=1)
        out = (x.float() * w).sum(dim=1) / total
        return torch.where(total > 0, out, torch.full_like(out, float("nan")))


class TokenWeighter:
    """SERSEM token weighting (see the module docstring).

    use_ast: tree-sitter pass (regex fallback when it is off, unavailable or fails).
    dictionary: "auto" (use pyenchant if available), True (require it), False (off).
    psych: TODO / FIXME / HACK / "Note to self" override. linter: formatting-error boost. flake8: flake8 for Python.
    normalize: divide each file's weights by their max (SERSEM); off gives the raw 0.1 .. 10 scale.
    detect: detect the language when it is not given (else regex fallback).
    """

    def __init__(self, use_ast: bool = True, dictionary="auto", psych: bool = True, linter: bool = True,
                 flake8: bool = False, normalize: bool = True, detect: bool = True):
        if dictionary not in ("auto", True, False):
            raise ValueError(f"dictionary must be 'auto', True or False, got {dictionary!r}")
        if dictionary is True and not _dictionary():
            raise RuntimeError("dictionary=True but pyenchant / the enchant C library is unavailable")
        self.use_ast, self.dictionary, self.psych, self.linter = use_ast, dictionary, psych, linter
        self.flake8, self.normalize, self.detect = flake8, normalize, detect

    @property
    def config(self) -> dict:
        """Settings that change the weights (store them with features; "dictionary" is resolved to True/False)."""
        return {"use_ast": self.use_ast and bool(_parsers()), "dictionary": bool(self._dict()),
                "psych": self.psych, "linter": self.linter, "flake8": self.flake8, "normalize": self.normalize,
                "detect": self.detect}

    def _dict(self):
        return _dictionary() if self.dictionary in ("auto", True) else False

    def resolve_language(self, text: str, language: Optional[str]) -> Optional[str]:
        if language is not None:
            if language not in LANGUAGES:
                raise ValueError(f"Unknown language {language!r}; expected one of {LANGUAGES}")
            return language
        return detect_language(text) if self.detect and self.use_ast else None

    def char_weights(self, text: str, language: Optional[str] = None) -> np.ndarray:
        """Weight per character of text (SERSEM's generate_char_weight_mask, with the language used)."""
        w = np.full(len(text), W_STANDARD, dtype=float)
        done = False
        if self.use_ast and language in _parsers():
            try:
                _ast_weights(text, language, w, self._dict())
                done = True
            except Exception as e:
                logger.warning("AST weighting failed for %s (%s): regex fallback", language, e)
                w[:] = W_STANDARD
        if not done:
            _regex_weights(text, w)
        if self.psych:
            for m in _REGEX_PSYCH.finditer(text):
                w[m.start():m.end()] = W_REGEX_TARGET
        if self.linter:
            line_starts = np.concatenate([[0], np.cumsum([len(l) for l in text.splitlines(keepends=True)])])
            n_lines = len(line_starts) - 1
            for line, col in formatting_errors(text, language, self.flake8):
                if line <= n_lines:
                    offset = int(line_starts[line - 1]) + col - 1
                    span = w[max(0, offset - 2):min(len(text), offset + 3)]
                    span[span < W_FORMATTING_ERROR] = W_FORMATTING_ERROR
        return w

    def token_weights(self, text: str, offsets, language: Optional[str] = None) -> np.ndarray:
        """Weight per token from char weights and the tokenizer's (start, end) character offsets [T, 2].

        Tokens with an empty span (special tokens) get the boilerplate weight; padding is not handled here.
        """
        cw = self.char_weights(text, language)
        out = np.full(len(offsets), W_BOILERPLATE, dtype=float)
        for i, (start, end) in enumerate(offsets):
            start, end = int(start), int(end)
            if start >= end:
                continue
            span = float(cw[start:end].max())
            if span <= W_STANDARD:
                token = text[start:end].strip()
                out[i] = W_STANDARD if len(token) > 2 and _REGEX_IDENTIFIER.match(token) else W_BOILERPLATE
            else:
                out[i] = span
        if self.normalize and len(out):
            out = out / (out.max() + 1e-8)
        return out

    def prepare(self, texts: Sequence[str], tokenizer, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                languages: Optional[Sequence[Optional[str]]] = None, max_length: Optional[int] = None,
                **tokenizer_kwargs) -> TokenWeights:
        """Token weights [B, T] for a batch that was tokenized as `tokenizer(texts, padding=True, truncation=...)`.

        The texts are tokenized again with return_offsets_mapping=True (a fast tokenizer is needed); the ids must equal
        input_ids where attention_mask is 1, else ValueError (pass the same max_length / tokenizer_kwargs as for the
        model inputs). Padding gets weight 0. languages: one per text (None entries are detected), or None for all.
        """
        texts = list(texts)
        if languages is None:
            languages = [None] * len(texts)
        if len(languages) != len(texts):
            raise ValueError(f"{len(languages)} languages for {len(texts)} texts")
        if not getattr(tokenizer, "is_fast", False):
            raise ValueError("Token weights need a fast tokenizer (offset mapping)")
        enc = tokenizer(texts, padding=True, truncation=max_length is not None, max_length=max_length,
                        return_offsets_mapping=True, return_tensors="pt", **tokenizer_kwargs)
        mask = attention_mask.bool().cpu()
        if enc["input_ids"].shape != input_ids.shape or not torch.equal(
                enc["input_ids"][mask], input_ids.cpu()[mask]):
            raise ValueError("Re-tokenized ids differ from input_ids: tokenize with the same settings")
        offsets = enc["offset_mapping"].numpy()
        weights = torch.zeros(input_ids.shape, dtype=torch.float32)
        used = []
        for i, text in enumerate(texts):
            lang = self.resolve_language(text, languages[i])
            used.append(lang)
            real = mask[i].numpy()
            weights[i, torch.from_numpy(real)] = torch.from_numpy(
                self.token_weights(text, offsets[i][real], lang).astype(np.float32))
        return TokenWeights(weights.to(input_ids.device), used)
