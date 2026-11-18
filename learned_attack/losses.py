"""Hard-sample losses for binary attack models (member = 1, non-member = 0).

Per-file weights from baseline attacks (fixed per file), and a focal term (recomputed every batch):

- **Baseline rank** ``baseline_rank`` (label-free, recommended): r in [0, 1] = how member-like the baselines find the
  file. Weighting by r puts the files at the top of the baseline score range first: the low-FPR region, members and
  non-members alike. It does not use labels, so it leaves P(member | features) unchanged.
- **Baseline hardness** ``baseline_hardness`` (uses labels): d = 1 - r for members, r for non-members, i.e. the files
  the baselines get wrong. Caution: weighting by d reverses, in the weighted training data, the relation between the
  baseline-like features and membership (on StarCoder2-3B fit, LOSS AUC 0.527 -> 0.38 at alpha = 2), so a model that
  sees those features learns it backwards and its AUC drops.
- **Focal term** ``HardSampleBCELoss(focal_gamma)``: files the model being trained still gets wrong, ``(1 - p_t)^gamma``.

Usage::

    from losses import HardSampleBCELoss, baseline_rank, hardness_weights

    r = baseline_rank({"LOSS": loss_scores, "MINKPP20": minkpp_scores}, groups=lang_train)
    w = torch.tensor(hardness_weights(r, alpha=2.0))
    loss_fn = HardSampleBCELoss(focal_gamma=2.0)
    ...
    loss = loss_fn(logits, y[idx], w[idx])

With ``alpha=0`` (or no weights) and ``focal_gamma=0`` it equals ``nn.BCEWithLogitsLoss()``.
The hardness uses labels: compute it on training rows only, never on the rows you evaluate.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F


def baseline_rank(baseline_scores, groups=None) -> np.ndarray:
    """Label-free r in [0, 1] per file: how member-like the baselines find it (1 = top of every baseline).

    baseline_scores: one baseline as an array [n], several as an array [n, B], a DataFrame or a mapping
        name -> array [n]. Every score must be oriented so that higher = more likely a member.
    groups: optional [n] group keys (e.g. language); ranks are then computed within each group.

    Each baseline's scores are turned into percentile ranks (within the group); r = their mean.
    Files with a NaN score for any baseline get NaN.
    """
    if isinstance(baseline_scores, pd.DataFrame):
        frame = baseline_scores.reset_index(drop=True)
    elif isinstance(baseline_scores, Mapping):
        frame = pd.DataFrame({k: np.asarray(v, dtype=float) for k, v in baseline_scores.items()})
    else:
        a = np.asarray(baseline_scores, dtype=float)
        frame = pd.DataFrame(a[:, None] if a.ndim == 1 else a)
    if groups is None:
        ranks = frame.rank(pct=True)
    else:
        groups = np.asarray(groups)
        if len(groups) != len(frame):
            raise ValueError(f"{len(groups)} groups but {len(frame)} baseline scores")
        ranks = frame.groupby(groups).rank(pct=True)
    return ranks.mean(axis=1, skipna=False).to_numpy()


def baseline_hardness(baseline_scores, labels, groups=None) -> np.ndarray:
    """Hardness d in [0, 1] per file: how wrong the baselines are about it (0 = easy, 1 = hard).

    d = 1 - r for members and r for non-members, with r = ``baseline_rank(baseline_scores, groups)``.
    labels: [n] bool or 0/1, True = member (training labels only). NaN where r is NaN.
    Weighting by d reverses the baselines' signal in the weighted data (see the module docstring);
    prefer ``baseline_rank`` when the model's inputs include baseline-like features.
    """
    labels = np.asarray(labels).astype(bool)
    r = baseline_rank(baseline_scores, groups)
    if len(r) != len(labels):
        raise ValueError(f"{len(r)} baseline scores but {len(labels)} labels")
    return np.where(labels, 1 - r, r)


def hardness_weights(hardness, alpha: float = 2.0, gamma: float = 1.0) -> np.ndarray:
    """Loss weights w = 1 + alpha * d^gamma, normalised to mean 1; files with NaN get weight 1.

    d: ``baseline_rank`` (r) or ``baseline_hardness`` values in [0, 1].

    alpha = 0 gives all ones (plain BCE). With gamma = 1 the hardest file weighs (1 + alpha) times the easiest.
    """
    if alpha < 0 or gamma <= 0:
        raise ValueError(f"need alpha >= 0 and gamma > 0, got alpha={alpha}, gamma={gamma}")
    d = np.asarray(hardness, dtype=float)
    w = 1 + alpha * d ** gamma
    known = ~np.isnan(w)
    if known.any():
        w = w / w[known].mean()
    w[~known] = 1.0
    return w.astype(np.float32)


class HardSampleBCELoss(nn.Module):
    """BCE with logits, with optional per-file weights and an optional focal term.

    loss_i = w_i * (1 - p_t,i)^focal_gamma * BCE_i, where p_t = the predicted probability of the true class.
    forward(logits, targets, weights=None): logits and targets of the same shape; weights broadcastable to it
    (e.g. ``hardness_weights`` of the batch rows). reduction: "mean" (default), "sum" or "none".
    focal_gamma = 0 and no weights: identical to nn.BCEWithLogitsLoss.
    """

    def __init__(self, focal_gamma: float = 0.0, reduction: str = "mean"):
        super().__init__()
        if focal_gamma < 0:
            raise ValueError(f"focal_gamma must be >= 0, got {focal_gamma}")
        if reduction not in ("mean", "sum", "none"):
            raise ValueError(f"reduction must be 'mean', 'sum' or 'none', got {reduction!r}")
        self.focal_gamma = focal_gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor | None = None):
        targets = targets.to(logits.dtype)
        loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        if self.focal_gamma:
            p_t = torch.exp(-loss)  # BCE = -log p_t
            loss = (1 - p_t) ** self.focal_gamma * loss
        if weights is not None:
            loss = loss * weights.to(loss.device, loss.dtype)
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss

    def extra_repr(self) -> str:
        return f"focal_gamma={self.focal_gamma}, reduction={self.reduction!r}"
