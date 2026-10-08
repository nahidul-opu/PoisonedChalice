import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

TARGET_FPR = 0.01


def _clean(labels, scores):
    """Drop rows without a label; NaN scores become -inf (never flagged as member)."""
    labels = pd.Series(labels).reset_index(drop=True)
    scores = np.asarray(scores, dtype=float)
    keep = labels.notna().to_numpy()
    labels = labels[keep].astype(bool).to_numpy()
    scores = np.where(np.isnan(scores[keep]), -np.inf, scores[keep])
    return labels, scores


def auc_roc(labels, scores) -> float:
    labels, scores = _clean(labels, scores)
    if labels.all() or not labels.any():
        return float("nan")
    finite = np.where(np.isinf(scores), np.nanmin(scores[np.isfinite(scores)]) - 1, scores)
    return float(roc_auc_score(labels, finite))


def threshold_at_fpr(labels, scores, target_fpr: float = TARGET_FPR) -> float:
    """Lowest score threshold whose FPR on non-members is <= target_fpr.

    A sample is flagged as member when score >= threshold.
    """
    labels, scores = _clean(labels, scores)
    neg = np.sort(scores[~labels])[::-1]
    if len(neg) == 0:
        return float("-inf")
    allowed = int(np.floor(target_fpr * len(neg)))  # non-members we may flag
    if allowed >= len(neg):
        return float("-inf")
    # Flag strictly above the (allowed+1)-th highest non-member score.
    return float(np.nextafter(neg[allowed], np.inf))


def tpr_at_fpr(labels, scores, target_fpr: float = TARGET_FPR) -> float:
    labels, scores = _clean(labels, scores)
    if not labels.any():
        return float("nan")
    thr = threshold_at_fpr(labels, scores, target_fpr)
    return float((scores[labels] >= thr).mean())


def caught_members(labels, scores, target_fpr: float = TARGET_FPR) -> np.ndarray:
    """Boolean mask over the input rows: true member flagged at target_fpr."""
    thr = threshold_at_fpr(labels, scores, target_fpr)
    s = np.asarray(scores, dtype=float)
    is_member = pd.Series(labels).fillna(False).astype(bool).to_numpy()
    return is_member & ~np.isnan(s) & (s >= thr)


def roc_points(labels, scores):
    labels, scores = _clean(labels, scores)
    finite = np.where(np.isinf(scores), np.nanmin(scores[np.isfinite(scores)]) - 1, scores)
    fpr, tpr, _ = roc_curve(labels, finite)
    return fpr, tpr
