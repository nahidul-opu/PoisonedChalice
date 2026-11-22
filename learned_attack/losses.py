"""Training loss for binary attack models (member = 1, non-member = 0): Loss = BCE + nov_weight * L_nov.

BCE is plain ``BCEWithLogitsLoss`` over all rows. L_nov looks only at the members and asks the model being trained to
put them above its own 1%-FPR line, valuing members the baseline attacks miss more than members they already catch:

- easy member: caught by at least one baseline at 1% FPR over the training rows (training labels only)
- hard member: missed by every baseline
- non-members get no L_nov term; they enter through BCE and through the line tau

Per member i with logit s_i, in each batch:

    tau   = the (k+1)-th largest of the last `bank_size` non-member logits seen in training, k = floor(fpr * n)
            (the rule of utilities.metrics.threshold_at_fpr)
    line  = tau + (mean(s_j) - mean(s_j).detach()) over the batch's non-members j  # value tau, see below
    m_i   = (s_i - line) / temperature                     # < 0: missed, > 0: detected
    l_i   = miss_i * sigmoid(-m_i) + detect_i * sigmoid(m_i)
    L_nov = mean of l_i over the batch's members

(miss_i, detect_i) = (miss_easy, detect_easy) or (miss_hard, detect_hard); defaults easy (+1, 0), hard (+1, -1).
Only the gap miss - detect moves the model: dl_i/ds_i = -(miss_i - detect_i) * sigmoid(m_i) * sigmoid(-m_i) /
temperature, largest at the line ((miss - detect) / (4 * temperature)). L_nov is 0 until `min_bank` non-member
logits have been seen, and in batches without members.

Why `line` and not tau alone: tau comes from stored logits and carries no gradient, so with tau alone raising every
logit by the same amount looks like progress to L_nov, although the line follows a few hundred steps later; training
then drifts all logits upward and BCE pays for it (StarCoder2-3B smoke run: train BCE 1.17 against 0.69). Letting the
line's gradient follow the batch's non-member mean makes L_nov unchanged when a constant is added to every logit: the
members' push up is matched by an equal total push down spread over the batch's non-members.
``shift_invariant=False`` restores tau alone (for comparison).

Usage (the loss reads the baseline score files itself)::

    from losses import HardSampleBCELoss

    loss_fn = HardSampleBCELoss(
        sample_ids=train_ids, labels=train_y,      # [n] training rows, in the order of the training tensors
        baselines_dir="Output/Baselines", model="bigcode_starcoder2-3b", baselines=["LOSS", "MINK20"],
        split="fit", eval_set="all")               # -> submission_<model>_<name>_<split>_<eval_set>.csv
    for seed in seeds:
        loss_fn.reset()                            # empty the non-member bank for each new model
        ...
        loss = loss_fn(logits, y[idx], idx)        # idx = positions of the batch rows in sample_ids
        loss_fn.last                               # {"bce", "nov", "tau", "n_members"} of the last batch

``baseline_files={"LOSS": path, ...}`` gives the files directly instead of ``baselines_dir`` / ``model`` /
``baselines``. ``nov_weight=0`` is exactly ``BCEWithLogitsLoss()`` and reads no file. The labels are training labels:
never the rows you evaluate. The module needs only numpy, pandas and torch (no project imports).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F


def threshold_at_fpr(labels, scores, fpr: float = 0.01) -> float:
    """Lowest threshold whose FPR on the non-members is <= fpr; a file is flagged when score >= threshold.

    Same rule as ``utilities.metrics.threshold_at_fpr``: with k = floor(fpr * n_non_members), flag strictly above the
    (k+1)-th highest non-member score. NaN scores count as -inf (never flagged).
    """
    labels = np.asarray(labels).astype(bool)
    scores = np.asarray(scores, dtype=float)
    neg = np.sort(np.where(np.isnan(scores[~labels]), -np.inf, scores[~labels]))[::-1]
    allowed = int(np.floor(fpr * len(neg)))  # non-members that may be flagged
    if len(neg) == 0 or allowed >= len(neg):
        return float("-inf")
    return float(np.nextafter(neg[allowed], np.inf))


def baseline_catches(baseline_scores: pd.DataFrame, labels, fpr: float = 0.01) -> pd.DataFrame:
    """Boolean DataFrame like `baseline_scores`: True where the row is a member and that baseline flags it at `fpr`.

    baseline_scores: one column per baseline, higher = more likely a member. labels: [n] bool or 0/1, True = member.
    Each baseline's threshold comes from the non-members among these rows (``threshold_at_fpr``); NaN = not caught.
    """
    labels = np.asarray(labels).astype(bool)
    if len(labels) != len(baseline_scores):
        raise ValueError(f"{len(labels)} labels but {len(baseline_scores)} baseline scores")
    caught = {}
    for name, col in baseline_scores.items():
        s = col.to_numpy(dtype=float)
        caught[name] = labels & ~np.isnan(s) & (s >= threshold_at_fpr(labels, s, fpr))
    return pd.DataFrame(caught, index=baseline_scores.index)


def baseline_path(baselines_dir, model: str, name: str, split: str = "fit", eval_set: str = "all") -> Path:
    """Score file of one baseline run: <baselines_dir>/submission_<model>_<name>_<split>_<eval_set>.csv.
    model is the file-name form (e.g. "bigcode_starcoder2-3b"; "/" in an HF id becomes "_")."""
    return Path(baselines_dir) / f"submission_{model.replace('/', '_')}_{name}_{split}_{eval_set}.csv"


def load_baseline_scores(files, sample_ids) -> pd.DataFrame:
    """Scores of `sample_ids` from baseline score files, one column per baseline, rows in the order of `sample_ids`.

    files: mapping name -> path, or a sequence of paths (named by file stem). Each file is a CSV with columns
        sample_id, membership_score (higher = more likely a member). NaN scores stay NaN.
    Raises if a file is missing, repeats a sample_id, or lacks any of `sample_ids`.
    """
    if not isinstance(files, Mapping):
        files = {Path(f).stem: f for f in files}
    index = pd.Index(np.asarray(sample_ids).astype(str), name="sample_id")
    if index.has_duplicates:
        raise ValueError("sample_ids repeat ids")
    columns = {}
    for name, path in files.items():
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"baseline {name}: no score file {path}")
        frame = pd.read_csv(path, usecols=["sample_id", "membership_score"], dtype={"sample_id": str})
        if frame["sample_id"].duplicated().any():
            raise ValueError(f"baseline {name}: {path} repeats sample_ids")
        scores = frame.set_index("sample_id")["membership_score"].astype(float)
        missing = index.difference(scores.index)
        if len(missing):
            raise ValueError(f"baseline {name}: {path} lacks {len(missing):,} of {len(index):,} ids "
                             f"(e.g. {missing[0]})")
        columns[name] = scores.reindex(index)
    return pd.DataFrame(columns, index=index)


class HardSampleBCELoss(nn.Module):
    """Loss = BCE + nov_weight * L_nov (see the module docstring for the formulas).

    Parameters
        sample_ids, labels: [n] ids and labels (bool or 0/1, True = member) of the training rows, in the order of the
            training tensors; needed when nov_weight > 0. Training labels only.
        baselines_dir, model, baselines, split, eval_set: the score files ``baseline_path(baselines_dir, model, name,
            split, eval_set)`` for each name in `baselines`; or
        baseline_files: mapping name -> path (or a sequence of paths) instead of those five.
        miss_easy, detect_easy, miss_hard, detect_hard: L_nov value of a missed / detected easy or hard member
            (positive = penalty, negative = reward); detect must not exceed miss.
        temperature: T in m = (logit - tau) / T, in logit units (> 0).
        nov_weight: weight of L_nov (0 = plain BCE, no file read).
        fpr: false-positive rate of the line (0.01 = 1% FPR); used for the baselines' catches and for tau.
        bank_size: number of recent non-member logits kept for tau.
        min_bank: L_nov is 0 until the bank holds this many logits.
        reference: "bank" (tau from the stored non-member logits, as above) or "batch": the reference is the mean
            logit of the batch's top `top_frac` non-members, computed with gradient (no bank; needs larger batches).
        top_frac: share of the batch's non-members averaged for reference="batch".
        shift_invariant: the line's gradient follows the batch's non-member mean (default; see the module
            docstring). False = tau alone, held fixed.

    After init (nov_weight > 0): ``scores`` (DataFrame [n, baselines]), ``caught`` (bool DataFrame [n, baselines]:
    member caught by that baseline), ``labels``, ``easy`` and ``hard`` (bool [n], members only), and the buffers
    ``miss`` / ``detect`` ([n], 0 for non-members). ``last``: bce, nov, tau (None while the bank is short) and
    n_members of the last batch, as floats. ``reset()`` empties the bank (call it before training each new model).

    forward(logits, targets, index): `index` = positions of the batch rows in sample_ids (tensor, array or slice);
    required when nov_weight > 0. On the first batch after init or reset, targets are checked against the labels.
    """

    def __init__(self, sample_ids=None, labels=None, baselines_dir=None, model: str | None = None,
                 baselines: Sequence[str] | None = None, split: str = "fit", eval_set: str = "all",
                 baseline_files=None, miss_easy: float = 1.0, detect_easy: float = 0.0, miss_hard: float = 1.0,
                 detect_hard: float = -1.0, temperature: float = 1.0, nov_weight: float = 1.0, fpr: float = 0.01,
                 bank_size: int = 4096, min_bank: int = 1000, shift_invariant: bool = True,
                 reference: str = "bank", top_frac: float = 0.05):
        super().__init__()
        if not nov_weight >= 0:
            raise ValueError(f"nov_weight must be >= 0, got {nov_weight}")
        if not temperature > 0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        if not 0 < fpr < 1:
            raise ValueError(f"fpr must be in (0, 1), got {fpr}")
        if not 1 <= min_bank <= bank_size:
            raise ValueError(f"need 1 <= min_bank <= bank_size, got min_bank={min_bank}, bank_size={bank_size}")
        for kind, miss, detect in (("easy", miss_easy, detect_easy), ("hard", miss_hard, detect_hard)):
            if not all(math.isfinite(v) for v in (miss, detect)):
                raise ValueError(f"miss_{kind} and detect_{kind} must be finite, got {miss}, {detect}")
            if detect > miss:
                raise ValueError(f"detect_{kind} ({detect}) > miss_{kind} ({miss}) would push {kind} members below "
                                 "the line")
        if reference not in ("bank", "batch"):
            raise ValueError(f"reference must be 'bank' or 'batch', got {reference!r}")
        if not 0 < top_frac <= 1:
            raise ValueError(f"top_frac must be in (0, 1], got {top_frac}")
        self.reference, self.top_frac = reference, float(top_frac)
        self.values = {"easy": (float(miss_easy), float(detect_easy)), "hard": (float(miss_hard), float(detect_hard))}
        self.temperature, self.nov_weight, self.fpr = float(temperature), float(nov_weight), float(fpr)
        self.bank_size, self.min_bank = int(bank_size), int(min_bank)
        self.shift_invariant = bool(shift_invariant)
        self.scores =self.caught = self.labels = self.easy = self.hard = None
        self.register_buffer("miss", None)
        self.register_buffer("detect", None)
        self.reset()
        if not nov_weight:
            return
        if sample_ids is None or labels is None:
            raise ValueError("nov_weight > 0 needs sample_ids and labels")
        if pd.isna(np.asarray(labels, dtype=object)).any():
            raise ValueError("labels contain missing values; pass the labelled training rows only")
        labels = np.asarray(labels).astype(bool)
        if len(labels) != len(sample_ids):
            raise ValueError(f"{len(sample_ids)} sample_ids but {len(labels)} labels")
        if baseline_files is None:
            if baselines_dir is None or model is None or not baselines:
                raise ValueError("nov_weight > 0 needs baseline_files, or baselines_dir, model and baselines")
            baseline_files = {b: baseline_path(baselines_dir, model, b, split, eval_set) for b in baselines}
        self.scores = load_baseline_scores(baseline_files, sample_ids)
        self.caught = baseline_catches(self.scores, labels, fpr)
        self.labels = labels
        self.easy = labels & self.caught.any(axis=1).to_numpy()
        self.hard = labels & ~self.easy
        miss = np.where(self.easy, miss_easy, np.where(self.hard, miss_hard, 0.0))
        detect = np.where(self.easy, detect_easy, np.where(self.hard, detect_hard, 0.0))
        self.miss = torch.tensor(miss, dtype=torch.float32)
        self.detect = torch.tensor(detect, dtype=torch.float32)

    def reset(self):
        """Empty the non-member bank (call before training each new model) and clear `last`."""
        self._bank = None
        self._checked = False
        self.last = {}

    def threshold(self):
        """Current line tau (a 0-d tensor, no gradient), or None while the bank holds fewer than min_bank logits."""
        if self._bank is None or len(self._bank) < self.min_bank:
            return None
        k = int(math.floor(self.fpr * len(self._bank)))  # non-members allowed above the line
        return torch.topk(self._bank, k + 1).values[-1]

    def _push(self, neg: torch.Tensor):
        """Add a batch's non-member logits to the bank, keeping the latest `bank_size`."""
        neg = neg.detach().float().reshape(-1)
        if neg.numel() == 0:
            return
        bank = neg if self._bank is None else torch.cat([self._bank.to(neg.device), neg])
        self._bank = bank[-self.bank_size:]

    def _rows(self, buffer: torch.Tensor, index, logits: torch.Tensor) -> torch.Tensor:
        if isinstance(index, torch.Tensor):
            index = index.to(buffer.device)
        return buffer[index].to(logits.device, logits.dtype)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, index=None) -> torch.Tensor:
        targets = targets.to(logits.dtype)
        bce = F.binary_cross_entropy_with_logits(logits, targets)
        if not self.nov_weight:
            self.last = {"bce": bce.item(), "nov": 0.0, "tau": None, "n_members": int((targets > 0.5).sum())}
            return bce
        if index is None:
            raise ValueError("nov_weight > 0 needs index (positions of the batch rows in sample_ids)")
        member = targets > 0.5
        if not self._checked:
            expected = torch.as_tensor(self.labels)[index.cpu() if isinstance(index, torch.Tensor) else index]
            if not torch.equal(expected.reshape(-1), member.cpu().reshape(-1)):
                raise ValueError("targets do not match the labels at `index`: is index the rows' positions in "
                                 "sample_ids?")
            self._checked = True
        nov = logits.new_zeros(())
        if self.reference == "batch":
            # reference = mean logit of the batch's top `top_frac` non-members, with gradient: a shift or stretch of
            # all logits changes nothing, and only those top non-members are pushed down
            neg = logits[~member]
            tau = None
            if member.any() and neg.numel():
                tau = neg.topk(max(1, math.ceil(self.top_frac * neg.numel()))).values.mean()
                m = (logits[member] - tau) / self.temperature
                miss = self._rows(self.miss, index, logits)[member]
                detect = self._rows(self.detect, index, logits)[member]
                nov = (miss * torch.sigmoid(-m) + detect * torch.sigmoid(m)).mean()
            self.last = {"bce": bce.item(), "nov": nov.item(), "tau": None if tau is None else tau.item(),
                         "n_members": int(member.sum())}
            return bce + self.nov_weight * nov
        self._push(logits[~member])
        tau = self.threshold()
        if tau is not None and member.any():
            line = tau.to(logits.dtype)
            if self.shift_invariant and not member.all():
                neg_mean = logits[~member].mean()
                line = line + (neg_mean - neg_mean.detach())  # value tau; gradient follows the batch's non-members
            m = (logits[member] - line) / self.temperature
            miss = self._rows(self.miss, index, logits)[member]
            detect = self._rows(self.detect, index, logits)[member]
            nov = (miss * torch.sigmoid(-m) + detect * torch.sigmoid(m)).mean()
        self.last = {"bce": bce.item(), "nov": nov.item(), "tau": None if tau is None else tau.item(),
                     "n_members": int(member.sum())}
        return bce + self.nov_weight * nov

    def extra_repr(self) -> str:
        files = None if self.scores is None else list(self.scores.columns)
        counts = "" if self.easy is None else f", easy={int(self.easy.sum())}, hard={int(self.hard.sum())}"
        return (f"baselines={files}{counts}, values={self.values}, temperature={self.temperature}, "
                f"nov_weight={self.nov_weight}, fpr={self.fpr}, bank_size={self.bank_size}, min_bank={self.min_bank}, "
                f"shift_invariant={self.shift_invariant}, reference={self.reference!r}, top_frac={self.top_frac}")
