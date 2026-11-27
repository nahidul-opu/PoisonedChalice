from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

HIDDEN_EPS = 1e-3   # added to the per-(step, dim) std of the hidden vectors
FEATURE_EPS = 1e-6  # added to the std of the scalar and extra features
CELLS = {"gru": nn.GRU, "lstm": nn.LSTM, "rnn": nn.RNN}


def moments(array, rows, axes, batch=1024):
    # NaN-aware mean and population std of array[rows] over `axes` (0 = files; (0, 1) = files and steps), accumulated
    # in float64 batches so float16 memmaps are never loaded whole. Entries without any value get mean 0, std 1.
    s = s2 = n = 0
    for i in range(0, len(rows), batch):
        a = np.asarray(array[rows[i:i + batch]], dtype=np.float64)
        ok = np.isfinite(a)
        a = np.where(ok, a, 0.0)
        s, s2, n = s + a.sum(axes), s2 + (a * a).sum(axes), n + ok.sum(axes)
    seen = n > 0
    n = np.maximum(n, 1)
    mu = s / n
    sd = np.sqrt(np.maximum(s2 / n - mu ** 2, 0.0))
    return np.where(seen, mu, 0.0), np.where(seen, sd, 1.0)


@dataclass
class InputStats:
    """Standardisation statistics of the training rows. Their shapes fix the model's input sizes (`shapes`).

    h_mu, h_sd: [N, P * H] per (step, dim), std + HIDDEN_EPS. x_mu, x_sd: [F] per scalar feature over files and steps,
    std + FEATURE_EPS. e_mu, e_sd: [n_extra] per column, std + FEATURE_EPS. n_pools: P (0 without hidden vectors).
    """
    h_mu: np.ndarray
    h_sd: np.ndarray
    x_mu: np.ndarray
    x_sd: np.ndarray
    e_mu: np.ndarray
    e_sd: np.ndarray
    n_pools: int

    def __post_init__(self):
        for name in ("h_mu", "h_sd", "x_mu", "x_sd", "e_mu", "e_sd"):  # own copies: callers' arrays stay untouched
            setattr(self, name, np.array(getattr(self, name), dtype=np.float32, copy=True))
        self.n_pools = int(self.n_pools)
        if self.h_mu.ndim != 2 or self.h_sd.shape != self.h_mu.shape:
            raise ValueError(f"h_mu / h_sd must both be [N, P * H], got {self.h_mu.shape} and {self.h_sd.shape}")
        if self.n_pools < 0 or (self.n_pools == 0) != (self.h_mu.shape[1] == 0) or (
                self.n_pools and self.h_mu.shape[1] % self.n_pools):
            raise ValueError(f"h_mu has {self.h_mu.shape[1]} columns, which is not n_pools = {self.n_pools} times H")
        for mu, sd in (("x_mu", "x_sd"), ("e_mu", "e_sd")):
            if getattr(self, mu).ndim != 1 or getattr(self, sd).shape != getattr(self, mu).shape:
                raise ValueError(f"{mu} / {sd} must be 1-d and of equal length")
        if self.h_mu.shape[0] < 1:
            raise ValueError("InputStats needs at least one step (N >= 1)")

    @property
    def shapes(self):
        # The input sizes: n_steps (N), n_pools (P), hidden_size (H), n_scalar (F), n_extra.
        n_steps, width = self.h_mu.shape
        return {"n_steps": n_steps, "n_pools": self.n_pools, "hidden_size": width // self.n_pools if self.n_pools else 0,
                "n_scalar": len(self.x_mu), "n_extra": len(self.e_mu)}

    @classmethod
    def zeros(cls, n_steps, n_pools, hidden_size, n_scalar, n_extra):
        # Placeholder statistics (mean 0, std 1) of the given sizes, e.g. to rebuild a model before load_state_dict.
        width = n_pools * hidden_size
        return cls(np.zeros((n_steps, width)), np.ones((n_steps, width)), np.zeros(n_scalar), np.ones(n_scalar),
                   np.zeros(n_extra), np.ones(n_extra), n_pools)

    @classmethod
    def fit(cls, hid=(), x=None, e=None, rows=None, batch=1024):
        """Statistics of the training rows.

        hid: list of P pool arrays [files, N, H] (float16 memmaps are fine; [] = no hidden vectors); x: [files, N, F]
        or None; e: [files, n_extra] or None; rows: index or bool mask of the training rows (default: all). NaN and
        inf values are ignored (files without a record are NaN rows).
        """
        hid = list(hid)
        parts = hid + ([x] if x is not None else [])
        if not parts:
            raise ValueError("InputStats.fit needs hidden vectors (hid) or scalar features (x)")
        n_files, n_steps = parts[0].shape[:2]
        for a in parts:
            if a.ndim != 3 or a.shape[:2] != (n_files, n_steps):
                raise ValueError(f"hid and x arrays must be [files={n_files}, N={n_steps}, ...], got {a.shape}")
        if len({a.shape[2] for a in hid}) > 1:
            raise ValueError(f"every pool needs the same H, got {[a.shape[2] for a in hid]}")
        if e is not None and (e.ndim != 2 or e.shape[0] != n_files):
            raise ValueError(f"e must be [files={n_files}, n_extra], got {e.shape}")
        rows = np.arange(n_files) if rows is None else np.asarray(rows)
        if rows.dtype == bool:
            if rows.shape != (n_files,):
                raise ValueError(f"a bool rows mask must have shape ({n_files},), got {rows.shape}")
            rows = np.flatnonzero(rows)
        elif rows.ndim != 1 or not np.issubdtype(rows.dtype, np.integer) or (
                len(rows) and (rows.min() < 0 or rows.max() >= n_files)):
            raise ValueError(f"rows must be a bool mask or 1-d row indices in [0, {n_files})")
        if not len(rows):
            raise ValueError("InputStats.fit got no training rows")
        rows = np.sort(rows)  # sorted reads are faster on memmaps; the statistics do not depend on the order
        if hid:
            h = [moments(a, rows, 0, batch) for a in hid]
            h_mu = np.concatenate([m for m, _ in h], -1)
            h_sd = np.concatenate([s for _, s in h], -1) + HIDDEN_EPS
        else:
            h_mu = h_sd = np.zeros((n_steps, 0))
        x_mu, x_sd = moments(x, rows, (0, 1), batch) if x is not None else (np.zeros(0), np.zeros(0))
        e_mu, e_sd = moments(e, rows, 0, batch) if e is not None else (np.zeros(0), np.zeros(0))
        return cls(h_mu, h_sd, x_mu, x_sd + FEATURE_EPS, e_mu, e_sd + FEATURE_EPS, len(hid))


class InputStandardizer(nn.Module):
    """Standardises hid, x and e with InputStats held as buffers (saved in the state_dict) and checks their shapes.

    Non-finite values (files without a record, missing steps) become 0 after standardising, i.e. the training mean.
    """

    def __init__(self, stats: InputStats):
        super().__init__()
        shapes = stats.shapes
        self.n_steps, self.n_pools, self.hidden_size = shapes["n_steps"], shapes["n_pools"], shapes["hidden_size"]
        self.n_scalar, self.n_extra = shapes["n_scalar"], shapes["n_extra"]
        for name in ("h_mu", "h_sd", "x_mu", "x_sd", "e_mu", "e_sd"):  # torch.tensor copies: no memory shared with stats
            self.register_buffer(name, torch.tensor(getattr(stats, name), dtype=torch.float32))

    @property
    def shapes(self):
        return {"n_steps": self.n_steps, "n_pools": self.n_pools, "hidden_size": self.hidden_size,
                "n_scalar": self.n_scalar, "n_extra": self.n_extra}

    @staticmethod
    def _check(t, name, tail):
        # t must be [B, *tail]. A model built without this input (a 0 in tail) takes None or an empty tensor.
        if math.prod(tail) == 0:
            if t is not None and t.numel():
                raise ValueError(f"{name} was given, but the model was built without it")
            return None
        if t is None:
            raise ValueError(f"{name} is required: expected [B, {', '.join(map(str, tail))}]")
        if t.ndim != len(tail) + 1 or tuple(t.shape[1:]) != tuple(tail):
            raise ValueError(f"{name} has shape {tuple(t.shape)}, expected [B, {', '.join(map(str, tail))}]")
        return t

    @staticmethod
    def _standardize(t, mu, sd):
        z = (t.float() - mu) / sd
        return torch.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)

    def hidden(self, hid):
        hid = self._check(hid, "hid", (self.n_steps, self.n_pools * self.hidden_size))
        return None if hid is None else self._standardize(hid, self.h_mu, self.h_sd)

    def scalars(self, x):
        x = self._check(x, "x", (self.n_steps, self.n_scalar))
        return None if x is None else self._standardize(x, self.x_mu, self.x_sd)

    def extra(self, e):
        e = self._check(e, "e", (self.n_extra,))
        return None if e is None else self._standardize(e, self.e_mu, self.e_sd)


def make_probe(d_in, latent_dim, probe_hidden, dropout):
    if probe_hidden is None:
        widths = []
    elif isinstance(probe_hidden, int):
        widths = [probe_hidden]
    else:
        widths = list(probe_hidden)
    if not widths:
        return nn.Linear(d_in, latent_dim)
    layers = []
    for w in widths:
        layers += [nn.Linear(d_in, w), nn.GELU(), nn.Dropout(dropout)]
        d_in = w
    return nn.Sequential(*layers, nn.Linear(d_in, latent_dim))


class ProbeBank(nn.Module):
    """Probes on the standardised hidden input: [B, N, P * H] -> latents [B, N, out_dim].

    probe_input "block": one probe per block over its P pools side by side (N probes, P * H -> latent_dim);
                         out_dim = latent_dim.
    probe_input "pool":  one probe per (block, pool) over a single vector (N * P probes, H -> latent_dim); a block's P
                         latents are joined, out_dim = P * latent_dim.
    probe_hidden None (default) = each probe is one Linear (a linear probe); a list of widths (e.g. [64, 32]) = an MLP
    probe, [Linear -> GELU -> Dropout(dropout)] per width, then Linear(-> latent_dim); an int w = [w] (make_probe).
    `dropout` acts only inside MLP probes. shared=True: one probe for every group.
    The probes are an nn.ModuleList (`probes[g]` is the probe of group g; groups in (block, pool) order), run one
    after another.
    """

    def __init__(self, n_steps, n_pools, hidden_size, probe_input="block", latent_dim=16, probe_hidden=None,
                 shared=False, dropout=0.2):
        super().__init__()
        self.N, self.P, self.H, self.probe_input, self.shared = n_steps, n_pools, hidden_size, probe_input, shared
        groups, d_in = (n_steps, n_pools * hidden_size) if probe_input == "block" else (n_steps * n_pools, hidden_size)
        self.probes = nn.ModuleList([make_probe(d_in, latent_dim, probe_hidden, dropout)
                                     for _ in range(1 if shared else groups)])
        self.out_dim = latent_dim * (1 if probe_input == "block" else n_pools)

    def forward(self, h):
        B = h.shape[0]
        if self.probe_input == "pool":
            h = h.reshape(B, self.N * self.P, self.H)  # groups in (block, pool) order
        if self.shared:  # one probe: nn.Linear works on the last axis, so every group at once
            z = self.probes[0](h)
        else:
            z = torch.stack([probe(h[:, g]) for g, probe in enumerate(self.probes)], dim=1)  # [B, groups, latent]
        return z.reshape(B, self.N, self.out_dim)


class DepthEncoder(nn.Module):
    """Recurrent encoder over depth (SeqMIA): [B, N, n_in] -> (z [B, out_dim], attention [B, N] or None).

    cell gru / lstm / rnn with `num_layers` layers (dropout between them), optionally bidirectional. pooling "attn":
    attention weights over the steps (Linear -> tanh -> Linear, softmax over N); "last": the final state (both
    directions' final states when bidirectional).
    """

    def __init__(self, n_in, hidden=128, num_layers=5, cell="gru", bidirectional=False, pooling="attn", dropout=0.1):
        super().__init__()

        self.hidden, self.bidirectional, self.pooling = hidden, bidirectional, pooling
        self.rnn = CELLS[cell](n_in, hidden, num_layers=num_layers, batch_first=True, bidirectional=bidirectional,
                               dropout=dropout if num_layers > 1 else 0.0)
        self.out_dim = hidden * (2 if bidirectional else 1)
        d = self.out_dim
        self.attn = nn.Sequential(nn.Linear(d, d), nn.Tanh(), nn.Linear(d, 1, bias=False)) if pooling == "attn" else None

    def forward(self, u):
        h, _ = self.rnn(u)                                       # [B, N, out_dim]
        if self.attn is not None:
            a = torch.softmax(self.attn(h).squeeze(-1), dim=1)   # [B, N]
            return (a.unsqueeze(-1) * h).sum(1), a
        if self.bidirectional:  # forward direction ends at the last step, backward direction at the first
            return torch.cat([h[:, -1, :self.hidden], h[:, 0, self.hidden:]], dim=1), None
        return h[:, -1], None


def seq_head(n_in, width, dropout):
    # Head of the recurrent models: Dropout -> Linear -> ReLU -> Dropout -> Linear(-> 1).
    return nn.Sequential(nn.Dropout(dropout), nn.Linear(n_in, width), nn.ReLU(), nn.Dropout(dropout),
                         nn.Linear(width, 1))


def fc_layers(n_in, widths, dropout):
    # Head of the MLP models: [Linear -> GELU -> Dropout] per width, then Linear(-> 1).
    layers = []
    for w in widths:
        layers += [nn.Linear(n_in, w), nn.GELU(), nn.Dropout(dropout)]
        n_in = w
    return nn.Sequential(*layers, nn.Linear(n_in, 1))


def join(*parts):
    # Concatenate [B, ...] tensors along dim 1 after flattening each; None parts are skipped.
    return torch.cat([p.flatten(1) for p in parts if p is not None], dim=1)


class AttackModel(nn.Module):
    """Base of the four models: input standardisation (training statistics as buffers) and dropout on the hidden input.

    Subclasses set `arch`, keep their constructor options in `self.options` (so `config` rebuilds the model and saves
    as JSON; options must be plain Python values, not numpy) and implement forward(hid, x, e) -> logits [B] (higher =
    more likely a member).
    """
    arch = None

    def __init__(self, stats: InputStats, in_dropout, standardize=True):
        # standardize=False: inputs go in as they are (mean 0 / std 1 placeholders; non-finite values still become 0)
        super().__init__()
        self.standardizer = InputStandardizer(stats if standardize else InputStats.zeros(**stats.shapes))
        if not self.standardizer.n_pools:
            raise ValueError(f"{type(self).__name__} needs hidden vectors (InputStats with n_pools >= 1)")
        self.drop_in = nn.Dropout(in_dropout)
        self.options = {}

    def standardized(self, hid, x, e):
        # (hidden [B, N, P*H] after dropout, scalars [B, N, F], extra [B, n_extra]), each standardised, or None.
        sizes = {t.shape[0] for t in (hid, x, e) if t is not None}
        if len(sizes) > 1:
            raise ValueError(f"hid, x and e have different batch sizes {sorted(sizes)}")
        h = self.standardizer.hidden(hid)
        return (None if h is None else self.drop_in(h)), self.standardizer.scalars(x), self.standardizer.extra(e)

    @property
    def config(self):
        return {"arch": self.arch, **self.options}

    @property
    def shapes(self):
        return self.standardizer.shapes

    def n_weights(self):
        return sum(p.numel() for p in self.parameters())

    def describe(self):
        s = self.shapes
        return (f"{type(self).__name__}: N={s['n_steps']} steps, P={s['n_pools']} pools x H={s['hidden_size']}, "
                f"F={s['n_scalar']} scalars, {s['n_extra']} extra; {self.n_weights():,} weights")
