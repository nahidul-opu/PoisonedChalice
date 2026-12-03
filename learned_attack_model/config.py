"""Run configs: one JSON file per run.

    {
      "name":   "probe_gru_linear",                      run folder name (letters, digits, . _ = + -)
      "arch":   "probe_gru",                             depth_gru | probe_gru | probe_mlp | flat_mlp
      "model":  {"latent_dim": 16, "num_layers": 2},     build_model options of that arch (model_options(arch))
      "inputs": {"pools": ["mean_pool"], "scalars": [], "blocks": 10},
      "train":  {"lr": 1e-4, "seeds": [0]},
      "notes":  "free text"
    }

inputs.pools names vectors of the hidden store (mean_pool, weighted_pool, last_token) or their step differences
over the run's blocks (mean_pool_delta, weighted_pool_delta, last_token_delta; built and cached by data.py).
Left-out keys take their defaults (TRAIN_DEFAULTS, INPUT_DEFAULTS, the arch's model defaults);
"""
from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from . import build_model, model_options
from .layers import InputStats

TRAIN_DEFAULTS = dict(
    lr=1e-4,               # AdamW learning rate
    weight_decay=1e-4,     # AdamW weight decay, on weight matrices only (not biases)
    batch_size=64,
    epochs=100,            # at most this many epochs per seed
    patience=10,           # stop after this many epochs without a better dev metric
    seeds=[0],             # one model per seed; scores are the mean logit over the seeds
    warmup_epochs=0,       # linear learning-rate warmup over this many epochs
    clip_norm=None,        # gradient-norm clipping (None = off)
    select_on="auc",       # dev metric for early stopping and the best epoch: auc | tpr (TPR@1%FPR) | pauc
    select_max_fpr=0.05,   # pauc: partial AUC up to this FPR
    eval_batch_size=1024,  # batch size for scoring
    loss="bce",            # training loss: bce | pauc | bce+pauc (pauc = LibAUC's pAUC_DRO_Loss on sigmoid(logit))
    pauc_lambda=1.0,       # pauc: KL temperature (LibAUC Lambda); small = only the top non-members, large = full AUC
    pauc_gamma=0.9,        # pauc: moving-average rate of the per-member estimate (LibAUC gamma)
    pauc_margin=1.0,       # pauc: squared-hinge margin on sigmoid scores
    pauc_weight=1.0,       # bce+pauc: loss = BCE + pauc_weight * pAUC
)
LOSSES = ("bce", "pauc", "bce+pauc")
INPUT_DEFAULTS = dict(pools=None, scalars=None, blocks=None)


def _check_keys(section, given, allowed):
    unknown = set(given) - set(allowed)
    if unknown:
        raise ValueError(f"unknown {section} keys {sorted(unknown)}; allowed: {sorted(allowed)}")


def _check_names(key, value):
    if value is None:
        return None
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value) or len(set(value)) != len(value):
        raise ValueError(f"inputs.{key} must be null or a list of distinct names, got {value!r}")
    return list(value)


@dataclass
class Inputs:
    pools: list | None = None
    scalars: list | None = None
    blocks: int | list | str | None = None

    def __post_init__(self):
        self.pools = _check_names("pools", self.pools)
        self.scalars = _check_names("scalars", self.scalars)
        b = self.blocks
        if b is None or b == "all":
            b = None
        elif isinstance(b, list):
            b = sorted(b)
        self.blocks = b


@dataclass
class TrainConfig:
    lr: float = TRAIN_DEFAULTS["lr"]
    weight_decay: float = TRAIN_DEFAULTS["weight_decay"]
    batch_size: int = TRAIN_DEFAULTS["batch_size"]
    epochs: int = TRAIN_DEFAULTS["epochs"]
    patience: int = TRAIN_DEFAULTS["patience"]
    seeds: list = field(default_factory=lambda: list(TRAIN_DEFAULTS["seeds"]))
    warmup_epochs: int = TRAIN_DEFAULTS["warmup_epochs"]
    clip_norm: float | None = TRAIN_DEFAULTS["clip_norm"]
    select_on: str = TRAIN_DEFAULTS["select_on"]
    select_max_fpr: float = TRAIN_DEFAULTS["select_max_fpr"]
    eval_batch_size: int = TRAIN_DEFAULTS["eval_batch_size"]
    loss: str = TRAIN_DEFAULTS["loss"]
    pauc_lambda: float = TRAIN_DEFAULTS["pauc_lambda"]
    pauc_gamma: float = TRAIN_DEFAULTS["pauc_gamma"]
    pauc_margin: float = TRAIN_DEFAULTS["pauc_margin"]
    pauc_weight: float = TRAIN_DEFAULTS["pauc_weight"]

    def __post_init__(self):
        if self.loss not in LOSSES:
            raise ValueError(f"train.loss must be one of {LOSSES}, got {self.loss!r}")
        if self.pauc_lambda <= 0 or not 0 < self.pauc_gamma <= 1 or self.pauc_weight < 0:
            raise ValueError("train.pauc_lambda must be > 0, pauc_gamma in (0, 1] and pauc_weight >= 0")


@dataclass
class RunConfig:
    name: str
    arch: str
    model: dict = field(default_factory=dict)
    inputs: Inputs = field(default_factory=Inputs)
    train: TrainConfig = field(default_factory=TrainConfig)
    notes: str = ""

    def __post_init__(self):
        if isinstance(self.inputs, dict):
            _check_keys("inputs", self.inputs, INPUT_DEFAULTS)
            self.inputs = Inputs(**self.inputs)

        if isinstance(self.train, dict):
            _check_keys("train", self.train, TRAIN_DEFAULTS)
            self.train = TrainConfig(**self.train)
            
        self.model = resolve_model_options(self.arch, self.model)

    def to_dict(self):
        return {"name": self.name, "arch": self.arch, "model": copy.deepcopy(self.model),
                "inputs": {k: copy.deepcopy(getattr(self.inputs, k)) for k in INPUT_DEFAULTS},
                "train": {k: copy.deepcopy(getattr(self.train, k)) for k in TRAIN_DEFAULTS}, "notes": self.notes}

    @classmethod
    def from_dict(cls, d):
        if not isinstance(d, dict):
            raise ValueError(f"a run config must be a JSON object, got {type(d).__name__}")
        _check_keys("run config", d, ("name", "arch", "model", "inputs", "train", "notes"))
        missing = {"name", "arch"} - set(d)
        if missing:
            raise ValueError(f"run config is missing {sorted(missing)}")
        return cls(**copy.deepcopy(d))


def resolve_model_options(arch, options):
    _check_keys(f"{arch} model", options, model_options(arch))  # also raises for an unknown arch
    model = build_model(arch, InputStats.zeros(n_steps=2, n_pools=1, hidden_size=2, n_scalar=1), **options)
    return model.options


def load_config(path) -> RunConfig:
    """The run config in a JSON file (defaults filled in, every setting checked)."""
    path = Path(path)
    try:
        d = json.loads(path.read_text())
    except json.JSONDecodeError as err:
        raise ValueError(f"{path}: not valid JSON ({err})") from err
    try:
        return RunConfig.from_dict(d)
    except (TypeError, ValueError) as err:
        raise ValueError(f"{path}: {err}") from err


def save_config(cfg: RunConfig, path):
    Path(path).write_text(json.dumps(cfg.to_dict(), indent=2) + "\n")
