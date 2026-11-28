from __future__ import annotations

import inspect

from .depth_gru import DepthGRU
from .flat_mlp import FlatMLP
from .layers import AttackModel, InputStats
from .probe_gru import ProbeGRU
from .probe_mlp import ProbeMLP

MODELS = {cls.arch: cls for cls in (DepthGRU, ProbeGRU, ProbeMLP, FlatMLP)}


def model_options(arch):
    # The options of one architecture and their defaults.
    if arch not in MODELS:
        raise ValueError(f"unknown arch {arch!r}; one of {list(MODELS)}")
    params = list(inspect.signature(MODELS[arch]).parameters.values())[1:]  # skip stats
    return {p.name: p.default for p in params}


def build_model(arch, stats: InputStats, **options) -> AttackModel:
    """A new model of architecture `arch` for the input sizes of `stats`; unknown options raise."""
    unknown = set(options) - set(model_options(arch))
    if unknown:
        raise ValueError(f"unknown {arch} options {sorted(unknown)}; allowed: {sorted(model_options(arch))}")
    return MODELS[arch](stats, **options)


def rebuild_model(config, shapes, state_dict=None) -> AttackModel:
    """The model of `config` (model.config) and `shapes` (model.shapes), with `state_dict` loaded if given."""
    options = {k: v for k, v in config.items() if k != "arch"}
    model = build_model(config["arch"], InputStats.zeros(**shapes), **options)
    if state_dict is not None:
        model.load_state_dict(state_dict)
    return model


__all__ = ["AttackModel", "DepthGRU", "FlatMLP", "InputStats", "MODELS", "ProbeGRU", "ProbeMLP", "build_model",
           "model_options", "rebuild_model"]
