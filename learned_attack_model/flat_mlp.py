"""Model 4, FlatMLP: every input in one long vector, then fully connected layers.

The FlatNet of learned_attack/mlp_playground.ipynb: the standardised hidden vectors of every selected block flattened
(N * P * H values), the flattened scalar features and the extra file features go through [Linear -> GELU -> Dropout]
per width in `hidden`, then Linear(-> 1). Almost all weights sit in the first layer.

    [hid_1 ; ... ; hid_N (N*P*H) ; x (N*F) ; e] -> FC -> logit
"""
from __future__ import annotations

from .layers import AttackModel, InputStats, fc_layers, join


class FlatMLP(AttackModel):
    arch = "flat_mlp"

    def __init__(self, stats: InputStats, hidden=[256, 64], dropout=0.2, in_dropout=0.2, standardize=True):
        o = dict(hidden=list(hidden), dropout=dropout, in_dropout=in_dropout, standardize=standardize)
        super().__init__(stats, o["in_dropout"], o["standardize"])
        s = self.shapes
        n_in = s["n_steps"] * (s["n_pools"] * s["hidden_size"] + s["n_scalar"]) + s["n_extra"]
        self.head = fc_layers(n_in, o["hidden"], o["dropout"])
        self.options = o

    def forward(self, hid=None, x=None, e=None):
        h, x, e = self.standardized(hid, x, e)
        return self.head(join(h, x, e)).squeeze(-1)
