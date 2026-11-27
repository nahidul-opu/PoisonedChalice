"""Model 3, ProbeMLP: per-block probes, their latent vectors joined, then fully connected layers.

The ProbeNet of learned_attack/mlp_playground.ipynb. Each selected block (or (block, pool) with probe_input="pool")
has its own probe, linear or an MLP (`probe_hidden`), mapping its hidden vectors to `latent_dim` values. The latents of
all blocks, the flattened scalar features and the extra file features go through [Linear -> GELU -> Dropout] per width
in `hidden`, then Linear(-> 1). Trained end to end.

One difference from ProbeNet: the dropout inside MLP probes is its own option, `probe_dropout`, where ProbeNet used the
FC `dropout` for both (both default to 0.2). It has no effect with linear probes (probe_hidden=None).

    [probe_1(hid_1) ; ... ; probe_N(hid_N) ; x (N*F) ; e] -> FC -> logit
"""
from __future__ import annotations

from .layers import AttackModel, InputStats, ProbeBank, fc_layers, join


class ProbeMLP(AttackModel):
    arch = "probe_mlp"

    def __init__(self, stats: InputStats, probe_input="block", latent_dim=16, probe_hidden=None, share_probes=False,
                 probe_dropout=0.2, hidden=[128, 32], dropout=0.2, in_dropout=0.2, standardize=True):
        o = dict(probe_input=probe_input, latent_dim=latent_dim, probe_hidden=probe_hidden,
                 share_probes=share_probes, probe_dropout=probe_dropout, hidden=list(hidden), dropout=dropout,
                 in_dropout=in_dropout, standardize=standardize)
        super().__init__(stats, o["in_dropout"], o["standardize"])
        s = self.shapes
        self.probes = ProbeBank(s["n_steps"], s["n_pools"], s["hidden_size"], o["probe_input"], o["latent_dim"],
                                o["probe_hidden"], o["share_probes"], o["probe_dropout"])
        n_in = s["n_steps"] * (self.probes.out_dim + s["n_scalar"]) + s["n_extra"]
        self.head = fc_layers(n_in, o["hidden"], o["dropout"])
        self.options = o

    def forward(self, hid=None, x=None, e=None):
        h, x, e = self.standardized(hid, x, e)
        return self.head(join(self.probes(h), x, e)).squeeze(-1)
