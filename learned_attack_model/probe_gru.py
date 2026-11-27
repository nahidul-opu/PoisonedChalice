"""Model 2, ProbeGRU: per-block probes reduce the hidden vectors, a recurrent model over depth reads the result.

Each selected block has its own probe (linear, or an MLP with `probe_hidden`) that maps that block's hidden vectors to
a small latent vector. The block's scalar features are joined to its probe output, and the sequence of those step
inputs goes through the same GRU, pooling and head as DepthGRU. Probes and GRU are trained jointly, end to end.

    z_t = probe_t(hid_t) (latent_dim) ; u_t = [z_t ; x_t (F)] -> GRU over t = 1..N -> attention pooling
        -> [z ; e] -> head -> logit

Compared with DepthGRU the map into the GRU is block-specific and can be non-linear, and the GRU's input is small.
The GRU and head do not depend on H, so on another target model only the probes need new weights.
"""
from __future__ import annotations

import torch

from .layers import AttackModel, DepthEncoder, InputStats, ProbeBank, seq_head


class ProbeGRU(AttackModel):
    arch = "probe_gru"

    def __init__(self, stats: InputStats, probe_input="block", latent_dim=16, probe_hidden=None, share_probes=False,
                 probe_dropout=0.2, hidden=128, num_layers=5, cell="gru", bidirectional=False, pooling="attn",
                 dropout=0.1, in_dropout=0.2, standardize=True):
        o = dict(probe_input=probe_input, latent_dim=latent_dim, probe_hidden=probe_hidden,
                 share_probes=share_probes, probe_dropout=probe_dropout, hidden=hidden, num_layers=num_layers,
                 cell=cell, bidirectional=bidirectional, pooling=pooling, dropout=dropout,
                 in_dropout=in_dropout, standardize=standardize)
        super().__init__(stats, o["in_dropout"], o["standardize"])
        s = self.shapes
        self.probes = ProbeBank(s["n_steps"], s["n_pools"], s["hidden_size"], o["probe_input"], o["latent_dim"],
                                o["probe_hidden"], o["share_probes"], o["probe_dropout"])
        self.encoder = DepthEncoder(self.probes.out_dim + s["n_scalar"], o["hidden"], o["num_layers"], o["cell"],
                                    o["bidirectional"], o["pooling"], o["dropout"])
        self.head = seq_head(self.encoder.out_dim + s["n_extra"], self.encoder.out_dim, o["dropout"])
        self.options = o

    def forward(self, hid=None, x=None, e=None, return_attn=False):
        h, x, e = self.standardized(hid, x, e)
        z = self.probes(h)                                       # [B, N, out_dim]
        u = z if x is None else torch.cat([z, x], dim=-1)        # [B, N, out_dim + F]
        z, a = self.encoder(u)
        if e is not None:
            z = torch.cat([z, e], dim=1)
        logit = self.head(z).squeeze(-1)
        return (logit, a) if return_attn else logit
