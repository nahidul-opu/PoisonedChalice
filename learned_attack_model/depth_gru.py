"""Model 1, DepthGRU: a recurrent model over depth that reads each block's features as they are.

Step t = selected block t. Its input is [Dropout(standardised hid_t) ; standardised x_t] (P * H + F values): no learned layer sits
between the features and the GRU; only the fixed standardisation with training statistics and dropout come first. The GRU's
input weights are therefore one linear map shared by every block. Then attention (or last-state) pooling over the
steps, the extra file features e, and the head.

    u_t = [hid_t (P*H) ; x_t (F)]  -> GRU over t = 1..N -> attention pooling -> [z ; e] -> head -> logit
"""
from __future__ import annotations

import torch

from .layers import AttackModel, DepthEncoder, InputStats, seq_head


class DepthGRU(AttackModel):
    arch = "depth_gru"

    def __init__(self, stats: InputStats, hidden=128, num_layers=5, cell="gru", bidirectional=False, pooling="attn",
                 dropout=0.1, in_dropout=0.2, standardize=True):
        o = dict(hidden=hidden, num_layers=num_layers, cell=cell, bidirectional=bidirectional,
                 pooling=pooling, dropout=dropout, in_dropout=in_dropout, standardize=standardize)
        super().__init__(stats, o["in_dropout"], o["standardize"])
        s = self.shapes
        n_in = s["n_pools"] * s["hidden_size"] + s["n_scalar"]
        self.encoder = DepthEncoder(n_in, o["hidden"], o["num_layers"], o["cell"], o["bidirectional"], o["pooling"],
                                    o["dropout"])
        self.head = seq_head(self.encoder.out_dim + s["n_extra"], self.encoder.out_dim, o["dropout"])
        self.options = o

    def forward(self, hid=None, x=None, e=None, return_attn=False):
        h, x, e = self.standardized(hid, x, e)
        u = torch.cat([t for t in (h, x) if t is not None], dim=-1)  # [B, N, P*H + F]
        z, a = self.encoder(u)
        if e is not None:
            z = torch.cat([z, e], dim=1)
        logit = self.head(z).squeeze(-1)
        return (logit, a) if return_attn else logit
