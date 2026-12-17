import os

import numpy as np
import torch

from torch.nn import Module, Parameter, Embedding, Linear, Dropout
from torch.nn.init import kaiming_normal_

class DKVMN(Module):
    def __init__(self, num_c, dim_s, size_m, dropout=0.2, emb_type='qid', emb_path="", pretrain_dim=768,
                 lam_rr=0.0, lam_sign=0.0, lam_faith=0.0, aux_every=1):
        super().__init__()
        # he so loss XAI (tat ca = 0 -> huan luyen DKVMN goc, khong doi gi)
        self.lam_rr, self.lam_sign, self.lam_faith = float(lam_rr), float(lam_sign), float(lam_faith)
        self.aux_every, self._xstep = max(int(aux_every), 1), 0
        self.use_xai = (self.lam_rr + self.lam_sign + self.lam_faith) > 0
        self.model_name = "dkvmn"
        self.num_c = num_c
        self.dim_s = dim_s
        self.size_m = size_m
        self.emb_type = emb_type

        if emb_type.startswith("qid"):
            self.k_emb_layer = Embedding(self.num_c, self.dim_s)
            self.Mk = Parameter(torch.Tensor(self.size_m, self.dim_s))
            self.Mv0 = Parameter(torch.Tensor(self.size_m, self.dim_s))

        kaiming_normal_(self.Mk)
        kaiming_normal_(self.Mv0)

        self.v_emb_layer = Embedding(self.num_c * 2, self.dim_s)

        self.f_layer = Linear(self.dim_s * 2, self.dim_s)
        self.dropout_layer = Dropout(dropout)
        self.p_layer = Linear(self.dim_s, 1)

        self.e_layer = Linear(self.dim_s, self.dim_s)
        self.a_layer = Linear(self.dim_s, self.dim_s)

    def make_drop_mask(self, shape):
        """Mask dropout dung chung giua cac forward trong 1 buoc (None neu khong can)."""
        pdrop = self.dropout_layer.p
        if (not self.training) or pdrop <= 0:
            return None
        return (torch.rand(*shape, self.dim_s, device=self.Mk.device) > pdrop).float() / (1 - pdrop)

    def forward(self, q, r, qtest=False, write_mask=None, drop_mask=None):
        emb_type = self.emb_type
        batch_size = q.shape[0]
        if emb_type == "qid":
            x = q + self.num_c * r
            k = self.k_emb_layer(q)
            v = self.v_emb_layer(x)
        
        # write_mask (B,L): cong ghi cua tung tuong tac (1 = ghi, 0 = bo qua); co the la tensor
        # requires_grad de lay attribution dp/dm (loss XAI)
        if write_mask is None:
            write_mask = torch.ones(q.shape, device=q.device)

        Mvt = self.Mv0.unsqueeze(0).repeat(batch_size, 1, 1)

        Mv = [Mvt]

        w = torch.softmax(torch.matmul(k, self.Mk.T), dim=-1)

        # Write Process
        e = torch.sigmoid(self.e_layer(v))
        a = torch.tanh(self.a_layer(v))

        for et, at, wt, mt in zip(
            e.permute(1, 0, 2), a.permute(1, 0, 2), w.permute(1, 0, 2),
            write_mask.permute(1, 0)
        ):
            wt = wt.unsqueeze(-1) * mt.view(-1, 1, 1)
            Mvt = Mvt * (1 - (wt * et.unsqueeze(1))) + (wt * at.unsqueeze(1))
            Mv.append(Mvt)

        Mv = torch.stack(Mv, dim=1)

        # Read Process
        f = torch.tanh(
            self.f_layer(
                torch.cat(
                    [
                        (w.unsqueeze(-1) * Mv[:, :-1]).sum(-2),
                        k
                    ],
                    dim=-1
                )
            )
        )
        fd = f * drop_mask if drop_mask is not None else self.dropout_layer(f)
        p = self.p_layer(fd)

        p = torch.sigmoid(p)
        # print(f"p: {p.shape}")
        p = p.squeeze(-1)
        if not qtest:
            return p
        else:
            return p, f