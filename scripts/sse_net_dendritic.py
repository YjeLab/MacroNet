"""Exploratory dendrite-inspired scale-segregated readout for SSE/MacroNet."""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
from chemprop import data as cp_data, nn as cp_nn

from sse_net import SSENet, scatter_softmax_pool, scatter_sum_mean


class ScaleBondMessagePassing(cp_nn.BondMessagePassing):
    """Bond message passing that exposes scale-specific node embeddings after each iteration."""

    def forward_scales(self, bmg: cp_data.BatchMolGraph):
        bmg = self.graph_transform(bmg)
        H_0 = self.initialize(bmg)
        H = self.tau(H_0)
        scale_embeddings = []
        for _ in range(1, self.depth):
            if self.undirected:
                H = (H + H[bmg.rev_edge_index]) / 2
            M = self.message(H, bmg)
            H = self.update(M, H_0)
            index_torch = bmg.edge_index[1].unsqueeze(1).repeat(1, H.shape[1])
            M_node = torch.zeros(len(bmg.V), H.shape[1], dtype=H.dtype, device=H.device).scatter_reduce(
                0, index_torch, H, reduce="sum", include_self=False
            )
            scale_embeddings.append(self.finalize(M_node, bmg.V, None))
        return scale_embeddings


class DendriticSSENet(SSENet):
    """H1-compatible probe replacing pooling-type branches by topology-scale branches.

    The three inherited projection modules are reused as proximal/intermediate/distal
    dendritic compartments. Endpoint-wise gating is unchanged, allowing a controlled
    comparison against the standard sum/mean/attention H1 readout.
    """

    def __init__(self, *args, **kwargs) -> None:
        self.dendritic_pool = kwargs.pop("dendritic_pool", "sum")
        if self.dendritic_pool not in {"sum", "mean", "attn"}:
            raise ValueError(f"Invalid dendritic_pool: {self.dendritic_pool}")
        kwargs["use_h1"] = True
        kwargs["h1_components"] = "sum,mean,attn"
        super().__init__(*args, **kwargs)
        self.mp = ScaleBondMessagePassing(
            d_h=self.hidden_dim,
            depth=kwargs.get("depth", 4),
            dropout=kwargs.get("dropout", 0.1),
        )

    def forward_batch(
        self,
        bmg: cp_data.BatchMolGraph,
        x_rdkit_in: Optional[torch.Tensor] = None,
        return_desc: bool = False,
        return_embed: bool = False,
        return_gate: bool = False,
    ) -> Dict[str, Optional[torch.Tensor]]:
        scale_h = self.mp.forward_scales(bmg)
        num_graphs = int(bmg.batch.max().item()) + 1 if bmg.batch.numel() > 0 else 0
        pooled = []
        counts = None
        for h_v in scale_h:
            h_sum_raw, h_mean, counts = scatter_sum_mean(h_v, bmg.batch, num_graphs)
            if self.dendritic_pool == "sum":
                pooled.append(h_sum_raw / 20.0)
            elif self.dendritic_pool == "mean":
                pooled.append(h_mean)
            else:
                pooled.append(scatter_softmax_pool(h_v, self.attn_score(h_v), bmg.batch, num_graphs))
        while len(pooled) < 3:
            pooled.append(pooled[-1])
        pooled = pooled[:3]
        log_n = torch.log1p(counts).unsqueeze(-1)
        raw = torch.cat([pooled[0], pooled[1], pooled[2], log_n], dim=-1)

        proj_parts = {
            "sum": self.proj_sum(pooled[0]),
            "mean": self.proj_mean(pooled[1]),
            "attn": self.proj_attn(pooled[2]),
        }
        p_size = self.proj_size(log_n) if self.h1_use_size else 0.0
        h_embed = proj_parts["mean"]

        mus, lvs, gates = [], [], []
        for k in range(self.n_reg_tasks):
            if self.h1_gate_mode == "endpoint":
                g = torch.softmax(self.task_gates[k](raw), dim=-1)
            elif self.h1_gate_mode == "shared":
                g = torch.softmax(self.shared_gate(raw), dim=-1)
            elif self.h1_gate_mode == "inputless":
                g = torch.softmax(self.inputless_logits[k], dim=-1).unsqueeze(0).expand(raw.size(0), -1)
            else:
                g = torch.full((raw.size(0), 3), 1.0 / 3.0, device=raw.device, dtype=raw.dtype)
            gates.append(g)
            z_k = torch.zeros_like(proj_parts["mean"])
            for j, comp in enumerate(["sum", "mean", "attn"]):
                z_k = z_k + g[:, j:j + 1] * proj_parts[comp]
            z_k = z_k + p_size
            if x_rdkit_in is not None:
                z_k = torch.cat([z_k, x_rdkit_in], dim=-1)
            out_k = self.task_heads[k](z_k)
            if self.use_h4:
                mus.append(out_k[:, 0])
                lvs.append(out_k[:, 1].clamp(-6.0, 4.0))
            else:
                mus.append(out_k[:, 0])
        mu = torch.stack(mus, dim=-1)
        log_var = torch.stack(lvs, dim=-1) if self.use_h4 else None

        desc_pred = self.desc_head(h_embed) if (return_desc and self.desc_head is not None) else None
        return {
            "mu": mu,
            "log_var": log_var,
            "desc": desc_pred,
            "embed": h_embed if return_embed else None,
            "gate": torch.stack(gates, dim=1) if return_gate else None,
        }


class HybridScaleSSENet(SSENet):
    """H1 readout augmented with proximal/intermediate topology-scale compartments.

    The distal scale returned by ScaleBondMessagePassing is the standard final atom
    embedding, so the inherited H1 sum/mean/attention branches are kept unchanged.
    Two extra compartments (proximal, intermediate; sum/20 pooled) are added:
      residual: z_k = z_H1,k + beta_k * sum_m softmax(gs_k)_m * proj_m (beta_k zero-init,
                so the model starts exactly at H1);
      gate5:    one endpoint-wise softmax over [sum, mean, attn, proximal, intermediate];
      resctrl:  residual structure/parameters, but both extra compartments pool the final
                layer (capacity-matched control without multi-scale information).
    """

    def __init__(self, *args, **kwargs) -> None:
        self.hybrid_mode = kwargs.pop("hybrid_mode", "residual")
        if self.hybrid_mode not in {"residual", "gate5", "resctrl"}:
            raise ValueError(f"Invalid hybrid_mode: {self.hybrid_mode}")
        kwargs["use_h1"] = True
        kwargs["h1_components"] = "sum,mean,attn"
        if kwargs.get("h1_gate_mode", "endpoint") != "endpoint":
            raise ValueError("HybridScaleSSENet supports endpoint gates only")
        super().__init__(*args, **kwargs)
        h = self.hidden_dim
        self.mp = ScaleBondMessagePassing(d_h=h, depth=kwargs.get("depth", 4), dropout=kwargs.get("dropout", 0.1))
        self.proj_s1 = nn.Sequential(nn.Linear(h, h), nn.LayerNorm(h), nn.GELU())
        self.proj_s2 = nn.Sequential(nn.Linear(h, h), nn.LayerNorm(h), nn.GELU())
        raw_dim = 3 * h + 1
        ext_dim = raw_dim + 2 * h
        if self.hybrid_mode == "gate5":
            self.task_gates = nn.ModuleList([nn.Linear(ext_dim, 5) for _ in range(self.n_reg_tasks)])
        else:
            self.scale_gates = nn.ModuleList([nn.Linear(ext_dim, 2) for _ in range(self.n_reg_tasks)])
            self.scale_beta = nn.Parameter(torch.zeros(self.n_reg_tasks))

    def forward_batch(
        self,
        bmg: cp_data.BatchMolGraph,
        x_rdkit_in: Optional[torch.Tensor] = None,
        return_desc: bool = False,
        return_embed: bool = False,
        return_gate: bool = False,
    ) -> Dict[str, Optional[torch.Tensor]]:
        scales = self.mp.forward_scales(bmg)
        h_v = scales[-1]
        num_graphs = int(bmg.batch.max().item()) + 1 if bmg.batch.numel() > 0 else 0
        h_sum_raw, h_mean, counts = scatter_sum_mean(h_v, bmg.batch, num_graphs)
        h_sum = h_sum_raw / 20.0
        h_attn = scatter_softmax_pool(h_v, self.attn_score(h_v), bmg.batch, num_graphs)
        log_n = torch.log1p(counts).unsqueeze(-1)
        raw = torch.cat([h_sum, h_mean, h_attn, log_n], dim=-1)
        p_size = self.proj_size(log_n) if self.h1_use_size else 0.0
        base = [self.proj_sum(h_sum), self.proj_mean(h_mean), self.proj_attn(h_attn)]
        if self.hybrid_mode == "resctrl":
            e1 = e2 = h_sum
        else:
            e1 = scatter_sum_mean(scales[0], bmg.batch, num_graphs)[0] / 20.0
            e2 = scatter_sum_mean(scales[1], bmg.batch, num_graphs)[0] / 20.0
        ext = [self.proj_s1(e1), self.proj_s2(e2)]
        raw_ext = torch.cat([raw, e1, e2], dim=-1)
        h_embed = base[1]

        mus, lvs, gates = [], [], []
        for k in range(self.n_reg_tasks):
            if self.hybrid_mode == "gate5":
                g = torch.softmax(self.task_gates[k](raw_ext), dim=-1)
                z_k = sum(g[:, j:j + 1] * p for j, p in enumerate(base + ext))
            else:
                g = torch.softmax(self.task_gates[k](raw), dim=-1)
                z_k = sum(g[:, j:j + 1] * p for j, p in enumerate(base))
                sg = torch.softmax(self.scale_gates[k](raw_ext), dim=-1)
                z_k = z_k + self.scale_beta[k] * (sg[:, 0:1] * ext[0] + sg[:, 1:2] * ext[1])
            gates.append(g)
            z_k = z_k + p_size
            if x_rdkit_in is not None:
                z_k = torch.cat([z_k, x_rdkit_in], dim=-1)
            out_k = self.task_heads[k](z_k)
            mus.append(out_k[:, 0])
            if self.use_h4:
                lvs.append(out_k[:, 1].clamp(-6.0, 4.0))
        mu = torch.stack(mus, dim=-1)
        log_var = torch.stack(lvs, dim=-1) if self.use_h4 else None
        desc_pred = self.desc_head(h_embed) if (return_desc and self.desc_head is not None) else None
        return {
            "mu": mu,
            "log_var": log_var,
            "desc": desc_pred,
            "embed": h_embed if return_embed else None,
            "gate": torch.stack(gates, dim=1) if return_gate else None,
        }
