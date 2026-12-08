"""SSE-Net modular 2D-only multi-task architecture (H1-H4) aligned with Protocol v1.1."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from chemprop import data as cp_data, featurizers as cp_featurizers, nn as cp_nn
from rdkit import Chem

from eval_utils import ALL_REG_ENDPOINTS


def scatter_sum_mean(
    h_v: torch.Tensor, batch: torch.Tensor, num_graphs: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-graph sum, mean, and atom counts from node embeddings."""
    dim = h_v.size(-1)
    h_sum = torch.zeros(num_graphs, dim, device=h_v.device, dtype=h_v.dtype)
    h_sum.index_add_(0, batch, h_v)
    counts = torch.zeros(num_graphs, device=h_v.device, dtype=h_v.dtype)
    counts.index_add_(0, batch, torch.ones(h_v.size(0), device=h_v.device, dtype=h_v.dtype))
    counts_safe = counts.clamp(min=1.0).unsqueeze(-1)
    h_mean = h_sum / counts_safe
    return h_sum, h_mean, counts


def scatter_softmax_pool(
    h_v: torch.Tensor, scores: torch.Tensor, batch: torch.Tensor, num_graphs: int
) -> torch.Tensor:
    """Compute per-graph attention-weighted sum using numerically stable grouped softmax."""
    max_s = torch.full((num_graphs, 1), -1e9, device=h_v.device, dtype=h_v.dtype)
    # scatter_reduce amax
    max_s.scatter_reduce_(0, batch.unsqueeze(-1), scores, reduce="amax", include_self=True)
    exp_s = torch.exp((scores - max_s[batch]).clamp(max=20.0))
    denom = torch.zeros(num_graphs, 1, device=h_v.device, dtype=h_v.dtype)
    denom.index_add_(0, batch, exp_s)
    weights = exp_s / denom[batch].clamp(min=1e-9)
    out = torch.zeros(num_graphs, h_v.size(-1), device=h_v.device, dtype=h_v.dtype)
    out.index_add_(0, batch, h_v * weights)
    return out


class ThermodynamicRelationLayer(nn.Module):
    """H3: Learnable cross-endpoint thermodynamic consistency with learnable relation variances."""

    def __init__(
        self,
        a0_vp: float = 12.0,
        a1_vp: float = -8.0,
        alpha_fp: float = 0.72,
        beta_fp: float = 25.0,
    ) -> None:
        super().__init__()
        # R1: GSE: logS = c0 - softplus(c1_raw) * softplus(mp - 298.15) - c2 * logP
        self.c0 = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        self.c1_raw = nn.Parameter(torch.tensor(-4.6, dtype=torch.float32))  # softplus ~ 0.01
        self.c2 = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        # R3: Trouton-like: logVP = a0 + a1 * (bp / 298.15)
        self.a0 = nn.Parameter(torch.tensor(float(a0_vp), dtype=torch.float32))
        self.a1 = nn.Parameter(torch.tensor(float(a1_vp), dtype=torch.float32))
        # R4: Flash-BP: fp = alpha * bp + beta
        self.alpha = nn.Parameter(torch.tensor(float(alpha_fp), dtype=torch.float32))
        self.beta = nn.Parameter(torch.tensor(float(beta_fp), dtype=torch.float32))
        # Learnable log-variances for equality relations R1, R3, R4 (clamped to [-4, 4])
        self.log_var_r = nn.Parameter(torch.zeros(3, dtype=torch.float32))

        self.idx_bp = ALL_REG_ENDPOINTS.index("bp")
        self.idx_mp = ALL_REG_ENDPOINTS.index("mp")
        self.idx_fp = ALL_REG_ENDPOINTS.index("fp")
        self.idx_logs = ALL_REG_ENDPOINTS.index("logs")
        self.idx_logp = ALL_REG_ENDPOINTS.index("logp")
        self.idx_logvp = ALL_REG_ENDPOINTS.index("logvp")

    def forward(
        self, mu_z: torch.Tensor, y_means: torch.Tensor, y_stds: torch.Tensor
    ) -> torch.Tensor:
        mu = mu_z * y_stds.unsqueeze(0) + y_means.unsqueeze(0)
        bp = mu[:, self.idx_bp]
        mp = mu[:, self.idx_mp]
        fp = mu[:, self.idx_fp]
        logs = mu[:, self.idx_logs]
        logp = mu[:, self.idx_logp]
        logvp = mu[:, self.idx_logvp]

        c1 = F.softplus(self.c1_raw)
        r1 = (logs - (self.c0 - c1 * F.softplus(mp - 298.15) - self.c2 * logp)) / 1.5
        r2 = F.relu(mp - bp + 5.0) / 100.0
        r3 = (logvp - (self.a0 + self.a1 * (bp / 298.15))) / 2.0
        r4 = (fp - (self.alpha * bp + self.beta)) / 100.0

        res_eq = torch.stack([r1, r3, r4], dim=-1)  # (B, 3)
        lv = self.log_var_r.clamp(-4.0, 4.0).unsqueeze(0)
        nll = (0.5 * (res_eq ** 2) * torch.exp(-lv) + 0.5 * lv).mean()
        hinge = 0.5 * (r2 ** 2).mean()
        return nll + hinge

    def summary_dict(self) -> Dict[str, float]:
        sigmas = torch.exp(0.5 * self.log_var_r.clamp(-4.0, 4.0)).detach().cpu().tolist()
        return {
            "gse_c0": round(float(self.c0.item()), 4),
            "gse_c1": round(float(F.softplus(self.c1_raw).item()), 5),
            "gse_c2": round(float(self.c2.item()), 4),
            "vp_a0": round(float(self.a0.item()), 4),
            "vp_a1": round(float(self.a1.item()), 4),
            "fp_alpha": round(float(self.alpha.item()), 4),
            "fp_beta": round(float(self.beta.item()), 4),
            "sigma_r": [round(s, 4) for s in sigmas],
        }


class SSENet(nn.Module):
    """Unified 2D-only multi-task D-MPNN (hidden_dim=128) with modular H1-H4 toggles."""

    def __init__(
        self,
        n_reg_tasks: int = 9,
        hidden_dim: int = 128,
        depth: int = 4,
        dropout: float = 0.1,
        use_h1: bool = False,
        use_h2: bool = False,
        use_h3: bool = False,
        use_h4: bool = False,
        n_rdkit_targets: int = 0,
        rdkit_concat_dim: int = 0,
        h3_init: Optional[Dict[str, float]] = None,
        h1_components: str = "sum,mean,attn",
        h1_use_size: bool = True,
        h1_gate_mode: str = "endpoint",
    ) -> None:
        super().__init__()
        self.n_reg_tasks = n_reg_tasks
        self.hidden_dim = hidden_dim
        self.use_h1 = use_h1
        self.use_h2 = use_h2
        self.use_h3 = use_h3
        self.use_h4 = use_h4
        self.rdkit_concat_dim = rdkit_concat_dim
        self.h1_components = tuple(x.strip() for x in h1_components.split(",") if x.strip())
        self.h1_use_size = bool(h1_use_size)
        self.h1_gate_mode = h1_gate_mode
        valid_components = {"sum", "mean", "attn"}
        if not self.h1_components or any(x not in valid_components for x in self.h1_components):
            raise ValueError(f"Invalid h1_components: {h1_components}")
        if self.h1_gate_mode not in {"endpoint", "shared", "fixed", "inputless"}:
            raise ValueError(f"Invalid h1_gate_mode: {h1_gate_mode}")

        self.mp = cp_nn.BondMessagePassing(d_h=hidden_dim, depth=depth, dropout=dropout)

        if not use_h1:
            self.agg = cp_nn.NormAggregation()
            self.bn = nn.BatchNorm1d(hidden_dim)
            in_dim = hidden_dim + rdkit_concat_dim
            out_per_task = 2 if use_h4 else 1
            self.reg_head = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, n_reg_tasks * out_per_task),
            )
        else:
            n_branches = len(self.h1_components)
            if "attn" in self.h1_components:
                self.attn_score = nn.Linear(hidden_dim, 1)
            if "sum" in self.h1_components:
                self.proj_sum = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
            if "mean" in self.h1_components:
                self.proj_mean = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
            if "attn" in self.h1_components:
                self.proj_attn = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
            if self.h1_use_size:
                self.proj_size = nn.Sequential(nn.Linear(1, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
            raw_dim = hidden_dim * n_branches + (1 if self.h1_use_size else 0)
            if self.h1_gate_mode == "endpoint":
                self.task_gates = nn.ModuleList(
                    [nn.Linear(raw_dim, n_branches) for _ in range(n_reg_tasks)]
                )
            elif self.h1_gate_mode == "shared":
                self.shared_gate = nn.Linear(raw_dim, n_branches)
            elif self.h1_gate_mode == "inputless":
                self.inputless_logits = nn.Parameter(torch.zeros(n_reg_tasks, n_branches))
            out_per_task = 2 if use_h4 else 1
            head_in = hidden_dim + rdkit_concat_dim
            self.task_heads = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(head_in, hidden_dim),
                        nn.GELU(),
                        nn.Dropout(dropout),
                        nn.Linear(hidden_dim, out_per_task),
                    )
                    for _ in range(n_reg_tasks)
                ]
            )

        if use_h2 and n_rdkit_targets > 0:
            self.desc_head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, n_rdkit_targets),
            )
        else:
            self.desc_head = None

        if use_h3:
            init = h3_init or {}
            self.rel_layer = ThermodynamicRelationLayer(
                a0_vp=init.get("a0_vp", 12.0),
                a1_vp=init.get("a1_vp", -8.0),
                alpha_fp=init.get("alpha_fp", 0.72),
                beta_fp=init.get("beta_fp", 25.0),
            )
        else:
            self.rel_layer = None

    def encode_graph(self, bmg: cp_data.BatchMolGraph) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (node_embeddings, num_graphs)."""
        h_v = self.mp(bmg)
        num_graphs = int(bmg.batch.max().item()) + 1 if bmg.batch.numel() > 0 else 0
        return h_v, num_graphs

    def forward_batch(
        self,
        bmg: cp_data.BatchMolGraph,
        x_rdkit_in: Optional[torch.Tensor] = None,
        return_desc: bool = False,
        return_embed: bool = False,
        return_gate: bool = False,
    ) -> Dict[str, Optional[torch.Tensor]]:
        h_v, num_graphs = self.encode_graph(bmg)

        if not self.use_h1:
            h_g = self.bn(self.agg(h_v, bmg.batch))
            h_embed = h_g
            feat = torch.cat([h_g, x_rdkit_in], dim=-1) if x_rdkit_in is not None else h_g
            raw_out = self.reg_head(feat)
            if self.use_h4:
                raw_out = raw_out.view(-1, self.n_reg_tasks, 2)
                mu = raw_out[:, :, 0]
                log_var = raw_out[:, :, 1].clamp(-6.0, 4.0)
            else:
                mu = raw_out
                log_var = None
        else:
            h_sum_raw, h_mean, counts = scatter_sum_mean(h_v, bmg.batch, num_graphs)
            log_n = torch.log1p(counts).unsqueeze(-1)
            raw_parts, proj_parts = [], {}
            if "sum" in self.h1_components:
                h_sum = h_sum_raw / 20.0
                raw_parts.append(h_sum)
                proj_parts["sum"] = self.proj_sum(h_sum)
            if "mean" in self.h1_components:
                raw_parts.append(h_mean)
                proj_parts["mean"] = self.proj_mean(h_mean)
            if "attn" in self.h1_components:
                scores = self.attn_score(h_v)
                h_attn = scatter_softmax_pool(h_v, scores, bmg.batch, num_graphs)
                raw_parts.append(h_attn)
                proj_parts["attn"] = self.proj_attn(h_attn)
            if self.h1_use_size:
                raw_parts.append(log_n)
                p_size = self.proj_size(log_n)
            else:
                p_size = 0.0
            raw = torch.cat(raw_parts, dim=-1)
            if "mean" in proj_parts:
                h_embed = proj_parts["mean"]
            elif "sum" in proj_parts:
                h_embed = proj_parts["sum"]
            else:
                h_embed = proj_parts["attn"]

            mus, lvs, gates = [], [], []
            for k in range(self.n_reg_tasks):
                if self.h1_gate_mode == "endpoint":
                    g = torch.softmax(self.task_gates[k](raw), dim=-1)
                elif self.h1_gate_mode == "shared":
                    g = torch.softmax(self.shared_gate(raw), dim=-1)
                elif self.h1_gate_mode == "inputless":
                    g = torch.softmax(self.inputless_logits[k], dim=-1).unsqueeze(0).expand(raw.size(0), -1)
                else:
                    g = torch.full(
                        (raw.size(0), len(self.h1_components)),
                        1.0 / len(self.h1_components),
                        device=raw.device,
                        dtype=raw.dtype,
                    )
                gates.append(g)
                z_k = torch.zeros_like(next(iter(proj_parts.values())))
                for j, comp in enumerate(self.h1_components):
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
            "gate": torch.stack(gates, dim=1) if (return_gate and self.use_h1) else None,
        }


class SSEBiodegNet(nn.Module):
    """Auxiliary binary classifier head for biodeg sharing identical D-MPNN backbone spec."""

    def __init__(self, hidden_dim: int = 128, depth: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.mp = cp_nn.BondMessagePassing(d_h=hidden_dim, depth=depth, dropout=dropout)
        self.agg = cp_nn.NormAggregation()
        self.bn = nn.BatchNorm1d(hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, bmg: cp_data.BatchMolGraph) -> torch.Tensor:
        h_v = self.mp(bmg)
        h_g = self.bn(self.agg(h_v, bmg.batch))
        return self.head(h_g).squeeze(-1)


def build_molgraphs_for_smiles(
    smiles_list: List[str],
) -> Tuple[List[Optional[object]], np.ndarray]:
    """Precompute Chemprop MolGraphs once; invalid SMILES yield None."""
    featurizer = cp_featurizers.SimpleMoleculeMolGraphFeaturizer()
    mgs: List[Optional[object]] = []
    valid_idx: List[int] = []
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            mgs.append(None)
            continue
        mgs.append(featurizer(mol))
        valid_idx.append(i)
    return mgs, np.array(valid_idx, dtype=np.int64)
