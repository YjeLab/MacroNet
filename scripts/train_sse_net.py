"""Training and evaluation harness for SSE-Net (Base, RDKit2D-concat, Pilots H1-H4, Full/Ablations)."""

from __future__ import annotations

import argparse
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from chemprop import data as cp_data
from scipy.stats import norm
from sklearn.preprocessing import QuantileTransformer

from eval_utils import (
    ALL_ENDPOINTS,
    ALL_REG_ENDPOINTS,
    CORE_REG_ENDPOINTS,
    compute_2d_features,
    eval_classification,
    eval_regression,
    filter_endpoint,
    get_preds_dir,
    load_dataset_with_split,
    merge_raw_df,
    save_split_csvs,
)
from sse_net import SSEBiodegNet, SSENet, build_molgraphs_for_smiles
from sse_net_dendritic import DendriticSSENet, HybridScaleSSENet


def prepare_rdkit2d_quantile(
    rdkit_all: np.ndarray, is_train: np.ndarray
) -> np.ndarray:
    """Impute + QuantileTransform RDKit2D strictly using train-split statistics."""
    r = rdkit_all.copy()
    r[~np.isfinite(r)] = np.nan
    medians = np.nanmedian(r[is_train], axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    nan_mask = ~np.isfinite(r)
    if nan_mask.any():
        r[nan_mask] = np.take(medians, np.where(nan_mask)[1])
    std = np.std(r[is_train], axis=0)
    keep = std > 1e-8
    r = r[:, keep]
    qt = QuantileTransformer(
        n_quantiles=min(1000, int(is_train.sum())),
        output_distribution="normal",
        random_state=0,
    )
    qt.fit(r[is_train])
    r_norm = np.clip(qt.transform(r), -5.0, 5.0).astype(np.float32)
    return r_norm


def fit_h3_train_ols(tr_df: pd.DataFrame) -> Dict[str, float]:
    """Initialize H3 linear parameters by OLS on train-only co-occurring pairs."""
    init: Dict[str, float] = {}
    sub_vp = tr_df[tr_df["bp"].notna() & tr_df["logvp"].notna()]
    if len(sub_vp) >= 20:
        x = (sub_vp["bp"].to_numpy() / 298.15)
        y = sub_vp["logvp"].to_numpy()
        a1, a0 = np.polyfit(x, y, 1)
        init["a0_vp"] = float(a0)
        init["a1_vp"] = float(a1)
    sub_fp = tr_df[tr_df["bp"].notna() & tr_df["fp"].notna()]
    if len(sub_fp) >= 20:
        x = sub_fp["bp"].to_numpy()
        y = sub_fp["fp"].to_numpy()
        alpha, beta = np.polyfit(x, y, 1)
        init["alpha_fp"] = float(alpha)
        init["beta_fp"] = float(beta)
    return init


def make_loader(
    indices: np.ndarray,
    mgs: List[Optional[object]],
    y_mat: np.ndarray,
    rdkit_mat: Optional[np.ndarray],
    batch_size: int,
    shuffle: bool,
):
    """Lightweight PyTorch DataLoader over precomputed Chemprop MolGraphs."""

    class _IdxDataset(torch.utils.data.Dataset):
        def __init__(self, idx: np.ndarray) -> None:
            self.idx = idx

        def __len__(self) -> int:
            return len(self.idx)

        def __getitem__(self, i: int) -> int:
            return int(self.idx[i])

    def _collate(batch_indices: List[int]):
        bmg = cp_data.BatchMolGraph([mgs[i] for i in batch_indices])
        yb = torch.tensor(y_mat[batch_indices], dtype=torch.float32)
        rb = (
            torch.tensor(rdkit_mat[batch_indices], dtype=torch.float32)
            if rdkit_mat is not None
            else None
        )
        return bmg, yb, rb

    return torch.utils.data.DataLoader(
        _IdxDataset(indices),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        collate_fn=_collate,
    )


def eval_uq_metrics(
    y_true: np.ndarray,
    mu: np.ndarray,
    std: np.ndarray,
    ad_score: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute Gaussian NLL, quantile ECE, and 80%-coverage selective MAE."""
    std_safe = np.clip(std, 1e-5, 1e4)
    nll = float(np.mean(0.5 * ((y_true - mu) / std_safe) ** 2 + np.log(std_safe) + 0.5 * np.log(2 * np.pi)))
    # Quantile calibration error across p in [0.1..0.9]
    ps = np.linspace(0.1, 0.9, 9)
    z_vals = norm.ppf(ps)
    ece_errs = []
    for p, z in zip(ps, z_vals):
        emp = float(np.mean(y_true <= mu + z * std_safe))
        ece_errs.append(abs(emp - p))
    ece = float(np.mean(ece_errs))

    mae_all = float(np.mean(np.abs(y_true - mu)))
    n_keep = max(1, int(round(0.8 * len(y_true))))
    order_std = np.argsort(std_safe)[:n_keep]
    mae_80_std = float(np.mean(np.abs(y_true[order_std] - mu[order_std])))

    out = {
        "nll": round(nll, 4),
        "ece": round(ece, 4),
        "mae_all": round(mae_all, 4),
        "mae_cov80_std": round(mae_80_std, 4),
        "cov80_std_drop_pct": round((1.0 - mae_80_std / max(mae_all, 1e-8)) * 100.0, 2),
    }
    if ad_score is not None:
        order_ad = np.argsort(ad_score)[:n_keep]
        mae_80_ad = float(np.mean(np.abs(y_true[order_ad] - mu[order_ad])))
        out["mae_cov80_ad"] = round(mae_80_ad, 4)
        out["cov80_ad_drop_pct"] = round((1.0 - mae_80_ad / max(mae_all, 1e-8)) * 100.0, 2)
    return out


def predict_loader(
    model: SSENet,
    loader,
    device: torch.device,
    use_rdkit_in: bool,
    return_embed: bool = False,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    model.eval()
    mus, lvs, embs = [], [], []
    with torch.no_grad():
        for bmg, _, rb in loader:
            bmg.to(device)
            xin = rb.to(device) if (use_rdkit_in and rb is not None) else None
            out = model.forward_batch(bmg, x_rdkit_in=xin, return_embed=return_embed)
            mus.append(out["mu"].cpu().numpy())
            if out["log_var"] is not None:
                lvs.append(out["log_var"].cpu().numpy())
            if return_embed and out["embed"] is not None:
                embs.append(out["embed"].cpu().numpy())
    mu_arr = np.concatenate(mus, axis=0)
    lv_arr = np.concatenate(lvs, axis=0) if lvs else None
    emb_arr = np.concatenate(embs, axis=0) if embs else None
    return mu_arr, lv_arr, emb_arr


def train_biodeg_aux(
    df: pd.DataFrame,
    mgs: List[Optional[object]],
    seed: int,
    args: argparse.Namespace,
    te_all_valid_idx: np.ndarray,
    te_all_len: int,
) -> Tuple[Dict, np.ndarray]:
    """Train auxiliary biodeg classifier with identical D-MPNN spec and val-AUROC checkpointing."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda")

    sub = filter_endpoint(df, "biodeg")
    valid_mg = np.array([mgs[i] is not None for i in sub["_row_idx"].to_numpy()])
    sub = sub.loc[valid_mg].copy()
    y_bin = (sub["biodeg"].to_numpy(dtype=np.float32) > 0.5).astype(np.float32)
    y_mat_full = np.zeros((len(df), 1), dtype=np.float32)
    y_mat_full[sub["_row_idx"].to_numpy(), 0] = y_bin

    tr_idx = sub[sub["split"] == "train"]["_row_idx"].to_numpy()
    va_idx = sub[sub["split"] == "val"]["_row_idx"].to_numpy()
    te_idx = sub[sub["split"] == "test"]["_row_idx"].to_numpy()

    tr_loader = make_loader(tr_idx, mgs, y_mat_full, None, args.batch_size, True)
    va_loader = make_loader(va_idx, mgs, y_mat_full, None, args.batch_size * 2, False)
    te_all_loader = make_loader(te_all_valid_idx, mgs, y_mat_full, None, args.batch_size * 2, False)

    model = SSEBiodegNet(hidden_dim=args.hidden_dim, depth=args.depth, dropout=args.dropout).to(device)
    n_params_m = sum(p.numel() for p in model.parameters()) / 1e6
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    warmup_ep = max(1, int(round(0.05 * args.max_epochs)))
    sched = torch.optim.lr_scheduler.SequentialLR(
        opt,
        [
            torch.optim.lr_scheduler.LinearLR(opt, 0.1, 1.0, total_iters=warmup_ep),
            torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.max_epochs - warmup_ep), eta_min=1e-6),
        ],
        milestones=[warmup_ep],
    )
    bce = nn.BCEWithLogitsLoss()

    best_auc = -1.0
    best_ep = 0
    best_state = None
    pat = 0
    t0 = time.perf_counter()

    for epoch in range(args.max_epochs):
        model.train()
        for bmg, yb, _ in tr_loader:
            bmg.to(device)
            yb = yb[:, 0].to(device)
            opt.zero_grad(set_to_none=True)
            loss = bce(model(bmg), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        va_probs = []
        with torch.no_grad():
            for bmg, _, _ in va_loader:
                bmg.to(device)
                va_probs.append(torch.sigmoid(model(bmg)).cpu().numpy())
        va_p = np.concatenate(va_probs, axis=0)
        auc = eval_classification(y_mat_full[va_idx, 0], va_p)["auroc"]
        if auc > best_auc + 1e-4:
            best_auc = auc
            best_ep = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            pat = 0
        else:
            pat += 1
            if pat >= args.patience:
                break

    train_s = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    te_probs_valid = []
    with torch.no_grad():
        for bmg, _, _ in te_all_loader:
            bmg.to(device)
            te_probs_valid.append(torch.sigmoid(model(bmg)).cpu().numpy())
    te_probs_all = np.full(te_all_len, 0.5, dtype=np.float32)
    te_df_row_to_pos = {idx: pos for pos, idx in enumerate(df[df["split"] == "test"]["_row_idx"].to_numpy())}
    for pos_valid, orig_idx in enumerate(te_all_valid_idx):
        te_probs_all[te_df_row_to_pos[int(orig_idx)]] = float(np.concatenate(te_probs_valid)[pos_valid])

    te_positions = np.array([te_df_row_to_pos[int(i)] for i in te_idx], dtype=np.int64)
    metrics = eval_classification(y_mat_full[te_idx, 0], te_probs_all[te_positions])
    rec = {
        "model": args.out_prefix,
        "split": args.split,
        "endpoint": "biodeg",
        "is_core": False,
        "seed": seed,
        "params_m": round(n_params_m, 3),
        "best_epoch": best_ep,
        "stopped_epoch": epoch,
        "n_train": len(tr_idx),
        "n_test": len(te_idx),
        "train_sec": round(train_s, 2),
        **metrics,
    }
    print(f"  [biodeg   | s={seed}] ep={best_ep}/{epoch} | AUROC={metrics['auroc']:.4f} | {train_s:.1f}s")
    return rec, te_probs_all


def run_seed(
    seed: int,
    df_clean: pd.DataFrame,
    mgs: List[Optional[object]],
    rdkit_norm: Optional[np.ndarray],
    h3_init: Dict[str, float],
    args: argparse.Namespace,
) -> Tuple[List[Dict], Dict[str, np.ndarray], List[Dict]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda")

    valid_mg_mask = np.array([m is not None for m in mgs], dtype=bool)
    has_any_reg = df_clean[ALL_REG_ENDPOINTS].notna().any(axis=1).to_numpy()
    is_tr = (df_clean["split"] == "train").to_numpy() & valid_mg_mask & has_any_reg
    is_va = (df_clean["split"] == "val").to_numpy() & valid_mg_mask & has_any_reg
    is_te_all = (df_clean["split"] == "test").to_numpy()
    is_te_valid = is_te_all & valid_mg_mask

    tr_idx = np.where(is_tr)[0]
    va_idx = np.where(is_va)[0]
    te_all_idx = np.where(is_te_all)[0]
    te_valid_idx = np.where(is_te_valid)[0]

    if args.train_fraction < 1.0:
        rng = np.random.RandomState(seed + 12345)
        n_keep = max(100, int(round(len(tr_idx) * args.train_fraction)))
        tr_idx = np.sort(rng.choice(tr_idx, size=n_keep, replace=False))

    y_raw = df_clean[ALL_REG_ENDPOINTS].to_numpy(dtype=np.float32)
    if args.single_endpoint:
        target_k = ALL_REG_ENDPOINTS.index(args.single_endpoint)
        tr_idx = tr_idx[np.isfinite(y_raw[tr_idx, target_k])]
        if len(tr_idx) == 0:
            raise ValueError(f"no training rows with finite labels for {args.single_endpoint}")
    y_means = np.nanmean(y_raw[tr_idx], axis=0)
    y_stds = np.nanstd(y_raw[tr_idx], axis=0)
    y_stds = np.where(y_stds > 1e-8, y_stds, 1.0)
    y_z = (y_raw - y_means) / y_stds

    y_means_t = torch.tensor(y_means, dtype=torch.float32, device=device)
    y_stds_t = torch.tensor(y_stds, dtype=torch.float32, device=device)

    tr_loader = make_loader(tr_idx, mgs, y_z, rdkit_norm, args.batch_size, True)
    va_loader = make_loader(va_idx, mgs, y_z, rdkit_norm, args.batch_size * 2, False)
    te_loader = make_loader(te_valid_idx, mgs, y_z, rdkit_norm, args.batch_size * 2, False)

    n_rdkit_dims = rdkit_norm.shape[1] if rdkit_norm is not None else 0
    cfg = dict(
        n_reg_tasks=len(ALL_REG_ENDPOINTS),
        hidden_dim=args.hidden_dim,
        depth=args.depth,
        dropout=args.dropout,
        use_h1=args.use_h1,
        use_h2=args.use_h2,
        use_h3=args.use_h3,
        use_h4=args.use_h4,
        n_rdkit_targets=n_rdkit_dims if args.use_h2 else 0,
        rdkit_concat_dim=n_rdkit_dims if args.use_rdkit2d_concat else 0,
        h3_init=h3_init,
        h1_components=args.h1_components,
        h1_use_size=not args.h1_no_size,
        h1_gate_mode=args.h1_gate_mode,
    )
    if args.dendritic_readout:
        cfg["dendritic_pool"] = args.dendritic_pool
    model_cls = DendriticSSENet if args.dendritic_readout else SSENet
    if args.hybrid_scale_mode:
        cfg["hybrid_mode"] = args.hybrid_scale_mode
        model_cls = HybridScaleSSENet
    model = model_cls(**cfg).to(device)
    n_params_m = sum(p.numel() for p in model.parameters()) / 1e6

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    warmup_ep = max(1, int(round(0.05 * args.max_epochs)))
    sched = torch.optim.lr_scheduler.SequentialLR(
        opt,
        [
            torch.optim.lr_scheduler.LinearLR(opt, 0.1, 1.0, total_iters=warmup_ep),
            torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=max(1, args.max_epochs - warmup_ep), eta_min=1e-6
            ),
        ],
        milestones=[warmup_ep],
    )

    if args.single_endpoint:
        core_indices = [ALL_REG_ENDPOINTS.index(args.single_endpoint)]
    else:
        core_indices = [ALL_REG_ENDPOINTS.index(c) for c in CORE_REG_ENDPOINTS]
        if args.leaveout_endpoint in CORE_REG_ENDPOINTS:
            core_indices = [k for k in core_indices if ALL_REG_ENDPOINTS[k] != args.leaveout_endpoint]
    best_core_score = float("inf")
    core_patience = 0
    best_ep_per_task = [0] * len(ALL_REG_ENDPOINTS)
    best_val_mae_per_task = [float("inf")] * len(ALL_REG_ENDPOINTS)
    best_states_per_task: List[Optional[Dict]] = [None] * len(ALL_REG_ENDPOINTS)
    final_tr_loss = float("nan")
    t0 = time.perf_counter()

    for epoch in range(args.max_epochs):
        model.train()
        tr_sum, tr_cnt = 0.0, 0
        # Warmup schedules for H2 (epochs 5..20) and H3 (epochs 10..25)
        lam_d = 0.2 * min(1.0, max(0.0, (epoch - 4) / 16.0)) if args.use_h2 else 0.0
        lam_r = 0.1 * min(1.0, max(0.0, (epoch - 9) / 16.0)) if args.use_h3 else 0.0

        for bmg, yb, rb in tr_loader:
            bmg.to(device)
            yb = yb.to(device)
            xin = rb.to(device) if (args.use_rdkit2d_concat and rb is not None) else None
            opt.zero_grad(set_to_none=True)

            out = model.forward_batch(bmg, x_rdkit_in=xin, return_desc=args.use_h2)
            mu = out["mu"]
            mask = torch.isfinite(yb)
            if int(mask.sum().item()) == 0:
                continue

            if args.use_h4 and epoch >= args.h4_warmup_epoch:
                log_var = out["log_var"]
                var = torch.exp(log_var)
                nll = 0.5 * ((mu[mask] - yb[mask]) ** 2) / var[mask] + 0.5 * log_var[mask]
                loss_main = (nll * (var[mask].detach() ** args.h4_beta)).mean()
            else:
                loss_main = F.mse_loss(mu[mask], yb[mask])

            loss = loss_main
            if args.use_h2 and lam_d > 0.0 and out["desc"] is not None and rb is not None:
                loss = loss + lam_d * F.smooth_l1_loss(out["desc"], rb.to(device))
            if args.use_h3 and lam_r > 0.0 and model.rel_layer is not None:
                loss = loss + args.h3_weight * min(1.0, max(0.0, (epoch - 9) / 16.0)) * model.rel_layer(mu, y_means_t, y_stds_t)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            tr_sum += float(loss_main.item()) * yb.size(0)
            tr_cnt += yb.size(0)

        sched.step()
        final_tr_loss = tr_sum / max(tr_cnt, 1)

        # Validation: compute per-endpoint val MAE in Z-score units
        va_mu_z, _, _ = predict_loader(model, va_loader, device, args.use_rdkit2d_concat)
        va_y_z = y_z[va_idx]
        va_maes_z = []
        any_core_improved = False

        for k in range(len(ALL_REG_ENDPOINTS)):
            m_k = np.isfinite(va_y_z[:, k])
            if int(m_k.sum()) == 0:
                va_maes_z.append(float("nan"))
                continue
            mae_k = float(np.mean(np.abs(va_mu_z[m_k, k] - va_y_z[m_k, k])))
            va_maes_z.append(mae_k)
            if mae_k < best_val_mae_per_task[k] - 1e-4:
                best_val_mae_per_task[k] = mae_k
                best_ep_per_task[k] = epoch
                best_states_per_task[k] = {
                    name: p.detach().cpu().clone() for name, p in model.state_dict().items()
                }
                if k in core_indices:
                    any_core_improved = True

        core_mean_mae = float(np.mean([va_maes_z[k] for k in core_indices]))
        print(
            f"  [{args.out_prefix} | s={seed}] epoch={epoch} trL={final_tr_loss:.4f} vaCoreMAE_z={core_mean_mae:.4f}",
            flush=True,
        )
        if core_mean_mae < best_core_score - 1e-4 or any_core_improved:
            if core_mean_mae < best_core_score - 1e-4:
                best_core_score = core_mean_mae
            core_patience = 0
        else:
            core_patience += 1
            if core_patience >= args.patience:
                break

    train_s = time.perf_counter() - t0
    stopped_epoch = epoch

    if args.use_h3 and model.rel_layer is not None:
        print(f"  [H3 learned params | s={seed}] {model.rel_layer.summary_dict()}")

    # Save seed-0 checkpoint if requested (for throughput benchmark)
    if args.save_ckpt and seed == 0:
        ckpt_path = os.path.join(args.ckpt_dir, f"{args.out_prefix}_seed0.pt")
        os.makedirs(args.ckpt_dir, exist_ok=True)
        # Load bp-best or final state for throughput test
        if best_states_per_task[0] is not None:
            model.load_state_dict(best_states_per_task[0])
        torch.save({"name": args.out_prefix, "cfg": cfg, "state_dict": model.state_dict()}, ckpt_path)
        endpoint_states = {
            ep: best_states_per_task[k]
            for k, ep in enumerate(ALL_REG_ENDPOINTS)
            if best_states_per_task[k] is not None
        }
        torch.save(
            {"name": args.out_prefix, "cfg": cfg, "endpoint_states": endpoint_states},
            os.path.join(args.ckpt_dir, f"{args.out_prefix}_seed0_endpoints.pt"),
        )

    # Map valid test indices to canonical 5875 test array positions
    te_all_pos_map = {int(orig_idx): pos for pos, orig_idx in enumerate(te_all_idx)}
    te_valid_positions = np.array([te_all_pos_map[int(i)] for i in te_valid_idx], dtype=np.int64)

    pred_store: Dict[str, np.ndarray] = {
        "inchi_key": df_clean.loc[te_all_idx, "inchi_key"].to_numpy()
    }
    rows: List[Dict] = []
    uq_rows: List[Dict] = []

    # Optional H4 kNN applicability domain on train embeddings (GPU chunked cdist, avoids OpenBLAS >128 thread crash)
    ad_te_all = None
    if args.use_h4:
        if best_states_per_task[0] is not None:
            model.load_state_dict(best_states_per_task[0])
        _, _, tr_emb = predict_loader(model, make_loader(tr_idx, mgs, y_z, rdkit_norm, args.batch_size * 2, False), device, args.use_rdkit2d_concat, return_embed=True)
        _, _, va_emb = predict_loader(model, va_loader, device, args.use_rdkit2d_concat, return_embed=True)
        _, _, te_emb = predict_loader(model, te_loader, device, args.use_rdkit2d_concat, return_embed=True)

        def _knn_mean_dist(query_np: np.ndarray, ref_np: np.ndarray, k: int = 10) -> np.ndarray:
            ref_t = torch.tensor(ref_np, device=device, dtype=torch.float32)
            out_dists = []
            for start in range(0, len(query_np), 512):
                q_t = torch.tensor(query_np[start:start + 512], device=device, dtype=torch.float32)
                dmat = torch.cdist(q_t, ref_t, p=2.0)
                topk_d, _ = torch.topk(dmat, k=k, dim=1, largest=False)
                out_dists.append(topk_d.mean(dim=1).cpu().numpy())
            return np.concatenate(out_dists, axis=0)

        va_ad = _knn_mean_dist(va_emb, tr_emb, k=10)
        scale = float(np.percentile(va_ad, 95)) or 1.0
        ad_valid = (_knn_mean_dist(te_emb, tr_emb, k=10) / scale).astype(np.float32)
        ad_te_all = np.full(len(te_all_idx), np.nan, dtype=np.float32)
        ad_te_all[te_valid_positions] = ad_valid
        pred_store["ad_score"] = ad_te_all

    # Evaluate each endpoint using its own val-best checkpoint!
    t_inf_start = time.perf_counter()
    for k, ep in enumerate(ALL_REG_ENDPOINTS):
        if int(np.isfinite(y_raw[tr_idx, k]).sum()) < 10:
            continue
        if best_states_per_task[k] is not None:
            model.load_state_dict(best_states_per_task[k])
        te_mu_z_valid, te_lv_valid, _ = predict_loader(model, te_loader, device, args.use_rdkit2d_concat)
        pred_phys_all = np.full(len(te_all_idx), y_means[k], dtype=np.float32)
        pred_phys_all[te_valid_positions] = te_mu_z_valid[:, k] * y_stds[k] + y_means[k]
        pred_store[f"pred_{ep}"] = pred_phys_all

        if te_lv_valid is not None:
            std_phys_all = np.full(len(te_all_idx), y_stds[k], dtype=np.float32)
            std_phys_all[te_valid_positions] = np.exp(0.5 * te_lv_valid[:, k]) * y_stds[k]
            pred_store[f"std_{ep}"] = std_phys_all

        y_te_ep = y_raw[te_all_idx, k]
        mask_ep = np.isfinite(y_te_ep)
        metrics = eval_regression(y_te_ep[mask_ep], pred_phys_all[mask_ep])

        rows.append(
            {
                "model": args.out_prefix,
                "split": args.split,
                "endpoint": ep,
                "is_core": ep in CORE_REG_ENDPOINTS,
                "seed": seed,
                "params_m": round(n_params_m, 3),
                "best_epoch": best_ep_per_task[k],
                "stopped_epoch": stopped_epoch,
                "best_val_mae_z": round(best_val_mae_per_task[k], 4),
                "final_tr_loss": round(final_tr_loss, 4),
                "n_train": int(np.isfinite(y_raw[tr_idx, k]).sum()),
                "n_test": int(mask_ep.sum()),
                "train_sec": round(train_s, 2),
                **metrics,
            }
        )
        print(
            f"  [{ep:8s} | s={seed}] ep={best_ep_per_task[k]:2d}/{stopped_epoch:2d} "
            f"trL={final_tr_loss:.4f} vaMAE_z={best_val_mae_per_task[k]:.4f} | "
            f"MAE={metrics['mae']:.4f}, R2={metrics['r2']:.4f}"
        )

        if te_lv_valid is not None:
            ad_sub = ad_te_all[mask_ep] if ad_te_all is not None else None
            uq_m = eval_uq_metrics(y_te_ep[mask_ep], pred_phys_all[mask_ep], std_phys_all[mask_ep], ad_sub)
            uq_rows.append({"model": args.out_prefix, "endpoint": ep, "seed": seed, **uq_m})

    inf_s = max(time.perf_counter() - t_inf_start, 1e-6)
    for r in rows:
        r["test_mol_per_sec"] = round(len(te_all_idx) / inf_s, 1)

    if not args.skip_biodeg:
        bio_rec, bio_probs = train_biodeg_aux(df_clean, mgs, seed, args, te_valid_idx, len(te_all_idx))
        pred_store["pred_biodeg"] = bio_probs
        rows.append(bio_rec)

    return rows, pred_store, uq_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--out_dir", type=str, default="./results")
    parser.add_argument("--ckpt_dir", type=str, default="./ckpts/sse")
    parser.add_argument("--split", type=str, default="scaffold_seed0")
    parser.add_argument("--out_prefix", type=str, required=True)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--max_epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--use_h1", action="store_true")
    parser.add_argument("--use_h2", action="store_true")
    parser.add_argument("--use_h3", action="store_true")
    parser.add_argument("--use_h4", action="store_true")
    parser.add_argument("--h3_weight", type=float, default=0.1)
    parser.add_argument("--h1_components", type=str, default="sum,mean,attn")
    parser.add_argument("--h1_no_size", action="store_true")
    parser.add_argument("--h1_gate_mode", type=str, default="endpoint", choices=["endpoint", "shared", "fixed", "inputless"])
    parser.add_argument("--dendritic_readout", action="store_true")
    parser.add_argument("--hybrid_scale_mode", type=str, default="", choices=["", "residual", "gate5", "resctrl"])
    parser.add_argument("--dendritic_pool", type=str, default="sum", choices=["sum", "mean", "attn"])
    parser.add_argument("--h4_beta", type=float, default=0.5)
    parser.add_argument("--h4_warmup_epoch", type=int, default=10)
    parser.add_argument("--use_rdkit2d_concat", action="store_true")
    parser.add_argument("--train_fraction", type=float, default=1.0)
    parser.add_argument("--mask_fp_source", type=str, default="")
    parser.add_argument("--single_endpoint", type=str, default="", choices=[""] + ALL_REG_ENDPOINTS)
    parser.add_argument("--leaveout_endpoint", type=str, default="", choices=[""] + ALL_REG_ENDPOINTS)
    parser.add_argument("--skip_biodeg", action="store_true")
    parser.add_argument("--save_ckpt", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--summary_tag", type=str, default="")
    parser.add_argument("--merge_from_raw", type=str, default="")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    preds_dir = get_preds_dir(args.out_dir, args.split)
    os.makedirs(preds_dir, exist_ok=True)

    df = load_dataset_with_split(args.data_dir, args.split).reset_index(drop=True)
    df["_row_idx"] = np.arange(len(df))
    df_clean = df.copy()
    for ep in ALL_ENDPOINTS:
        ccol = f"{ep}_conflict"
        if ccol in df_clean.columns:
            df_clean.loc[df_clean[ccol].fillna(0.0) == 1.0, ep] = np.nan

    if args.mask_fp_source:
        meas_path = os.path.join(args.data_dir, "processed", "measurements_long.csv")
        meas = pd.read_csv(meas_path, low_memory=False)
        fp_meas = meas[meas["endpoint"] == "fp"].copy()
        src = fp_meas["note"].astype(str).str.extract(r"source=([^;]+)", expand=False).fillna("unknown")
        holdout_keys = set(fp_meas.loc[src == args.mask_fp_source, "inchi_key"].astype(str))
        mask_rows = df_clean["split"].isin(["train", "val"]) & df_clean["inchi_key"].astype(str).isin(holdout_keys)
        n_masked = int((mask_rows & df_clean["fp"].notna()).sum())
        df_clean.loc[mask_rows, "fp"] = np.nan
        print(f"[{args.out_prefix}] leave-one-fp-source-out: source={args.mask_fp_source}, masked train/val fp labels={n_masked}")

    if args.single_endpoint and args.leaveout_endpoint:
        raise ValueError("--single_endpoint and --leaveout_endpoint are mutually exclusive")
    trainval_rows = df_clean["split"].isin(["train", "val"])
    if args.single_endpoint:
        n_masked = 0
        for ep in ALL_REG_ENDPOINTS:
            if ep == args.single_endpoint:
                continue
            mask_rows = trainval_rows & df_clean[ep].notna()
            n_masked += int(mask_rows.sum())
            df_clean.loc[mask_rows, ep] = np.nan
        print(f"[{args.out_prefix}] single-endpoint training: target={args.single_endpoint}, masked train/val labels={n_masked}")
    if args.leaveout_endpoint:
        ep = args.leaveout_endpoint
        mask_rows = trainval_rows & df_clean[ep].notna()
        n_masked = int(mask_rows.sum())
        df_clean.loc[mask_rows, ep] = np.nan
        print(f"[{args.out_prefix}] leave-one-endpoint-out: target={ep}, masked train/val labels={n_masked}")

    print(f"[{args.out_prefix}] Building MolGraphs for {len(df_clean)} molecules...")
    mgs, _ = build_molgraphs_for_smiles(df_clean["smiles"].tolist())

    rdkit_norm = None
    if args.use_h2 or args.use_rdkit2d_concat:
        cache_path = os.path.join(args.data_dir, "cache_2d_features.npz")
        _, rdkit_all = compute_2d_features(df_clean["smiles"].tolist(), cache_path=cache_path)
        is_tr = (df_clean["split"] == "train").to_numpy()
        rdkit_norm = prepare_rdkit2d_quantile(rdkit_all, is_tr)
        print(f"[{args.out_prefix}] Quantile-normalized RDKit2D shape={rdkit_norm.shape} (fit on train only)")

    h3_init = fit_h3_train_ols(df_clean[df_clean["split"] == "train"]) if args.use_h3 else {}
    if h3_init:
        print(f"[{args.out_prefix}] H3 train-OLS init: {h3_init}")

    all_rows, all_uq = [], []
    for seed in args.seeds:
        print(f"\n=== [{args.out_prefix} | seed={seed}] h1={args.use_h1} h2={args.use_h2} h3={args.use_h3} h4={args.use_h4} rdkit_in={args.use_rdkit2d_concat} ===")
        rows, pred_store, uq_rows = run_seed(seed, df_clean, mgs, rdkit_norm, h3_init, args)
        all_rows.extend(rows)
        all_uq.extend(uq_rows)
        np.savez_compressed(os.path.join(preds_dir, f"{args.out_prefix}_seed{seed}.npz"), **pred_store)

    df_raw = merge_raw_df(pd.DataFrame(all_rows), args.merge_from_raw, args.seeds)
    metric_cols = ["mae", "rmse", "r2", "spearman", "auroc", "auprc", "best_epoch", "train_sec"]
    sum_path, df_sum = save_split_csvs(
        df_raw,
        args.out_dir,
        args.out_prefix,
        args.split,
        summary_tag=args.summary_tag,
        metric_cols=metric_cols,
        meta_cols=["params_m", "n_train", "n_test"],
    )
    print(f"\n[{args.out_prefix}] Saved summary -> {sum_path}")
    print(df_sum.to_string(index=False))

    tag = f"_{args.summary_tag}" if args.summary_tag else ""
    if all_uq or (args.merge_from_raw and os.path.exists(args.merge_from_raw.replace("_raw.csv", "_uq_raw.csv"))):
        df_uq_new = pd.DataFrame(all_uq)
        merge_uq_path = args.merge_from_raw.replace("_raw.csv", "_uq_raw.csv") if args.merge_from_raw else ""
        df_uq = merge_raw_df(df_uq_new, merge_uq_path, args.seeds)
        df_uq.to_csv(os.path.join(args.out_dir, f"{args.out_prefix}_{args.split}{tag}_uq_raw.csv"), index=False)
        uq_sum = df_uq.groupby("endpoint")[["nll", "ece", "mae_all", "mae_cov80_std", "cov80_std_drop_pct", "mae_cov80_ad", "cov80_ad_drop_pct"]].mean().round(4)
        uq_sum.to_csv(os.path.join(args.out_dir, f"{args.out_prefix}_{args.split}{tag}_uq_summary.csv"))
        print(f"\n[{args.out_prefix}] UQ Summary:\n{uq_sum.to_string()}")


if __name__ == "__main__":
    main()
