"""Shared data loading, 2D featurization, and evaluation utilities for SSE baselines."""

from __future__ import annotations

import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from scipy.stats import spearmanr
from sklearn.metrics import (
    average_precision_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

CORE_REG_ENDPOINTS: List[str] = ["bp", "mp", "fp", "logs", "logp", "logvp"]
EXT_REG_ENDPOINTS: List[str] = ["pka_acid", "pka_base", "loghl"]
ALL_REG_ENDPOINTS: List[str] = CORE_REG_ENDPOINTS + EXT_REG_ENDPOINTS
CLS_ENDPOINTS: List[str] = ["biodeg"]
ALL_ENDPOINTS: List[str] = ALL_REG_ENDPOINTS + CLS_ENDPOINTS


def load_dataset_with_split(
    data_dir: str, split_name: str = "scaffold_seed0"
) -> pd.DataFrame:
    """Load dataset_wide.csv merged with the specified frozen split."""
    wide_path = os.path.join(data_dir, "processed", "dataset_wide.csv")
    split_path = os.path.join(data_dir, "splits", f"{split_name}.csv")
    df_wide = pd.read_csv(wide_path, low_memory=False)
    df_split = pd.read_csv(split_path)
    df = df_wide.merge(df_split, on="inchi_key", how="inner")
    if len(df) != len(df_wide):
        raise ValueError(
            f"Row count mismatch after split merge: {len(df)} vs {len(df_wide)}"
        )
    return df


def filter_endpoint(df: pd.DataFrame, endpoint: str) -> pd.DataFrame:
    """Return rows with non-null, non-conflicting measurements for an endpoint."""
    conflict_col = f"{endpoint}_conflict"
    mask = df[endpoint].notna()
    if conflict_col in df.columns:
        mask = mask & (df[conflict_col].fillna(0.0) != 1.0)
    return df.loc[mask].copy()


def compute_2d_features(
    smiles_list: List[str], cache_path: str | None = None
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministically compute ECFP4 (2048-bit) and RDKit2D descriptors from SMILES."""
    if cache_path and os.path.exists(cache_path):
        npz = np.load(cache_path)
        if len(npz["ecfp"]) == len(smiles_list):
            return npz["ecfp"], npz["rdkit2d"]

    mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    desc_names_fns = Descriptors._descList

    n = len(smiles_list)
    ecfp = np.zeros((n, 2048), dtype=np.float32)
    rdkit2d = np.full((n, len(desc_names_fns)), np.nan, dtype=np.float32)

    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        ecfp[i] = mfpgen.GetCountFingerprintAsNumPy(mol).astype(np.float32)
        vals = []
        for _, fn in desc_names_fns:
            try:
                v = float(fn(mol))
            except Exception:
                v = np.nan
            vals.append(v)
        rdkit2d[i] = np.array(vals, dtype=np.float32)

    # Replace +/-inf with NaN so train-only median imputation handles them cleanly
    rdkit2d[~np.isfinite(rdkit2d)] = np.nan
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        np.savez_compressed(cache_path, ecfp=ecfp, rdkit2d=rdkit2d)
    return ecfp, rdkit2d


def fit_transform_tabular_features(
    ecfp_tr: np.ndarray,
    rdkit_tr: np.ndarray,
    ecfp_va: np.ndarray,
    rdkit_va: np.ndarray,
    ecfp_te: np.ndarray,
    rdkit_te: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Impute & standardize RDKit2D using train statistics only, then concat ECFP4."""
    medians = np.nanmedian(rdkit_tr, axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)

    def _impute(arr: np.ndarray) -> np.ndarray:
        out = arr.copy()
        nan_mask = ~np.isfinite(out)
        if nan_mask.any():
            out[nan_mask] = np.take(medians, np.where(nan_mask)[1])
        return out

    r_tr = _impute(rdkit_tr)
    r_va = _impute(rdkit_va)
    r_te = _impute(rdkit_te)

    # Drop zero-variance descriptors on train to avoid scaling noise
    std = np.std(r_tr, axis=0)
    keep = std > 1e-8
    scaler = StandardScaler()
    r_tr_s = scaler.fit_transform(r_tr[:, keep]).astype(np.float32)
    r_va_s = scaler.transform(r_va[:, keep]).astype(np.float32)
    r_te_s = scaler.transform(r_te[:, keep]).astype(np.float32)

    X_tr = np.hstack([ecfp_tr, r_tr_s])
    X_va = np.hstack([ecfp_va, r_va_s])
    X_te = np.hstack([ecfp_te, r_te_s])
    return X_tr, X_va, X_te


def eval_regression(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MAE, RMSE, R2, and Spearman rho on physical units."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    rho = float(spearmanr(y_true, y_pred).statistic)
    return {"mae": mae, "rmse": rmse, "r2": r2, "spearman": rho}


def eval_classification(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    """Compute AUROC and AUPRC for binary classification."""
    auroc = float(roc_auc_score(y_true, y_prob))
    auprc = float(average_precision_score(y_true, y_prob))
    return {"auroc": auroc, "auprc": auprc}


def get_preds_dir(out_dir: str, split_name: str) -> str:
    """Return split-scoped directory for per-molecule predictions without breaking scaffold_seed0."""
    if split_name == "scaffold_seed0":
        return os.path.join(out_dir, "preds")
    return os.path.join(out_dir, "preds", split_name)


def merge_raw_df(
    df_new: pd.DataFrame, merge_from_raw: str, new_seeds: List[int]
) -> pd.DataFrame:
    """Merge existing raw CSV rows (excluding overwritten new_seeds) with df_new."""
    if not merge_from_raw or not os.path.exists(merge_from_raw):
        return df_new
    df_old = pd.read_csv(merge_from_raw)
    df_old = df_old[~df_old["seed"].isin(new_seeds)]
    return pd.concat([df_old, df_new], ignore_index=True).sort_values(
        ["endpoint", "seed"]
    ).reset_index(drop=True)


def init_test_pred_store(
    df: pd.DataFrame, seeds: List[int], endpoints: List[str] = ALL_ENDPOINTS
) -> Tuple[Dict[int, Dict[str, np.ndarray]], Dict[int, int]]:
    """Initialize split-aligned test prediction arrays and row_idx->test_pos lookup."""
    te_all = df[df["split"] == "test"].reset_index(drop=True)
    te_row_to_pos = {int(idx): pos for pos, idx in enumerate(te_all["_row_idx"].to_numpy())}
    n_test_total = len(te_all)
    store: Dict[int, Dict[str, np.ndarray]] = {
        s: {"inchi_key": te_all["inchi_key"].to_numpy()} for s in seeds
    }
    for s in seeds:
        for ep in endpoints:
            store[s][f"pred_{ep}"] = np.full(n_test_total, np.nan, dtype=np.float32)
    return store, te_row_to_pos


def save_split_csvs(
    df_raw: pd.DataFrame,
    out_dir: str,
    prefix: str,
    split_name: str,
    summary_tag: str = "",
    metric_cols: List[str] | None = None,
    meta_cols: List[str] | None = None,
) -> Tuple[str, pd.DataFrame]:
    """Save raw + endpoint-summarized CSVs with optional summary_tag suffix."""
    tag = f"_{summary_tag}" if summary_tag else ""
    raw_path = os.path.join(out_dir, f"{prefix}_{split_name}{tag}_raw.csv")
    df_raw.to_csv(raw_path, index=False)

    if metric_cols is None:
        metric_cols = ["mae", "rmse", "r2", "spearman", "auroc", "auprc", "train_sec"]
    if meta_cols is None:
        meta_cols = ["n_train", "n_test"]

    sum_rows = []
    for ep in ALL_ENDPOINTS:
        sr = df_raw[df_raw["endpoint"] == ep]
        if sr.empty:
            continue
        entry: Dict[str, object] = {
            "endpoint": ep,
            "is_core": ep in CORE_REG_ENDPOINTS,
        }
        for mc in meta_cols:
            if mc in sr.columns and sr[mc].notna().any():
                val = sr[mc].iloc[0]
                entry[mc] = float(val) if mc == "params_m" else int(val)
        for col in metric_cols:
            if col in sr.columns and sr[col].notna().any():
                entry[f"{col}_mean"] = round(float(sr[col].mean()), 4)
                entry[f"{col}_std"] = round(float(sr[col].std(ddof=1)), 4) if len(sr) > 1 else 0.0
        sum_rows.append(entry)

    df_sum = pd.DataFrame(sum_rows)
    sum_path = os.path.join(out_dir, f"{prefix}_{split_name}{tag}_summary.csv")
    df_sum.to_csv(sum_path, index=False)
    return sum_path, df_sum
