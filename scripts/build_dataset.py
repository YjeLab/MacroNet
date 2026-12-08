#!/usr/bin/env python3
"""Build the SSE multi-task property dataset from OPERA + supplements.

Outputs (under data/processed/):
  molecules.csv            one row per standardized structure
  measurements_long.csv    one row per raw measurement, provenance-preserving
  dataset_wide.csv         one row per molecule, endpoint values + audit columns
  endpoint_audit.csv       per-endpoint counts/sources/conflicts
  endpoint_overlap.csv     pairwise co-availability of endpoints
  build_log.txt

Splits are written under data/splits/:
  scaffold_seed0.csv, random_seed0.csv, butina.csv
"""

from __future__ import annotations

import math
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, DataStructs, Descriptors, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.ML.Cluster import Butina

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
SPLITS = ROOT / "data" / "splits"
PROC.mkdir(parents=True, exist_ok=True)
SPLITS.mkdir(parents=True, exist_ok=True)

LOG10_MMHG_TO_PA = math.log10(133.322387415)

ALLOWED_ELEMENTS = {"H", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Br", "I"}

ENDPOINTS = [
    "bp", "mp", "fp", "logs", "logp", "logvp",
    "pka_acid", "pka_base", "loghl", "biodeg",
]

# Acceptable physical ranges in canonical units (K, log10 mol/L, log10, ...)
RANGES = {
    "bp": (100.0, 900.0),
    "mp": (50.0, 900.0),
    "fp": (150.0, 700.0),
    "logs": (-12.0, 2.0),
    "logp": (-6.0, 12.0),
    "logvp": (-14.0, 7.0),
    "pka_acid": (-5.0, 25.0),
    "pka_base": (-5.0, 25.0),
    "loghl": (-16.0, 3.0),
    "biodeg": (0.0, 1.0),
}

CONFLICT_THRESHOLDS = {
    "bp": 30.0, "mp": 30.0, "fp": 20.0,
    "logs": 1.5, "logp": 1.0, "logvp": 1.0,
    "pka_acid": 1.0, "pka_base": 1.0, "loghl": 1.0,
    "biodeg": 0.5,
}

log_lines: list[str] = []


def log(msg: str) -> None:
    print(msg, flush=True)
    log_lines.append(msg)


def standardize(smiles: str):
    """Return (canonical_smiles, inchi_key, mol, error)."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None, None, None, "empty"
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return None, None, None, "parse_fail"
    try:
        mol = rdMolStandardize.Cleanup(mol)
        chooser = rdMolStandardize.LargestFragmentChooser()
        mol = chooser.choose(mol)
        mol = rdMolStandardize.Uncharger().uncharge(mol)
    except Exception as exc:  # pragma: no cover - defensive
        return None, None, None, f"standardize_fail:{type(exc).__name__}"
    if mol is None or mol.GetNumAtoms() == 0:
        return None, None, None, "empty_after_standardize"

    elements = {atom.GetSymbol() for atom in mol.GetAtoms()}
    if "C" not in elements:
        return None, None, None, "no_carbon"
    if not elements.issubset(ALLOWED_ELEMENTS):
        return None, None, None, "disallowed_element:" + ",".join(sorted(elements - ALLOWED_ELEMENTS))

    try:
        smi = Chem.MolToSmiles(mol, canonical=True)
        key = Chem.MolToInchiKey(mol)
    except Exception as exc:  # pragma: no cover
        return None, None, None, f"inchi_fail:{type(exc).__name__}"
    if not key:
        return None, None, None, "empty_inchikey"
    return smi, key, mol, None


def parse_sdf(path: Path) -> pd.DataFrame:
    text = path.read_text(encoding="utf-8", errors="ignore")
    rows = []
    for rec in text.split("$$$$"):
        if "> <" not in rec:
            continue
        rows.append(dict(re.findall(r"> <([^>]+)>\n([^\n]*)", rec)))
    return pd.DataFrame(rows)


def num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


measurements: list[dict] = []


def add_measurement(inchi_key, endpoint, value, source, raw_value, raw_unit,
                    temp_c=np.nan, qc=None, original_smiles=None, note=""):
    if not inchi_key or value is None or (isinstance(value, float) and math.isnan(value)):
        return
    lo, hi = RANGES[endpoint]
    if not (lo <= float(value) <= hi):
        return
    measurements.append({
        "inchi_key": inchi_key,
        "endpoint": endpoint,
        "value": float(value),
        "source": source,
        "raw_value": raw_value,
        "raw_unit": raw_unit,
        "temp_c": temp_c,
        "qc": qc,
        "original_smiles": original_smiles,
        "note": note,
    })


# ---------------------------------------------------------------- OPERA QR SDF
OPERA_QR = {
    # endpoint: (file, value_column, scale, offset, raw_unit, temp_column)
    "bp": ("BP_QR.sdf", "BP", 1.0, 273.15, "degC", None),
    "mp": ("MP_QR.sdf", "MP", 1.0, 273.15, "degC", None),
    "logs": ("WS_QR.sdf", "LogMolar", 1.0, 0.0, "log10 mol/L", "WS Temperature"),
    "logp": ("LogP_QR.sdf", "LogP", 1.0, 0.0, "log10", None),
    "logvp": ("VP_QR.sdf", "LogVP", 1.0, LOG10_MMHG_TO_PA, "log10 mmHg", "VP Temperature"),
    "loghl": ("HL_QR.sdf", "LogHL", 1.0, 0.0, "log10 atm m3/mol", "HL Temperature"),
}

opera_dir = RAW / "opera" / "extracted"
for endpoint, (fname, col, scale, offset, raw_unit, temp_col) in OPERA_QR.items():
    df = parse_sdf(opera_dir / fname)
    n_raw = len(df)
    kept = 0
    for _, row in df.iterrows():
        smi = row.get("Canonical_QSARr") or row.get("Original_SMILES")
        smi2, key, _, err = standardize(smi)
        if err:
            continue
        val = pd.to_numeric(row.get(col), errors="coerce")
        if pd.isna(val):
            continue
        temp = pd.to_numeric(row.get(temp_col), errors="coerce") if temp_col else np.nan
        if temp_col and not pd.isna(temp) and not (15 <= temp <= 35):
            continue
        add_measurement(key, endpoint, float(val) * scale + offset, "OPERA_QR",
                        row.get(col), raw_unit, temp, row.get("qc_level") or row.get("dsstox_qc_level"),
                        smi, f"file={fname}")
        kept += 1
    log(f"OPERA QR {endpoint}: raw={n_raw} kept={kept}")

# ------------------------------------------------------------ OPERA 2.9 updates
OPERA_UPDATE = {
    "bp": ("BP_2.9_update.csv", "value_point_estimate", 1.0, 273.15, "degC"),
    "mp": ("MP_2.9_update.csv", "value_point_estimate", 1.0, 273.15, "degC"),
    "logs": ("WS_2.9_update.csv", "value_point_estimate", 1.0, 0.0, "log10 mol/L"),
    "logp": ("LogP_2.9_update.csv", "value_point_estimate", 1.0, 0.0, "log10"),
    "logvp": ("VP_2.9_update.csv", "value_point_estimate", 1.0, LOG10_MMHG_TO_PA, "log10 mmHg"),
    "loghl": ("HL_2.9_update.csv", "value_point_estimate", 1.0, 0.0, "log10 atm m3/mol"),
}

for endpoint, (fname, col, scale, offset, raw_unit) in OPERA_UPDATE.items():
    df = pd.read_csv(opera_dir / fname, low_memory=False)
    n_raw = len(df)
    kept = 0
    for _, row in df.iterrows():
        smi = row.get("Canonical_QSARr") or row.get("Original_SMILES")
        smi2, key, _, err = standardize(smi)
        if err:
            continue
        val = pd.to_numeric(row.get(col), errors="coerce")
        if pd.isna(val):
            continue
        add_measurement(key, endpoint, float(val) * scale + offset, "OPERA_2.9_update",
                        row.get(col), raw_unit, np.nan, row.get("QC_LEVEL"), smi,
                        f"file={fname};temp_assumed_25C")
        kept += 1
    log(f"OPERA update {endpoint}: raw={n_raw} kept={kept}")

# ------------------------------------------------------------------ OPERA pKa
df = parse_sdf(opera_dir / "pKa_QR.sdf")
n_raw = len(df)
kept = 0
for _, row in df.iterrows():
    smi = row.get("Canonical_QSARr") or row.get("Original_SMILES")
    smi2, key, _, err = standardize(smi)
    if err:
        continue
    a = pd.to_numeric(row.get("pKa_a"), errors="coerce")
    b = pd.to_numeric(row.get("pKa_b"), errors="coerce")
    # OPERA stores the lowest/highest pKa in pKa_a/pKa_b; for ampholytes the
    # column name does not identify the site type, so only unambiguous
    # single-site records are assigned to the acid/base heads.
    if not pd.isna(a) and not pd.isna(b):
        continue
    if not pd.isna(a):
        add_measurement(key, "pka_acid", float(a), "OPERA_pKa_QR", row.get("pKa_a"), "pKa",
                        np.nan, row.get("DSSTox_QC-Level"), smi, "file=pKa_QR.sdf;single_site")
        kept += 1
    elif not pd.isna(b):
        add_measurement(key, "pka_base", float(b), "OPERA_pKa_QR", row.get("pKa_b"), "pKa",
                        np.nan, row.get("DSSTox_QC-Level"), smi, "file=pKa_QR.sdf;single_site")
        kept += 1
log(f"OPERA pKa: raw={n_raw} kept_measurements={kept}")

# ------------------------------------------------------------------ OPERA biodeg
df = parse_sdf(opera_dir / "RBiodeg_QR.sdf")
n_raw = len(df)
kept = 0
for _, row in df.iterrows():
    smi = row.get("Canonical_QSARr") or row.get("Original_SMILES")
    smi2, key, _, err = standardize(smi)
    if err:
        continue
    val = pd.to_numeric(row.get("Ready_Biodeg"), errors="coerce")
    if pd.isna(val) or float(val) not in (0.0, 1.0):
        continue
    add_measurement(key, "biodeg", float(val), "OPERA_RBiodeg", row.get("Ready_Biodeg"),
                    "binary", np.nan, row.get("qc_level"), smi, "file=RBiodeg_QR.sdf")
    kept += 1
log(f"OPERA biodeg: raw={n_raw} kept={kept}")

# ------------------------------------------------------------------- AqSolDB
aq = pd.read_csv(RAW / "aqsoldb" / "data_curated.csv")
n_raw = len(aq)
kept = 0
for _, row in aq.iterrows():
    smi2, key, _, err = standardize(row.get("SMILES"))
    if err:
        continue
    val = pd.to_numeric(row.get("Solubility"), errors="coerce")
    if pd.isna(val):
        continue
    add_measurement(key, "logs", float(val), "AqSolDB", row.get("Solubility"),
                    "log10 mol/L", 25.0, None, row.get("SMILES"), "dataset-A")
    kept += 1
log(f"AqSolDB logs: raw={n_raw} kept={kept}")

# -------------------------------------------------------------------- Bradley
br = pd.read_excel(RAW / "bradley" / "BradleyMeltingPointDataset.xlsx", sheet_name="Sheet1")
br = br[br["donotuse"].isna()]
n_raw = len(br)
kept = 0
for _, row in br.iterrows():
    smi2, key, _, err = standardize(row.get("smiles"))
    if err:
        continue
    val = pd.to_numeric(row.get("mpC"), errors="coerce")
    if pd.isna(val):
        continue
    add_measurement(key, "mp", float(val) + 273.15, "Bradley", row.get("mpC"),
                    "degC", np.nan, None, row.get("smiles"), f"source={row.get('source')}")
    kept += 1
log(f"Bradley mp: raw={n_raw} kept={kept}")

# --------------------------------------------------------------- Flash point
fl = pd.read_csv(RAW / "flashpoint" / "integrated_dataset_public.csv")
fl = fl[(fl["pure substance"] == 1) & (fl["is_silicon"] == 0) & (fl["is_metallic"] == 0) & (fl["is_tin"] == 0)]
n_raw = len(fl)
kept = 0
for _, row in fl.iterrows():
    smi2, key, _, err = standardize(row.get("smiles"))
    if err:
        continue
    val = pd.to_numeric(row.get("flashpoint"), errors="coerce")
    if pd.isna(val):
        continue
    add_measurement(key, "fp", float(val), "FlashPoint_Sun2020", row.get("flashpoint"),
                    "K", 25.0, None, row.get("smiles"), f"source={row.get('source')}")
    kept += 1
log(f"Flash point: raw={n_raw} kept={kept}")

# ---------------------------------------------------------------- IUPAC pKa
iu = pd.read_csv(RAW / "iupac_pka" / "iupac_high-confidence_v2_4.csv", low_memory=False)
iu["pka_value_num"] = pd.to_numeric(iu["pka_value"], errors="coerce")
iu["T_num"] = pd.to_numeric(iu["T"], errors="coerce")
iu = iu[iu["assessment"].isin(["Reliable", "Approximate", "Probably approximate"])]
iu = iu[~iu["pka_value_num"].isna()]
iu = iu[(iu["T_num"].isna()) | ((iu["T_num"] >= 15) & (iu["T_num"] <= 35))]
n_raw = len(iu)
kept = 0


def map_iupac(row):
    t = str(row["pka_type"])
    if t.startswith("pKaH"):
        return "pka_base", float(row["pka_value_num"])
    if re.fullmatch(r"pKa[1-6]", t):
        return "pka_acid", float(row["pka_value_num"])
    if t.startswith("pKb"):
        return "pka_base", 14.0 - float(row["pka_value_num"])
    return None, None


for _, row in iu.iterrows():
    smi2, key, _, err = standardize(row.get("SMILES"))
    if err:
        continue
    endpoint, val = map_iupac(row)
    if endpoint is None:
        continue
    add_measurement(key, endpoint, val, "IUPAC_pKa", row.get("pka_value"), "pKa",
                    row.get("T_num") if not pd.isna(row.get("T_num")) else np.nan,
                    row.get("assessment"), row.get("SMILES"), f"type={row.get('pka_type')}")
    kept += 1
log(f"IUPAC pKa: raw={n_raw} kept={kept}")

# --------------------------------------------------------------- long table
long = pd.DataFrame(measurements)
long.to_csv(PROC / "measurements_long.csv", index=False)
log(f"measurements_long: {long.shape}, endpoints={long['endpoint'].value_counts().to_dict()}")

# ------------------------------------------------------------ molecule table
molecules = (
    long.groupby("inchi_key", as_index=False)
    .agg(smiles=("inchi_key", "size"))
)
# Recompute structure descriptors once per InChIKey from the first standardized SMILES.
first_smiles = long.groupby("inchi_key")["original_smiles"].first()
mol_rows = []
for key, smi_raw in first_smiles.items():
    smi2, key2, mol, err = standardize(smi_raw)
    if err or key2 != key:
        continue
    mol_rows.append({
        "inchi_key": key,
        "smiles": smi2,
        "formula": rdMolDescriptors.CalcMolFormula(mol),
        "mw": Descriptors.MolWt(mol),
        "heavy_atoms": mol.GetNumHeavyAtoms(),
        "rings": rdMolDescriptors.CalcNumRings(mol),
        "has_si": int(any(a.GetSymbol() == "Si" for a in mol.GetAtoms())),
    })
molecules = pd.DataFrame(mol_rows)
molecules.insert(0, "mol_id", [f"M{i:06d}" for i in range(1, len(molecules) + 1)])
long = long.merge(molecules[["inchi_key", "mol_id"]], on="inchi_key", how="inner")
log(f"molecules: {molecules.shape}")

# ------------------------------------------------------------ wide aggregation
thresholds = CONFLICT_THRESHOLDS
wide_rows = []
for key, g in long.groupby("inchi_key"):
    row = {"inchi_key": key}
    for endpoint, sub in g.groupby("endpoint"):
        vals = sub["value"].to_numpy()
        n = len(vals)
        row[f"n_{endpoint}"] = n
        if endpoint == "biodeg":
            mean = float(np.mean(vals))
            row[endpoint] = mean
            row[f"{endpoint}_spread"] = float(np.max(vals) - np.min(vals))
            row[f"{endpoint}_conflict"] = int(0.0 < mean < 1.0)
        else:
            if endpoint == "pka_acid":
                value = float(np.min(vals))
            elif endpoint == "pka_base":
                value = float(np.max(vals))
            else:
                value = float(np.median(vals))
            spread = float(np.max(vals) - np.min(vals))
            row[endpoint] = value
            row[f"{endpoint}_spread"] = spread
            if endpoint.startswith("pka"):
                # Multi-site spread is expected for polyprotic molecules. Only
                # flag a conflict when two sources disagree on the median.
                src_med = sub.groupby("source")["value"].median()
                conflict = int(len(src_med) > 1 and
                               (float(src_med.max()) - float(src_med.min())) > thresholds[endpoint])
            else:
                conflict = int(spread > thresholds[endpoint])
            row[f"{endpoint}_conflict"] = conflict
        row[f"{endpoint}_sources"] = "|".join(sorted(sub["source"].unique()))
    wide_rows.append(row)
wide = pd.DataFrame(wide_rows).merge(molecules, on="inchi_key", how="left")
for endpoint in ENDPOINTS:
    if endpoint not in wide.columns:
        wide[endpoint] = np.nan
    if f"n_{endpoint}" not in wide.columns:
        wide[f"n_{endpoint}"] = 0
    if f"{endpoint}_conflict" not in wide.columns:
        wide[f"{endpoint}_conflict"] = 0
    if f"{endpoint}_spread" not in wide.columns:
        wide[f"{endpoint}_spread"] = np.nan
    if f"{endpoint}_sources" not in wide.columns:
        wide[f"{endpoint}_sources"] = ""

wide.to_csv(PROC / "dataset_wide.csv", index=False)
molecules.to_csv(PROC / "molecules.csv", index=False)
log(f"dataset_wide: {wide.shape}")

# ------------------------------------------------------------------- audits
audit_rows = []
for endpoint in ENDPOINTS:
    sub = long[long["endpoint"] == endpoint]
    w = wide[wide[f"n_{endpoint}"] > 0]
    audit_rows.append({
        "endpoint": endpoint,
        "n_measurements": len(sub),
        "n_molecules": w.shape[0],
        "n_conflict_molecules": int(w[f"{endpoint}_conflict"].sum()),
        "conflict_threshold": thresholds[endpoint],
        "median": float(w[endpoint].median()) if len(w) else np.nan,
        "p01": float(w[endpoint].quantile(0.01)) if len(w) else np.nan,
        "p99": float(w[endpoint].quantile(0.99)) if len(w) else np.nan,
        "sources": "|".join(f"{k}:{v}" for k, v in sub["source"].value_counts().items()),
    })
audit = pd.DataFrame(audit_rows)
audit.to_csv(PROC / "endpoint_audit.csv", index=False)
log("\nendpoint audit:\n" + audit.to_string(index=False))

# overlap matrix
present = (wide[[f"n_{e}" for e in ENDPOINTS]] > 0)
overlap = pd.DataFrame(index=ENDPOINTS, columns=ENDPOINTS, dtype=int)
for a in ENDPOINTS:
    for b in ENDPOINTS:
        overlap.loc[a, b] = int((present[f"n_{a}"] & present[f"n_{b}"]).sum())
overlap.to_csv(PROC / "endpoint_overlap.csv")
log("\nendpoint overlap:\n" + overlap.to_string())

# ---------------------------------------------------------------- splits
wide = wide.merge(molecules[["inchi_key", "smiles"]], on="inchi_key", how="left", suffixes=("", "_mol"))
# de-duplicate the accidental smiles columns from the earlier merge
if "smiles_mol" in wide.columns:
    wide["smiles"] = wide["smiles"].fillna(wide["smiles_mol"])
    wide = wide.drop(columns=["smiles_mol"])

order = wide["inchi_key"].tolist()
rng = np.random.default_rng(0)

# random
perm = rng.permutation(len(order))
n_train = int(0.8 * len(order)); n_val = int(0.1 * len(order))
split_random = {}
for idx in perm[:n_train]:
    split_random[order[idx]] = "train"
for idx in perm[n_train:n_train + n_val]:
    split_random[order[idx]] = "val"
for idx in perm[n_train + n_val:]:
    split_random[order[idx]] = "test"

# scaffold
scaffold_groups = defaultdict(list)
for key, smi in zip(wide["inchi_key"], wide["smiles"]):
    mol = Chem.MolFromSmiles(smi)
    scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False) if mol else ""
    scaffold_groups[scaf].append(key)
groups = sorted(scaffold_groups.values(), key=len, reverse=True)
rng.shuffle(groups)


def assign_groups(group_list, n_total):
    remaining = {"train": 0.8 * n_total, "val": 0.1 * n_total, "test": 0.1 * n_total}
    assignment = {}
    for group in group_list:
        target = max(remaining, key=lambda k: remaining[k])
        for key in group:
            assignment[key] = target
        remaining[target] -= len(group)
    return assignment


split_scaf = assign_groups(groups, len(order))
train_keys = [k for k, v in split_scaf.items() if v == "train"]
val_keys = [k for k, v in split_scaf.items() if v == "val"]
test_keys = [k for k, v in split_scaf.items() if v == "test"]
log(f"scaffold split sizes: train={len(train_keys)} val={len(val_keys)} test={len(test_keys)}")

pd.DataFrame({"inchi_key": list(split_random), "split": list(split_random.values())}).to_csv(SPLITS / "random_seed0.csv", index=False)
pd.DataFrame({"inchi_key": list(split_scaf), "split": list(split_scaf.values())}).to_csv(SPLITS / "scaffold_seed0.csv", index=False)

# cluster split (Butina if it fits in memory, otherwise MiniBatchKMeans on fingerprints)
fps = []
valid_keys = []
for key, smi in zip(wide["inchi_key"], wide["smiles"]):
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        continue
    fps.append(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048))
    valid_keys.append(key)
log(f"cluster split: clustering {len(fps)} molecules ...")
t0 = time.time()
cluster_method = "butina_tanimoto_dist0.4"
try:
    clusters = Butina.ClusterData(fps, len(fps), 0.4, isDistData=False,
                                  distFunc=DataStructs.TanimotoSimilarity, reordering=False)
except (MemoryError, ValueError) as exc:
    log(f"butina unavailable ({type(exc).__name__}); falling back to MiniBatchKMeans(k=300) on fingerprints")
    from sklearn.cluster import MiniBatchKMeans
    X = np.zeros((len(fps), 2048), dtype=np.uint8)
    for i, fp in enumerate(fps):
        DataStructs.ConvertToNumpyArray(fp, X[i])
    km = MiniBatchKMeans(n_clusters=300, random_state=0, batch_size=4096, n_init=3)
    labels = km.fit_predict(X)
    clusters = [np.flatnonzero(labels == c) for c in range(300)]
    cluster_method = "minibatch_kmeans_k300_on_morgan2048"
log(f"cluster split: {len(clusters)} clusters in {time.time()-t0:.1f}s ({cluster_method})")
cluster_groups = [[valid_keys[i] for i in cluster] for cluster in clusters]
cluster_groups.sort(key=len, reverse=True)
split_but = assign_groups(cluster_groups, len(order))
for k in order:
    split_but.setdefault(k, "test")
log("cluster split sizes: " + str(pd.Series(split_but).value_counts().to_dict()))

pd.DataFrame({"inchi_key": list(split_but), "split": list(split_but.values())}).to_csv(SPLITS / "butina.csv", index=False)
(SPLITS / "cluster_method.txt").write_text(cluster_method + "\n", encoding="utf-8")

# split sanity: endpoint coverage
split_df = pd.DataFrame({"inchi_key": order})
split_df["scaffold"] = split_df["inchi_key"].map(split_scaf)
for endpoint in ENDPOINTS:
    sub = wide[["inchi_key", endpoint, f"n_{endpoint}"]].copy()
    sub = sub[sub[f"n_{endpoint}"] > 0].merge(split_df[["inchi_key", "scaffold"]], on="inchi_key")
    counts = sub["scaffold"].value_counts().to_dict()
    log(f"split coverage {endpoint}: {counts}")

(PROC / "build_log.txt").write_text("\n".join(log_lines), encoding="utf-8")
log("done")