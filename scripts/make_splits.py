#!/usr/bin/env python3
"""Create frozen splits for the SSE dataset.

Reads data/processed/dataset_wide.csv and writes:
  data/splits/random_seed0.csv
  data/splits/scaffold_seed0.csv
  data/splits/cluster_kmeans.csv
  data/splits/split_summary.csv
  data/splits/split_report.txt

Group-aware splits use GroupShuffleSplit so a scaffold/cluster never crosses
train/val/test. Test is 20% of molecules, then val is 12.5% of the remaining
80% (i.e. about 10% overall, subject to group sizes).
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.cluster import MiniBatchKMeans
from sklearn.model_selection import GroupShuffleSplit, train_test_split

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
SPLITS = ROOT / "data" / "splits"
SPLITS.mkdir(parents=True, exist_ok=True)

ENDPOINTS = ["bp", "mp", "fp", "logs", "logp", "logvp",
             "pka_acid", "pka_base", "loghl", "biodeg"]

df = pd.read_csv(PROC / "dataset_wide.csv")
keys = df["inchi_key"].to_numpy()
n = len(df)
print(f"molecules: {n}")

# ---------------- random ----------------
train_idx, rest_idx = train_test_split(np.arange(n), test_size=0.2, random_state=0)
val_idx, test_idx = train_test_split(rest_idx, test_size=0.5, random_state=0)
split_random = np.full(n, "train", dtype=object)
split_random[val_idx] = "val"
split_random[test_idx] = "test"

# ---------------- scaffold ----------------
print("computing Murcko scaffolds ...")
scaffolds = []
for smi in df["smiles"]:
    mol = Chem.MolFromSmiles(smi)
    scaffolds.append(MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False) if mol else "")
scaffolds = np.array(scaffolds)

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=13)
train_pool, test_idx = next(gss.split(np.zeros((n, 1)), groups=scaffolds))
gss2 = GroupShuffleSplit(n_splits=1, test_size=0.125, random_state=13)
train_local, val_local = next(gss2.split(np.zeros((len(train_pool), 1)), groups=scaffolds[train_pool]))
train_idx = train_pool[train_local]
val_idx = train_pool[val_local]
split_scaf = np.full(n, "train", dtype=object)
split_scaf[val_idx] = "val"
split_scaf[test_idx] = "test"
assert len(set(scaffolds[split_scaf == "train"]) & set(scaffolds[split_scaf == "test"])) == 0
assert len(set(scaffolds[split_scaf == "train"]) & set(scaffolds[split_scaf == "val"])) == 0

# ---------------- cluster (MiniBatchKMeans on Morgan) ----------------
print("clustering fingerprints ...")
t0 = time.time()
X = np.zeros((n, 2048), dtype=np.uint8)
for i, smi in enumerate(df["smiles"]):
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        continue
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
    DataStructs.ConvertToNumpyArray(fp, X[i])
k = 300
km = MiniBatchKMeans(n_clusters=k, random_state=0, batch_size=4096, n_init=3)
clusters = km.fit_predict(X)
print(f"clustered into {len(set(clusters))} clusters in {time.time()-t0:.1f}s")

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0)
train_pool, test_idx = next(gss.split(np.zeros((n, 1)), groups=clusters))
gss2 = GroupShuffleSplit(n_splits=1, test_size=0.125, random_state=0)
train_local, val_local = next(gss2.split(np.zeros((len(train_pool), 1)), groups=clusters[train_pool]))
split_cluster = np.full(n, "train", dtype=object)
split_cluster[test_idx] = "test"
split_cluster[train_pool[val_local]] = "val"

# ---------------- write ----------------
for name, split in [
    ("random_seed0", split_random),
    ("scaffold_seed0", split_scaf),
    ("cluster_kmeans", split_cluster),
]:
    pd.DataFrame({"inchi_key": keys, "split": split}).to_csv(SPLITS / f"{name}.csv", index=False)
    print(name, pd.Series(split).value_counts().to_dict())

rows = []
for name, split in [
    ("random_seed0", split_random),
    ("scaffold_seed0", split_scaf),
    ("cluster_kmeans", split_cluster),
]:
    for endpoint in ENDPOINTS:
        mask = df[f"n_{endpoint}"].to_numpy() > 0
        for s in ["train", "val", "test"]:
            rows.append({
                "split": name,
                "endpoint": endpoint,
                "partition": s,
                "n_molecules": int((mask & (split == s)).sum()),
            })
summary = pd.DataFrame(rows)
summary.to_csv(SPLITS / "split_summary.csv", index=False)

lines = ["split sizes (all molecules):"]
for name, split in [("random_seed0", split_random), ("scaffold_seed0", split_scaf), ("cluster_kmeans", split_cluster)]:
    lines.append(f"  {name}: {pd.Series(split).value_counts().to_dict()}")
lines.append("")
lines.append("endpoint coverage:")
lines.append(summary.pivot_table(index=["endpoint", "partition"], columns="split", values="n_molecules").to_string())
(SPLITS / "split_report.txt").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))