# MacroNet / SSE

MacroNet is a scale-aware two-dimensional graph learning framework for efficient and uncertainty-aware prediction of molecular physicochemical properties. The implementation accompanies the manuscript **“MacroNet：用于高效可信理化性质预测的尺度感知二维图学习”**.

The two central model components are:

- **Scale-aware aggregation**: joint sum/mean/attention molecular aggregation with size-conditioned representations.
- **Heteroscedastic uncertainty learning**: per-endpoint uncertainty estimation.

## Contents

This is a minimal source release:

```text
scripts/sse_net.py              Core MacroNet/SSE model and molecular graph construction
scripts/sse_net_dendritic.py    Additional model variants imported by the training harness
scripts/train_sse_net.py        Multi-task training and evaluation entry point
scripts/eval_utils.py           Shared data loading and evaluation utilities
scripts/build_dataset.py        Build the processed multi-endpoint dataset from raw sources
scripts/make_splits.py          Create random, scaffold, and structural-cluster splits
data/raw/MANIFEST.csv           Upstream source URLs, hashes, and license metadata
data/README.md                  Data access and licensing notes
```

Not included: raw data, processed data, split CSV files, caches, checkpoints, prediction files, logs, results, baseline scripts, analysis scripts, and manuscript files.

## Environment

Python 3.11 is recommended.

```bash
pip install -r requirements.txt
```

PyTorch installation depends on the local CUDA/CPU environment. If necessary, install PyTorch first using the instructions at <https://pytorch.org/>.

## Data reconstruction

The dataset is derived from third-party public sources and is **not redistributed** in this repository. Obtain the raw files from the original sources listed in `data/raw/MANIFEST.csv`, arrange them as described in `data/README.md`, then run:

```bash
python scripts/build_dataset.py
python scripts/make_splits.py
```

## Training example

```bash
python scripts/train_sse_net.py \
  --data_dir data \
  --out_dir results \
  --ckpt_dir ckpts/sse \
  --split scaffold_seed0 \
  --out_prefix sse_net_uq \
  --use_h1 --use_h4 \
  --h1_components sum,mean,attn \
  --h1_gate_mode endpoint \
  --h4_beta 0.5 \
  --seeds 0 1 2 3 4 \
  --save_ckpt
```

This repository is a minimal code release; full numerical reproduction may require experiment-specific scripts, checkpoints, and prediction artifacts that are not included here.

## Data licensing and attribution

The code in this repository is released under the MIT License. **This license applies only to the original code and documentation in this repository, not to third-party datasets.**

Third-party data remain subject to their original licenses and citation requirements. In particular, the IUPAC pKa source is distributed under `CC BY-NC 4.0`, which imposes a non-commercial restriction. See `data/README.md` and `data/raw/MANIFEST.csv` before using or redistributing any derived dataset.

## Archival and citation

The software is archived on Zenodo:

- Concept DOI, always resolving to the latest version: <https://doi.org/10.5281/zenodo.24965024>
- Version 1.0.0 DOI: <https://doi.org/10.5281/zenodo.24965025>

When citing the software, please also cite the accompanying manuscript and the original dataset sources.

## License

MIT License; see `LICENSE`.
