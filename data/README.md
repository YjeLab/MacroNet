# Data access, licensing, and reconstruction

This repository does **not** redistribute the SSE measurement data. The data are derived from third-party public sources and remain subject to the original providers' licenses, attribution requirements, and use restrictions.

The source repository therefore contains only:

- `raw/MANIFEST.csv` — source URLs, file hashes, license metadata, and notes;
- this README;
- scripts that reconstruct the dataset after the user obtains the raw files.

## Upstream sources

| Source | Use in SSE | License/status recorded in manifest |
|---|---|---|
| OPERA | bp, mp, logS/water solubility, logP, logVP, logHL, pKa, biodeg inputs | MIT |
| AqSolDB | additional aqueous solubility measurements | MIT |
| Bradley melting point dataset | melting-point measurements | CC0 |
| Sun et al. flash-point dataset | flash-point measurements | CC BY 4.0 |
| IUPAC dissociation constants | acidic/basic pKa measurements | CC BY-NC 4.0 |

Important: the IUPAC pKa data carry a **non-commercial** restriction. Any derived dataset containing pKa measurements or measurement-derived values must be handled consistently with `CC BY-NC 4.0`. The MIT license of this repository applies only to the original code and documentation, not to upstream data or derived measurement tables.

Before reuse, check the current upstream pages and license texts. The manifest is a convenience record, not a substitute for the original license files.

## Expected raw-data layout

After downloading the files from the links in `raw/MANIFEST.csv`, arrange them as follows:

```text
data/raw/
  MANIFEST.csv
  opera/
    OPERA_Data.zip
    extracted/
      BP_2.9_update.csv
      HL_2.9_update.csv
      LogP_2.9_update.csv
      MP_2.9_update.csv
      VP_2.9_update.csv
      WS_2.9_update.csv
      BP_QR.sdf
      Biodeg_QR.sdf
      HL_QR.sdf
      LogP_QR.sdf
      MP_QR.sdf
      RBiodeg_QR.sdf
      VP_QR.sdf
      WS_QR.sdf
      pKa_QR.sdf
  aqsoldb/
    data_curated.csv
    LICENSE
    README.md
  bradley/
    BradleyMeltingPointDataset.xlsx
  flashpoint/
    integrated_dataset_public.csv
    README.txt
  iupac_pka/
    iupac_high-confidence_v2_4.csv
```

`scripts/build_dataset.py` reads the CSV/XLSX/SDF files under this layout. The OPERA archive should be extracted into `data/raw/opera/extracted/`.

## Reconstruction

From the repository root:

```bash
python scripts/build_dataset.py
python scripts/make_splits.py
```

The build script standardizes structures, preserves measurement provenance, merges replicate measurements, records conflicts, and writes:

```text
data/processed/molecules.csv
data/processed/measurements_long.csv
data/processed/dataset_wide.csv
data/processed/endpoint_audit.csv
data/processed/endpoint_overlap.csv
data/processed/build_log.txt
```

The split script writes:

```text
data/splits/random_seed0.csv
data/splits/scaffold_seed0.csv
data/splits/cluster_kmeans.csv
data/splits/split_summary.csv
data/splits/split_report.txt
```

Large caches such as `cache_molgraphs.pkl`, `cache_unimolv2_inputs.pkl`, and `cache_2d_features.npz` are generated during training or baseline preprocessing. They are reproducible artifacts and should not be committed.

## Redistribution policy for derived data

If a derived data package is later released outside this source repository, it should:

1. include the original citations and license notices;
2. preserve the non-commercial restriction imposed by the IUPAC pKa source;
3. distinguish raw measurements, standardized structures, conflict-resolution decisions, and model-ready aggregated values;
4. include the manifest hashes and exact build-script version used to construct it;
5. preferably be archived separately, for example on Zenodo, rather than committed into the Git source history.
