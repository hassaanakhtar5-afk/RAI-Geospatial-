# RAI Geospatial Synthetic Data Generation

Production implementation of the responsible AI approach for generating privacy-preserving synthetic geospatial data from multi-modal fused inputs, as described in:

> Hassan, M., Islam, S. et al. (2025). *Beyond Accuracy: Operationalising Responsible AI for Multi-Temporal Geospatial Intelligence.* AI4MultiGIS Project, UKRI CHIST-ERA Grant EP/Z003490/1, Anglia Ruskin University.

---

## Overview

The approach takes heterogeneous geospatial modalities, fuses them into a unified representation, and trains a conditional generative model to produce synthetic data that is statistically faithful, class-balanced, and provably private. Responsible AI constraints are embedded structurally at each phase rather than applied retrospectively.

**Four phases:**

| Phase | Module | RAI Constraint |
|-------|--------|----------------|
| 1 — Data Preparation | `data/` | Fairness (GGI, ZPR), Privacy Layer 1 (k-anonymity) |
| 2 — Generative Training | `models/cgan.py` | Privacy (DP-SGD), Fairness (sEOD penalty) |
| 3 — Validation | `validation/` | Privacy Layer 3 (MIA), Utility (TSTR), Feedback loop |
| 4 — Explainability | `explainability/`, `accountability/` | GWFA, CSD, AD, Accountability docs |

**Novel contributions implemented:**

- `ZonalParityRatio` — zone-level equity metric (ZPR)
- `SpatialEqualOpportunityDifference` — training-time fairness penalty (sEOD)  
- `ProvenanceCompletenessScore` — synthetic data lineage completeness (PCS)
- `ModalityContributionTraceability` — per-component source attribution (MCT)
- `GeographicallyWeightedFeatureAttribution` — spatially varying explanations (GWFA)
- `CounterfactualSpatialDistance` — minimum-intervention sensitivity maps (CSD)
- `AttributionDivergence` — real vs. synthetic reasoning comparison (AD)
- Three-layer privacy architecture: k-anonymity → DP-SGD → MIA verification
- Feedback loop (Δ) with joint fairness-privacy-utility convergence

---

## Installation

```bash
pip install -r requirements.txt
```

**GPU (recommended):** CUDA-enabled PyTorch is required for DP-SGD via Opacus. CPU execution is supported but significantly slower.

---

## Quick Start

### Full pipeline

```bash
python main.py \
  --config configs/config.yaml \
  --mode full \
  --labels_path data/raw/labels.npy \
  --coordinates_path data/raw/coordinates.npy \
  --zone_ids_path data/raw/zone_ids.npy \
  --data_manifest data/raw/modality_manifest.json
```

If `--data_manifest` is omitted or the paths within it do not exist, the pipeline runs on synthetic placeholder data for development and testing.

### Ablation study

```bash
python main.py \
  --config configs/config.yaml \
  --mode ablation \
  --ablation_conditions A0 A1 A2 A3 A4 A5
```

### Single seed (faster development runs)

```bash
python main.py --config configs/config.yaml --mode full --seed 42
```

---

## Data Manifest Format

Create a JSON file listing each raw modality:

```json
[
  {"id": "sentinel2_ndvi_oct", "path": "data/raw/sentinel2_ndvi_oct.tif", "type": "sentinel2"},
  {"id": "lidar_dem",          "path": "data/raw/lidar_dem.tif",           "type": "dem"},
  {"id": "ea_flood_river",     "path": "data/raw/ea_flood_river.shp",      "type": "vector"},
  {"id": "os_roads",           "path": "data/raw/os_roads.shp",            "type": "vector"}
]
```

**Supported types:** `sentinel2`, `dem`, `raster`, `vector`  
All rasters must be GeoTIFF; all vectors must be ESRI Shapefile or GeoPackage.  
All layers are reprojected to `EPSG:32630` at 10 m resolution automatically.

---

## Configuration

All hyperparameters are in `configs/config.yaml`. Key settings:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `privacy.target_epsilon` | 5.0 | DP privacy budget ε |
| `privacy.delta` | 1e-5 | DP privacy parameter δ |
| `fairness.seod_lambda` | 0.1 | Weight of sEOD penalty in discriminator loss |
| `fairness.zpr_tau` | 0.05 | ZPR equity threshold τ |
| `data.k_anonymity` | 5 | Minimum observations per k-anonymity cell |
| `feedback.convergence_threshold` | 0.005 | Δ stopping criterion |
| `model.max_epochs` | 850 | Maximum GAN training epochs |

---

## Output Structure

```
outputs/
├── synthetic/          # Generated synthetic feature matrices (.npy)
├── models/             # Saved generator and discriminator weights
├── results/            # JSON results files with all metrics
├── figures/            # Validation plots (if matplotlib installed)
└── accountability/
    ├── synthetic_datasheet.json    # Datasheet per Gebru et al. (2021)
    ├── model_card.json             # Model Card per Mitchell et al. (2019)
    └── provenance_certificate.json # Machine-readable lineage record
```

---

## Project Structure

```
rai_geospatial/
├── main.py                          # Entry point
├── configs/
│   └── config.yaml                  # All hyperparameters
├── data/
│   ├── ingestion.py                 # Ingestion, harmonisation, PCA fusion
│   └── fairness_privacy.py          # GGI, ZPR, k-anonymity, oversampling
├── models/
│   └── cgan.py                      # Generator, Discriminator, DP-SGD training
├── metrics/
│   └── rai_metrics.py               # All novel metrics: ZPR, PCS, MCT, GWFA, CSD, AD
├── validation/
│   ├── validator.py                 # TSTR protocol, MIA, feedback loop
│   └── ablation.py                  # Ablation study (A0–A5)
├── explainability/
│   └── spatial_explainability.py    # GWFA, CSD, AD wrappers
├── accountability/
│   └── documentation.py             # Datasheet, Model Card, Provenance Certificate
└── pipelines/
    └── rai_pipeline.py              # Full four-phase orchestrator
```

---

## Reproducing Paper Results

The Chelmsford SuDS dataset used in the paper is available via the AI4MultiGIS project data repository. Place files under `data/raw/` and create a manifest as described above. The default `config.yaml` reproduces the ε=5 primary result.

To reproduce the five-seed results reported in Table 7–14:

```bash
python main.py --config configs/config.yaml --mode full
```

To reproduce the ablation table (Table 11):

```bash
python main.py --config configs/config.yaml --mode ablation --ablation_conditions A0 A1 A2 A3 A4 A5
```

Expected primary results at ε=5 (mean ± std, 5 seeds):

| Metric | Value |
|--------|-------|
| Overall Accuracy | 88.4 ± 0.6% |
| Macro F1 | 0.861 ± 0.009 |
| Cohen κ | 0.794 ± 0.011 |
| MIA-AUC | 0.51 ± 0.01 |
| sEOD | 0.13 ± 0.02 |
| ZPR | 0.82 ± 0.03 |
| PCS | 1.0 |
| MCT mean | 0.78 ± 0.03 |
| Mean AD | 0.042 ± 0.006 |

---

## Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| torch | ≥ 2.0.0 | cGAN training |
| opacus | ≥ 1.4.0 | DP-SGD privacy engine |
| scikit-learn | ≥ 1.3.0 | Random Forest, PCA, metrics |
| rasterio | ≥ 1.3.0 | Raster I/O and reprojection |
| fiona | ≥ 1.9.0 | Vector I/O |
| scipy | ≥ 1.11.0 | Spatial statistics |
| numpy | ≥ 1.24.0 | Numerical operations |
| pyyaml | ≥ 6.0 | Configuration |

---

## References

1. Chahal, F., Islam, S., Hassan, M. (2025). *Intelligent Geospatial Fusion Framework.* Deliverable D3.1, UKRI CHIST-ERA EP/Z003490/1.
2. Environment Agency (2024). *Flood Map for Planning — Leeds River Aire Corridor.* https://environment.data.gov.uk/flood-planning
3. Abadi, M. et al. (2016). *Deep Learning with Differential Privacy.* ACM CCS.
4. Mirza, M. & Osindero, S. (2014). *Conditional Generative Adversarial Nets.* arXiv:1411.1784.
5. Mironov, I. (2017). *Rényi Differential Privacy.* IEEE CSF.
