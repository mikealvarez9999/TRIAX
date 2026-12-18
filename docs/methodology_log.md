# Methodology Execution & Verification Log

**Project:** TRIAX (Triage, Relief, and Interpretable Allocation with XAI): Multi-Hazard Post-Disaster Damage Analysis and Coupled Explainable AI (XAI) Resource Allocation Using Geotagged UAV Imagery  
**Plan Reference:** [Methodology Plan](methodology_plan.md)  
**Proposal Reference:** [Research Proposal](research_proposal.md)  
**Literature & Novelty Reference:** [Literature Review & Novelty Analysis](literature_review_novelty.md)

---

## Logging & Verification Protocol

1. Every implemented procedure, software configuration, dataset acquisition step, split rule, model run, ablation, and verification check is recorded chronologically in this document.
2. **Every sub-step of every phase must be both committed to git (with a clear, scoped commit message) and logged here** immediately upon completion, so version history and procedural documentation always stay in sync.
3. Each phase ends with a **Phase Verification & Sign-Off** checklist confirming that all logged procedures match actual execution and satisfy the Phase Exit Gate.

---

## Workstation & Compute Environment Baseline

- **Local Workstation:** Intel Core Ultra 5 125H (18 threads), 15 GiB RAM, no local GPU (`linux` x86_64).
- **Local Storage Note:** Root ext4 partition (`/`) has limited free space (~13 GiB available at project start); large raw imagery datasets are planned for external/cloud storage or curated subsets rather than storing all raw archives on `/`.
- **Compute Split Strategy:** Local CPU environment for indexing, vector fusion, TPS alignment prototyping, `OSMnx` graph pruning, MILP/ALNS solving, SHAP/constraint XAI, and dashboard; Cloud GPU (Colab Pro / Kaggle / University HPC) for vision backbone training, MC-Dropout calibration, and large orthomosaic inference.

---

## Phase 0: Environment Setup, Benchmark Curation & Unified Ontology

**Phase Goal:** Establish a leakage-free multi-hazard benchmark spanning North America, Türkiye, and South/Southeast Asia under a single unified label schema (`T0`-`T4`, `R0`-`R2`).

### Step 0.1: Repository & Reproducible Stack

- **Status:** Completed & Verified (2026-12-17)
- **Procedures Executed:**
  - Configured project metadata and reproducible dependencies in [pyproject.toml](../pyproject.toml) targeting Python `3.12` (`>=3.12,<3.13`).
  - Created `.venv` via `uv venv --python 3.12 .venv` using local CPython `3.12.16`.
  - Initialized modular Python packages under `src/`:
    - `src/common/`: shared configuration, reproducibility helpers ([repro.py](../src/common/repro.py)), and upcoming Phase 0.3 ontology/manifest schemas.
    - `src/georeg/`: geospatial registration and multi-source vector fusion (`rasterio==1.5.2`, `geopandas==1.2.1`, `shapely==2.2.0`, `pyproj==3.8.0`, `scipy==1.18.1`, `scikit-image==0.26.0`, `opencv-python-headless==5.1.0.95`).
    - `src/perception/`: multi-hazard segmentation and typology head (`torch==2.16.0+cpu`, `torchvision==0.29.2+cpu`, `timm==1.0.32`, `segmentation-models-pytorch==0.6.0`, `albumentations==2.0.8`, `torchmetrics==1.9.0`).
    - `src/calibration_xai/`: uncertainty calibration and two-tier XAI (`shap==0.54.1`, `grad-cam==1.5.7`, `netcal==1.4.0`).
    - `src/logistics/`: dynamic OSM graph pruning and MILP/ALNS routing (`osmnx==2.2.0`, `networkx==3.7`, `ortools==9.15.6755`, `highspy==1.16.1`).
    - `src/dashboard/`: Streamlit viewer skeleton ([app.py](../src/dashboard/app.py), `streamlit==1.68.0`, `folium==1.0.0`) with Esri World Imagery XYZ reference URL (visual cross-check only).
  - Created [configs/project.yaml](../configs/project.yaml), `data/{raw,interim,processed,manifests}/`, [.gitignore](../.gitignore), [README.md](../README.md), and [tests/test_smoke_imports.py](../tests/test_smoke_imports.py).
  - Installed CPU-variant PyTorch (`torch==2.16.0+cpu`, `torchvision==0.29.2+cpu`) into `.venv` (113 packages total) to match the no-GPU workstation and exported exact locked versions to [requirements-lock-cpu.txt](../requirements-lock-cpu.txt).
- **Verification Results:**
  - `.venv/bin/pytest -v`: **26/26 passed** (6 project packages + 20 core library imports, 15.69s).
  - `.venv/bin/ruff check src tests`: **All checks passed**.
  - Remaining free space on `/` (`/dev/nvme0n1p8`): **11 GiB** (confirming large raw datasets must live on mounted secondary/NTFS storage or Cloud GPU storage).

### Step 0.2: Dataset Acquisition & Strict Geographic/Event Splitting

- **Status:** Completed & Verified (2026-12-18)
- **Storage & Compute Decision:** All raw datasets were downloaded directly into Google Drive (`MyDrive/Research_Data/raw/`) via Google Colab CPU runtime (`0.08 CU/hr`), with all `.zip`/`.tgz` archives deleted after extraction and nested vendor folder structures normalized.
- **Endpoint Verification & Acquisition Summary:**
  - `xbd` (`44,137` files, `130.31 GB`): Official `xview2.org` GeoTIFF archive (`part-aa`..`af` + `xview_geotransforms.json`), SHA1-verified and flattened to `xbd/{hold,test,tier1,tier3}/{images,labels}` + `xbd/xview_geotransforms.json`.
  - `crasar_u_droids` (`203.76 GB`, `294` GeoTIFFs + `639` JSONs): Downloaded from Hugging Face (`CRASAR/CRASAR-U-DROIDs`); `.cache/` metadata removed; layout `crasar_u_droids/{train,valid,test,format}/`.
  - `rescuenet` (`8,993` files, `22.10 GB`): Downloaded via Springer Nature Figshare Collection API (`6647354`); normalized to `rescuenet/{train,val,test}/{images,masks}` + `classification/`.
  - `floodnet` (`7,031` files, `12.16 GB`): Downloaded via Dropbox (`dl=1`); normalized to `floodnet/{train,val,test}/{images,masks}` + `color_masks/`.
  - `uavs_tebde` (`1,636` original images, `0.44 GB`): Downloaded from Mendeley (`5m349hfvkb`); flattened to `uavs_tebde/{collapsed,damaged,intact}/` and redundant pre-augmented `.rar` archives removed to prevent split leakage.
  - `aifloodsense` (`946` files, `0.05 GB`): Downloaded from Kaggle (`cpanag/aifloodsense`); flattened to `aifloodsense/{train,test}/{images,masks}` + CSVs.
  - `oam` (`26` curated UAV GeoTIFFs + `oam_uav_catalog.csv` with `134` South/SE Asia UAV rows): Cleaned bbox overlap (moved Cox's Bazar/Teknaf imagery from `myanmar/` to `bangladesh/`, Chiang Mai flood orthophoto to `thailand_flood/`), and fetched `indonesia_palu_eq/` (`Kawasan Palu Barat`, `Kawasan Likuifaksi Perumnas Balaroa`) and `philippines_leyte/` (`Barangay Marasbaras, Tacloban`).
- **Artifacts Created:** [00_download_datasets_colab.ipynb](../notebooks/00_download_datasets_colab.ipynb), [colab_download_datasets.py](../scripts/colab_download_datasets.py).

### Step 0.3: Unified Actionable Typology Schema

- **Status:** Completed & Verified (2026-12-18)
- **Procedures Executed:**
  - Implemented unified operational ontology in [ontology.py](../src/common/ontology.py):
    - Building typology (`BuildingTypology`): `T0_UNDAMAGED (0)`, `T1_ROOF_DAMAGE (1)`, `T2_INUNDATED_ISOLATED (2)`, `T3_PARTIAL_COLLAPSE (3)`, `T4_TOTAL_COLLAPSE (4)`, `IGNORE (-1)`.
    - Road typology (`RoadTypology`): `R0_CLEAR (0)`, `R1_DEGRADED (1)`, `R2_BLOCKED (2)`, `IGNORE (-1)`.
    - 7-class pixel semantics (`PixelClass`): `BACKGROUND`, `BUILDING_ROOF_INTACT`, `BUILDING_ROOF_DAMAGED`, `RUBBLE_DEBRIS`, `FLOODWATER`, `ROAD_CLEAR`, `ROAD_OBSTRUCTED`.
    - Deterministic source mappings for `xBD`, `CRASAR-U-DROIDs`, `UAVs-TEBDE`, `FloodNet`, and `RescueNet`, plus dispatch asset compatibility rules.
  - Implemented manifest schema and strict leak checker in [manifest.py](../src/common/manifest.py) and [build_phase0_manifest.py](../scripts/build_phase0_manifest.py), assigning `xBD` splits strictly by disaster event rather than `tier1`/`test`/`hold` folders.
  - Added unit tests in [test_ontology_and_manifest.py](../tests/test_ontology_and_manifest.py) (**30/30 pytest tests passing**, `ruff check` clean).
- **Generated Drive Manifest Artifacts (`MyDrive/Research_Data/manifests/`):**
  - `phase0_manifest.parquet` (`20,052` indexed records)
  - `oam_crasar_footprints.geojson` (`76` georeferenced UAS/OAM orthomosaic footprints in `EPSG:4326`)
  - `phase0_baseline_stats.json`
- **Baseline Dataset Statistics (2026-12-18):**
  - **Total records:** `20,052` (`0` unknown xBD events)
  - **Disjoint event counts:** `train = 45`, `val = 20`, `test = 24` (`zero_event_overlap_verified = true`)
  - **By dataset (`train / val / test`):** `floodnet` (`1,445 / 450 / 448`), `rescuenet` (`3,595 / 449 / 450`), `aifloodsense` (`376 / 0 / 94`), `uavs_tebde` (`0 / 0 / 1,635`), `crasar_u_droids` (`36 / 4 / 12` UAS orthomosaics), `oam` (`7 / 10 / 7` UAV orthomosaics), `xbd` (`3,408 / 6,663 / 963` post-disaster scenes)
  - **By hazard:** `flood` (`4,229`), `hurricane_typhoon` (`6,523`), `earthquake` (`1,833`), `multi` (`1,095`), `wildfire` (`6,372`)
  - **By GSD bucket:** `fine` (`8,534`), `medium` (`9`), `coarse` (`5`), `satellite` (`11,034`), `unknown` (`470`)

### Phase 0 Exit Gate & Verification

- **Exit Gate Criteria:** Unified GeoJSON + GeoTIFF tile manifest verified; zero event overlap between train/val/test; baseline dataset statistics logged.
- **Verification Checklist:**
  - [x] Step 0.1 reproducible stack installed and smoke tests passing (`26/26` + `4/4` = `30/30` pytest passing)
  - [x] Step 0.2 datasets acquired, reorganized, and storage paths indexed (`~371.9 GB` across 7 datasets in Google Drive)
  - [x] Step 0.3 unified ontology (`T0`-`T4`, `R0`-`R2`) implemented and source labels mapped
  - [x] Event-disjoint and geographically disjoint splits verified (`zero_event_overlap_verified: true`)
  - [x] Baseline dataset statistics generated and logged
  - [x] Phase 0 log accuracy reviewed and confirmed

---

## Phase 1: Multi-Source Vector Fusion & Road-Anchored Non-Rigid Alignment (Novelty #1)

**Phase Goal:** Eliminate the non-uniform sUAS alignment bottleneck proved by Manzini et al. (2025, 2026) and maximize structural footprint recall in unmapped South/Southeast Asian areas.

### Step 1.1: Hierarchical Multi-Source Vector Fusion

- **Status:** Completed Locally & Unit-Tested (2026-12-18); ready for full AOI execution on Colab CPU
- **Procedures Executed:**
  - Implemented hierarchical footprint deduplication and priority merging in [vector_fusion.py](../src/georeg/vector_fusion.py):
    - Automatic local UTM CRS selection (`utm_crs_for_bounds`).
    - Geometry validation/repair and confidence filtering (`google_min_confidence >= 0.65`, `min_area_m2 >= 4.0`).
    - `STRtree` spatial intersection + Union-Find clustering merging pairs with `IoU > 0.30` or mutual containment `> 0.70`, prioritizing `OSM > Google Open Buildings v3 > Microsoft Footprints`.
    - Provenance tracking (`primary_source`, `src_osm`, `src_google`, `src_ms`, `confidence`, `area_m2`) and `compute_coverage_ablation()`.
  - Implemented AOI vector fetchers in [fetchers.py](../src/georeg/fetchers.py):
    - `fetch_osm_vectors()` via `osmnx==2.2.0` (`building=*` and `highway=*`).
    - `fetch_microsoft_footprints()` via Bing level-9 quadkey indexing against Microsoft's `dataset-links.csv`.
    - `load_google_open_buildings_file()` for Parquet/GeoJSON/CSV(.gz) Google Open Buildings v3 layers.
  - Added unit tests in [test_vector_fusion.py](../tests/test_vector_fusion.py).
- **Verification Results:**
  - `.venv/bin/pytest -v`: **33/33 passed**.
  - `.venv/bin/ruff check src tests`: **All checks passed**.

### Step 1.2: Road-Intersection-Anchored Piecewise Non-Rigid Registration

- **Status:** Completed Locally & Unit-Tested (2026-12-18); ready for `CRASAR-U-DROIDs` & `OAM` benchmarking in Step 1.3
- **Procedures Executed:**
  - Implemented road-junction and bearing-descriptor extraction in [junctions.py](../src/georeg/junctions.py) (`extract_vector_junctions()` with `unary_union` noding, and `extract_mask_junctions()` via `skimage.morphology.skeletonize` + 8-connected branch points + outer-ring angle clustering).
  - Implemented topology + local-smoothness matcher in [matcher.py](../src/georeg/matcher.py) (`match_junctions()` combining spatial proximity, degree compatibility, cyclic bearing distance, Hungarian assignment, and local neighborhood median displacement consistency; plus `match_building_cluster_anchors()` rural fallback).
  - Implemented regularized Thin-Plate Spline warping, global baselines, and Tier-1 XAI confidence in [tps_alignment.py](../src/georeg/tps_alignment.py) (`fit_tps_warp()` via `scipy.interpolate.RBFInterpolator`, `fit_global_affine_warp()`, `fit_global_homography_warp()`, `compute_alignment_confidence()` producing `u_align`, and `warp_geodataframe()`).
  - Added unit tests in [test_junctions.py](../tests/test_junctions.py), [test_matcher.py](../tests/test_matcher.py), and [test_tps_alignment.py](../tests/test_tps_alignment.py) (proving piecewise TPS achieves `< 0.5 m` RMSE and `< 0.25x` global homography error under simulated non-uniform distortion).
- **Verification Results:**
  - `.venv/bin/pytest -q`: **39/39 passed**.
  - `.venv/bin/ruff check src tests`: **All checks passed**.

### Step 1.3: Phase 1 Benchmarks & Ablations

- **Status:** Benchmark Suite Implemented & Unit-Tested Locally (2026-12-18); ready for Colab CPU execution
- **Procedures Executed:**
  - Added no-auth chunked Google Open Buildings v3 S2-cell fetcher (`fetch_google_open_buildings()` via public `tiles.geojson` + streaming `.csv.gz` filtering) in [fetchers.py](../src/georeg/fetchers.py).
  - Implemented quantitative alignment metrics and method comparison in [benchmarks.py](../src/georeg/benchmarks.py): `circular_variance()` (Manzini et al. formula), `polygon_iou()`, `evaluate_alignment()` (centroid offset mean/p95/RMSE in meters & pixels, Polygon IoU, Road-buffer IoU), and `compare_alignment_methods()` (`raw_unaligned`, `global_affine`, `global_homography`, `piecewise_tps` with wall-clock timing).
  - Added unit tests in [test_georeg_benchmarks.py](../tests/test_georeg_benchmarks.py) and [test_vector_fusion.py](../tests/test_vector_fusion.py) (**42/42 pytest tests passing**, `ruff check` clean).
  - Created Colab CPU runner notebook [01_phase1_vector_fusion_and_alignment_colab.ipynb](../notebooks/01_phase1_vector_fusion_and_alignment_colab.ipynb) for the `OAM` multi-source coverage ablation (`OSM-only` vs. `OSM+Google+MS`) and `CRASAR-U-DROIDs` alignment schema inspection.
- **Pending Execution Outputs:**
  - Run [01_phase1_vector_fusion_and_alignment_colab.ipynb](../notebooks/01_phase1_vector_fusion_and_alignment_colab.ipynb) in Colab CPU to generate `phase1_coverage_ablation.csv` and inspect `CRASAR-U-DROIDs` adjustment JSON schema for full `7,880` building / `9,184` road evaluation.

### Project Naming Decision (2026-12-18, Post-Step 1.3)

- **Decision:** Formally named the project **TRIAX** (*Triage, Relief, and Interpretable Allocation with XAI*).
- **Context & Rationale:** Up through Phase 0 and Step 1.3, the project was informally referred to as `GroundTruth` (and packaged in `pyproject.toml` / `configs/project.yaml` under the descriptive slug `multi-hazard-uav-xai-logistics`). At this exact stage (2026-12-18), we finalized the formal name **TRIAX** for the codebase, research report, and target paper. `GroundTruth` was retired to avoid terminology collisions with standard ML/remote-sensing "ground truth" labels and existing tools (such as AWS SageMaker Ground Truth), while **TRIAX** showed no direct collisions across arXiv, Google Scholar, GitHub, and PyPI in the UAV disaster-response and XAI domain.
- **Files Updated:** [pyproject.toml](../pyproject.toml), [configs/project.yaml](../configs/project.yaml), [README.md](../README.md), [app.py](../src/dashboard/app.py), [research_proposal.md](research_proposal.md), [literature_review_novelty.md](literature_review_novelty.md), [methodology_plan.md](methodology_plan.md), and this log.
