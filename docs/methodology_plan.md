# Phase-by-Phase Research Methodology Plan
**Project:** TRIAX (Triage, Relief, and Interpretable Allocation with XAI): Multi-Hazard Post-Disaster Damage Analysis and Coupled Explainable AI (XAI) Resource Allocation Using Geotagged UAV Imagery  
**Source Documents:**
- [Research Proposal](file:///home/raiyan/Projects/Research/docs/research_proposal.md)
- [Literature Review & Novelty Analysis](file:///home/raiyan/Projects/Research/docs/literature_review_novelty.md)

---

## 0. Strategic Blueprint: How We Hit Every Novelty Point Hard

Based on the critical stress-test in the [Literature Review & Novelty Analysis](file:///home/raiyan/Projects/Research/docs/literature_review_novelty.md), standard "UAV segmentation + Grad-CAM" or "fine-tuning on Asian datasets" will be rejected as incremental by top-tier remote sensing, robotics, or disaster informatics reviewers. Every phase in this plan is engineered to defend and prove **four interlocking, measurable novelty claims**:

1. **Novelty 1 (Non-Uniform Road-Anchored Alignment + Multi-Source Vector Fusion):** Explicitly solves the non-uniform sUAS distortion problem quantified by Manzini et al. (2025, 2026) on `CRASAR-U-DROIDs` (where global homography fails due to circular variance 0.28 and misaligned roads degrade segmentation by 5.596% Macro IoU). We replace global homography with **piecewise non-rigid Thin-Plate Spline (TPS) registration anchored on road intersections**, combined with **hierarchical OSM + Google Open Buildings + Microsoft Building Footprints fusion** to recover unmapped rural/informal South and Southeast Asian structures and enable **vision-vector boolean occlusion** in calm floodwaters.
2. **Novelty 2 (Calibrated Multi-Hazard Damage Typology & Cross-Regional Adaptation):** Moves beyond binary `Damaged`/`Undamaged` labels (critiqued by Xiao et al., 2025, 2026) to an **actionable, asset-matched damage typology (`T0`-`T4` for buildings, `R0`-`R2` for roads)** across both earthquakes and floods. Simultaneously resolves the **satellite/US-to-UAV overconfidence failure mode** proved by Soyhan et al. (2026) via **few-shot footprint-guided adaptation (20-40 patches/class)**, **target-domain temperature scaling**, and **epistemic uncertainty triage**.
3. **Novelty 3 (Coupled Two-Tier Perception-to-Decision Causal XAI):** Bridges the gap between crowded standalone perception saliency maps (Grad-CAM) and vision-disconnected tabular optimization XAI (Hsu, 2026; Agasi et al., 2026), while directly mitigating the "correct label + wrong localization" human over-trust trap identified by Morrison et al. (2023) and Shin et al. (2021). Tier 1 pairs **footprint-masked Grad-CAM++** with **alignment residuals and epistemic uncertainty flags**; Tier 2 links those exact perception features into **SHAP zone-priority attributions** and **MILP binding-constraint / dual-price counterfactual explanations**.
4. **Novelty 4 (Closed-Loop Dynamic OSM Graph Pruning + Carrier-Aware Multi-Asset Allocation):** Closes the open loops in `RS-Routing` (Dong et al., 2026: path-only, no building triage or multi-asset dispatch) and Priya et al. (2026: lacks dynamic OSM road integration). Translates aligned flood/debris masks directly into **carrier-specific `OSMnx` edge pruning and traversal penalties** (boats vs. trucks/ambulances vs. rubble-clearing excavators vs. UAVs) inside a **typology-matched MILP/ALNS solver** running within a single UAV sortie turnaround window.

### Compute & Storage Execution Split (Practicality Guardrail)
- **Local Workstation (18-thread CPU, 15 GiB RAM, no local GPU):** Data indexing, OSM/Google/Microsoft vector fusion, piecewise TPS alignment prototyping, `OSMnx` graph pruning, OR-Tools/HiGHS MILP/ALNS optimization, SHAP + constraint explanation engine, and operator dashboard.
- **Cloud GPU Environment (Colab Pro / Kaggle / University HPC):** Training and fine-tuning vision backbones (`SegFormer`, `DINOv2/v3` footprint pooling heads, `ConvNeXt`), MC-Dropout ensemble calibration, and tiled orthomosaic inference benchmarks.

---

## Phase 0: Environment Setup, Benchmark Curation & Unified Ontology

**Goal:** Establish a leakage-free multi-hazard benchmark spanning North America, Türkiye, and South/Southeast Asia under a single unified label schema.

### 0.1 Repository & Reproducible Stack
Initialize modular Python packages inside `/home/raiyan/Projects/Research`:
- `src/georeg/` (`rasterio`, `geopandas`, `shapely>=2.0`, `pyproj`, `scipy`, `scikit-image`, `opencv-python`)
- `src/perception/` (`torch`, `timm`, `segmentation-models-pytorch`, `albumentations`, `torchmetrics`)
- `src/calibration_xai/` (`shap`, `pytorch-grad-cam`, `netcal` / custom ECE + temperature scaling)
- `src/logistics/` (`osmnx`, `networkx`, `ortools`, `highspy` / `scipy.optimize`)
- `src/dashboard/` (lightweight web/QGIS/Streamlit viewer with Esri World Imagery XYZ reference layer)

### 0.2 Dataset Acquisition & Strict Geographic/Event Splitting
Curate and tile imagery at harmonized Ground Sampling Distance (GSD, e.g., 3-10 cm/px where native, or explicit multi-GSD buckets to directly test Manzini et al.'s GSD-variation challenge):

| Role | Datasets | Target Events / Regions | Use |
| :--- | :--- | :--- | :--- |
| **Source Pre-training (Flood & Structural)** | `FloodNet`, `RescueNet`, `xBD` (nadir pre-training for damage scale) | USA (Harvey, Michael), Global | Base feature & multi-scale damage representations |
| **Alignment & Road Benchmark** | `CRASAR-U-DROIDs` (21,716 buildings, 7,880 adjustments + 657 km roads, 9,184 adjustments) | 10 US disasters | **Exact quantitative alignment validation** against Manzini et al. (2025, 2026) |
| **Regional Cross-Domain (South/SE Asia Floods & Typhoons)** | `AIFloodSense` (Bangladesh/South Asia) + `OpenAerialMap (OAM)` HOTOSM/Red Cross orthomosaics | Bangladesh, Philippines, Indonesia, Myanmar, Nepal | Few-shot adaptation (20-40 patches/class) + **held-out zero-shot regional test events** |
| **Non-US Earthquake Collapse** | `UAVs-TEBDE` + `OAM` Nepal/Indonesia earthquake orthomosaics | Türkiye (2023), Nepal/Indonesia | Cross-regional seismic collapse & rubble testing |

**Strict Split Rule:** Never split tiles randomly from the same orthomosaic across train and test. All splits must be **event-disjoint and geographically disjoint** (e.g., train on Bangladesh Event A / Philippines Typhoon X; test on unseen Bangladesh Event B / Indonesia Flood Y / Nepal Quake Z).

### 0.3 Unified Actionable Typology Schema
Map all source annotations and new regional few-shot annotations into two linked schemas:

- **Building-Level Operational Typology (`T0`-`T4`):**
  - `T0` (**Undamaged / Accessible**): Intact roof, no surrounding flood occlusion or structural debris.
  - `T1` (**Envelope / Roof Damage**): Partial/total roof cover loss without structural collapse (dispatches tarps, repair kits).
  - `T2` (**Inundated / Flood-Isolated**): Footprint overlaps water mask above threshold or all incident road access edges are `R2` (dispatches rescue boats, medical/food kits).
  - `T3` (**Partial Structural Collapse / Heavy Damage**): Localized wall/story failure or heavy foundation scour (dispatches structural shoring + medical triage).
  - `T4` (**Total Structural Collapse / Rubble-Buried**): Pancake collapse or complete structural disintegration (dispatches USAR teams + heavy excavators).
- **Road-Segment Operational Typology (`R0`-`R2`):**
  - `R0` (**Clear / Passable**): Wheeled vehicles and emergency trucks passable at nominal speed.
  - `R1` (**Degraded / Partially Obstructed**): Shallow water or partial shoulder debris; high-clearance/4x4 or boat passable with speed penalty.
  - `R2` (**Blocked / Submerged / Collapsed**): Impassable for wheeled relief vehicles; requires boat (if flood) or excavator clearance (if earthquake rubble) or UAV airdrop.

**Phase 0 Exit Gate:** Unified GeoJSON + GeoTIFF tile manifest verified; zero event overlap between train/val/test; baseline dataset statistics logged.

---

## Phase 1: Multi-Source Vector Fusion & Road-Anchored Non-Rigid Alignment (Novelty #1)

**Goal:** Eliminate the non-uniform sUAS alignment bottleneck proved by Manzini et al. (2025, 2026) and maximize structural footprint recall in unmapped South/Southeast Asian areas.

### 1.1 Hierarchical Multi-Source Vector Fusion
For any Area of Interest (AOI) bounding box:
1. Pull **OSM** roads (`highway=*`) and building polygons (`building=*`).
2. Pull **Google Open Buildings v3** (high recall in South/SE Asia informal settlements) and **Microsoft Global ML Building Footprints**.
3. **Deduplication & Priority Merge:**
   - Reproject all layers to local UTM CRS.
   - Compute spatial intersection graph (`STRtree`). Two polygons with IoU > 0.30 or mutual containment > 0.70 are merged, prioritizing attribute-rich OSM > higher-IoU-confidence Google Open Buildings (filter confidence >= 0.65) > Microsoft Footprints.
   - Record source provenance (`src_osm`, `src_google`, `src_ms`) per polygon for downstream ablation and XAI.

### 1.2 Road-Intersection-Anchored Piecewise Non-Rigid Registration
Replace the proposal's vulnerable global homography with a **3-step local non-rigid pipeline**:
1. **Step 1 (Coarse Geo-Initialization):** Place UAV orthomosaic / nadir-rectified frame using EXIF/POS metadata (typical drift 1.5-5 m, or up to ~75 px in wide-area sUAS orthomosaics).
2. **Step 2 (Road & Junction Anchor Extraction):**
   - Run a lightweight road-centerline + intersection detector (or skeletonize the Phase 2 road segmentation mask) in image space to extract candidate road junction nodes $\mathcal{J}_{\text{img}} = \{p_i\}$ and local road orientation vectors.
   - Extract corresponding road intersections $\mathcal{J}_{\text{vec}} = \{q_j\}$ from the fused OSM road graph within a coarse search radius $R_{\text{search}}$ (e.g., 15 m).
   - Match $\mathcal{J}_{\text{img}} \leftrightarrow \mathcal{J}_{\text{vec}}$ using **local graph-topology descriptors** (incident edge count + sorted bearing angles) + **Iterative Closest Point (ICP) / Hungarian assignment with local RANSAC consistency** (rejecting outlier matches whose displacement vector violates local neighborhood smoothness).
   - *Fallback for rural areas with sparse road intersections:* Add building-centroid/corner cluster anchors via chamfer matching against visible roof masks.
3. **Step 3 (Piecewise Non-Rigid Warping):**
   - Fit a regularized **Thin-Plate Spline (TPS)** (or piecewise affine Delaunay triangulation) mapping $\Phi: \mathbb{R}^2 \to \mathbb{R}^2$ over the verified anchor pairs $\{(q_k, p_k)\}$, with smoothing regularization $\lambda_{\text{TPS}}$ to prevent fold-overs.
   - Warp the fused vector building polygons and road centerlines into exact image coordinates (and store the **local TPS residual / anchor density** as an alignment confidence feature $u_{\text{align}}$ for Tier-1 XAI!).

### 1.3 Phase 1 Benchmarks & Ablations (Hitting Manzini et al. Hard)
Evaluate directly on **`CRASAR-U-DROIDs`** (using its 7,880 ground-truth building adjustments and 9,184 road adjustments) AND a **manually corrected subset of South/SE Asia `OAM` tiles**:
- **Baselines:** (a) Raw EXIF/POS unaligned vectors, (b) Global Affine/Homography (the naive proposal baseline), (c) **Ours (Road-Anchored Piecewise TPS)**.
- **Metrics:** Mean & 95th-percentile Centroid Offset (px & meters), Polygon IoU before/after alignment, Circular Variance of residual vectors, and **downstream Road Damage Macro-IoU recovery** (measuring how much of Manzini et al.'s 5.596% degradation we recover).
- **Coverage Ablation:** Building count recall of OSM-only vs. OSM + Google + Microsoft in rural Bangladesh / Indonesia / Nepal test tiles.

**Phase 1 Exit Gate:** Piecewise TPS beats global homography on `CRASAR-U-DROIDs` and OAM test orthomosaics by statistically significant margins on Polygon IoU and Centroid RMSE, with runtime <= 2-5 seconds per tile/sortie chunk.

---

## Phase 2: Multi-Hazard Perception, Footprint-Conditioned Typology & Vision-Vector Occlusion (Novelty #2a)

**Goal:** Build a unified, single-sortie-fast perception engine that handles both earthquake structural collapse and calm-water flood inundation via hazard-adaptive vision-vector fusion.

### 2.1 Dual-Branch Architecture (Pixel Semantics + Footprint Typology)
1. **Branch A: Multi-Hazard Pixel Segmentation Network:**
   - **Backbone Choice:** Compare a fast transformer/hybrid encoder (`SegFormer-B2` or `ConvNeXt-Tiny` UPerNet/FPN, ~25-30M params) against `PGDNet`-style lightweight baselines for single-sortie speed.
   - **Pixel Classes:** `{Background, Building_Roof_Intact, Building_Roof_Damaged, Rubble_Debris, Floodwater_Muddy_Clear, Road_Clear, Road_Obstructed}`.
   - **Loss:** Weighted Cross-Entropy + Focal-Tversky / Lovasz-Softmax loss (handles severe class imbalance on rubble and narrow roads).
2. **Branch B: Aligned-Footprint-Conditioned Typology Head (Single-Temporal):**
   - Inspired by `Damage-TriageFormer` (Xiao et al., 2026), but adapted for multi-hazard UAV + **aligned** vector polygons:
   - For each aligned building footprint $b_i$ (from Phase 1), expand by a 2 m context halo (capturing surrounding rubble, scour, or water contact) and apply **Rotated RoIAlign / Polygon-Masked Feature Pooling** over multi-scale backbone features + Branch A probability maps.
   - Predict 5-class building typology probabilities $\hat{p}(T_0..T_4 \mid b_i)$.

### 2.2 Vision-Vector Spatial Boolean Occlusion (Flood Mode)
To catch **calm floodwaters** where roofs look completely intact visually (causing pixel-only classifiers to predict `Undamaged`):
- For every aligned building polygon $b_i$, compute deterministic geometric features from Branch A's water mask $M_{\text{water}}$ and debris mask $M_{\text{debris}}$:
  - **Interior Overlap Ratio:** $r_{\text{int}}(b_i) = \frac{\text{Area}(b_i \cap M_{\text{water}})}{\text{Area}(b_i)}$
  - **Perimeter Contact Ratio:** $r_{\text{ring}}(b_i) = \frac{\text{Area}(\text{Buffer}_{2\text{m}}(b_i) \setminus b_i \cap M_{\text{water}})}{\text{Area}(\text{Buffer}_{2\text{m}}(b_i) \setminus b_i)}$ (detects dry-roof houses standing in deep water!)
  - **Graph Isolation Flag:** $\mathbb{I}_{\text{iso}}(b_i)$ from Phase 4 road pruning (whether all adjacent road segments within 50 m are `R2`).
- Fuse $(r_{\text{int}}, r_{\text{ring}}, \mathbb{I}_{\text{iso}})$ with Branch B's visual logits via a **gated fusion layer** (or calibrated probabilistic rule) so inundated-but-intact-roof structures are accurately typed as `T2: Inundated/Isolated`.

### 2.3 Phase 2 Ablations
- **Alignment Sensitivity Ablation:** Train/eval Branch B with (i) Unaligned OSM footprints, (ii) Global Homography footprints, (iii) **Piecewise TPS-aligned footprints**. Quantify exact Macro-F1 lift on `T1`-`T4`.
- **Vision-Only vs. Vision-Vector Boolean Occlusion:** Evaluate flood building `T2` F1 on calm-water South/SE Asian scenes (`AIFloodSense` / `OAM`) with vs. without $r_{\text{ring}}$ and $\mathbb{I}_{\text{iso}}$.
- **Binary vs. Typology:** Demonstrate that 5-class typology preserves binary `Damaged` vs. `Undamaged` F1 while providing asset-actionable separation (`T2` vs. `T4`).

---

## Phase 3: Cross-Regional Domain Adaptation & Collapse-Aware Uncertainty Calibration (Novelty #2b)

**Goal:** Overcome US-to-South/SE Asia regional domain shift AND eliminate the "confidently wrong on collapsed buildings" failure mode (Soyhan et al., 2026).

### 3.1 Multi-Stage Cross-Regional Adaptation Protocol
1. **Stage 1 (Multi-Source Pre-Training):** Pre-train Branch A on `FloodNet` + `RescueNet` + `CRASAR-U-DROIDs`, and pre-train structural damage representations on `xBD` (global severity, including Indonesia/Nepal).
2. **Stage 2 (Few-Shot + Footprint-Guided Regional Adaptation):**
   - Soyhan et al. (2026) proved that **label-free Test-Time Adaptation (TTA) hurts both accuracy and calibration** on aerial collapse imagery, whereas **20-40 labeled patches per class** via linear probing + selective fine-tuning recovers performance.
   - Curate a **minimal regional support set** (20-40 footprint patches per typology class) from `AIFloodSense`, `OAM` (Bangladesh, Philippines, Indonesia, Nepal), and `UAVs-TEBDE` (Türkiye), capturing corrugated tin roofs, flat concrete roofs, muddy monsoon floodwater, water hyacinths, and dense narrow alleys.
   - **Footprint-Guided Consistency Regularization:** On unlabeled regional target tiles, enforce prediction consistency across image augmentations only inside high-confidence aligned vector footprints (`src_osm`/`src_google`) to adapt to local roof textures without hallucinating buildings on water/vegetation.

### 3.2 Trustworthiness & Collapse-Aware Triage Layer
1. **Epistemic Uncertainty Estimation:** Enable **MC-Dropout** ($K=5$ stochastic forward passes at inference on RoI-pooled building features, negligible cost since backbone runs once!) or a lightweight **3-head last-layer ensemble** to compute predictive entropy $H(b_i)$ and mutual information (epistemic uncertainty $u_{\text{epi}}(b_i)$).
2. **Target-Domain Temperature Scaling:** Fit temperature parameter $T^*$ on a small held-out regional calibration split (40 patches/class) minimizing Negative Log-Likelihood (NLL) over typology logits.
3. **Collapse-Aware Asymmetric Risk Triage:** Following Soyhan et al. (2026), define an operational review score:
   $$S_{\text{review}}(b_i) = \hat{p}_{\text{cal}}(T_4 \mid b_i) + \alpha \, u_{\text{epi}}(b_i) + \beta \, (1 - u_{\text{align}}(b_i))$$
   Buildings with ambiguous collapse probability or high alignment/epistemic uncertainty are flagged for immediate human verification in Tier-1 XAI before dispatching heavy USAR/excavators.

### 3.3 Phase 3 Benchmarks
- **Baselines:** (a) Zero-shot US-trained model, (b) Label-free TTA (Tent/SAR baseline, replicating Soyhan et al.'s negative control), (c) Source-domain temperature scaling, (d) **Ours (Few-Shot Footprint-Guided Adaptation + Target-Domain Temp Scaling + MC-Dropout)**.
- **Metrics:** Cross-regional Macro-F1 & mIoU (`AIFloodSense`, `OAM`, `UAVs-TEBDE`), **Expected Calibration Error (ECE)**, Brier Score, and **False-Negative Collapse Rate at fixed human review budgets (5%, 10%, 20%)**.

---

## Phase 4: Dynamic OSM Graph Pruning & Carrier-Aware Multi-Asset Optimization (Novelty #4)

**Goal:** Close the perception-to-logistics gap by translating aligned hazard masks and damage typologies into executable, multi-carrier relief schedules.

### 4.1 Dynamic Road Graph Construction & Multi-Carrier Edge Weighting
1. **Graph Extraction & Densification:** Download `OSMnx` drivable + waterway/path networks for the AOI, transform to directed MultiDiGraph, and split long edges into uniform micro-segments ($\le 15\text{ m}$) so localized rubble/flooding does not wipe out entire multi-kilometer arteries unnecessarily.
2. **Vision-to-Edge Mapping:** Intersect each aligned road micro-segment $e$ (buffered by lane width + local TPS uncertainty margin) with Branch A's `Floodwater`, `Rubble_Debris`, and `Road_Obstructed` masks to compute occlusion fraction $\rho_e^{\text{water}}$, $\rho_e^{\text{rubble}}$, and mean perception confidence $c_e$.
3. **Carrier-Specific Graph Layers (Addressing `RS-Routing` Gap):**
   Define travel time $w_{e, k}$ for each carrier type $k \in \{\text{Truck/Ambulance}, \text{RescueBoat}, \text{Excavator}, \text{CargoUAV}\}$:
   - **Truck / Ambulance:** Impassable ($w_{e} = \infty$, pruned) if $\rho_e^{\text{water}} > \theta_w$ or $\rho_e^{\text{rubble}} > \theta_r$; penalized otherwise proportional to $\rho_e$.
   - **Rescue Boat:** Traverses submerged corridors ($\rho_e^{\text{water}} > \theta_w^{\text{boat}}$) and waterways; blocked by dry rubble/intact dry roads.
   - **Excavator (Road-Clearing Asset):** Can traverse rubble-blocked edges $e \in \mathcal{E}_{\text{rubble}}$ by paying a clearing time cost $\tau_{\text{clear}}(e) \propto \text{Area}(\text{Rubble}_e)$, which **dynamically unlocks edge $e$ for Trucks/Ambulances at time $t \ge t_{\text{cleared}}(e)$**!
   - **Cargo UAV:** Graph-independent straight-line / obstacle-safe flight time for urgent medical kits to `R2`-isolated zones.

### 4.2 Typology-Matched Multi-Asset MILP + ALNS Solver
Partition the AOI into operational micro-zones $z \in \mathcal{Z}$ (e.g., 200 m hex/grid cells or neighborhood blocks) aggregating building counts $N_z(T_1), N_z(T_2), N_z(T_3), N_z(T_4)$, estimated affected footprint area, and expected trapped-risk score $W_z$.
- **Formulation (Mixed-Integer Linear Program via OR-Tools / HiGHS):**
  - **Decision Variables:** Route/flow $x_{e, v}$ for vehicle $v$ on carrier-valid edges, dispatch allocation $y_{z, a}$ of asset type $a \in \{\text{Boat}, \text{Medical/Truck}, \text{USAR/Excavator}, \text{SupplyUAV}\}$ to zone $z$, road-clearing indicator $z_e^{\text{clear}}$, and arrival time $t_{z, v}$.
  - **Objective:** Maximize weighted severity-adjusted demand served (prioritizing `T4` collapse and `T2` isolated populations) minus normalized travel time and unallocated-asset waste penalties:
    $$\max \sum_{z, a} \lambda_a \, u_{z, a}^{\text{served}} \cdot W_{z, a} - \gamma_1 \sum_{v, e} w_{e, k(v)} x_{e, v} - \gamma_2 \sum_{z} \text{UnmetSeverity}_z$$
  - **Key Constraints:**
    1. *Typology-Asset Compatibility:* Only Boats/UAVs service `T2` road-isolated demand; only USAR/Excavators service `T4` collapse demand; Medical teams require passable Truck paths (or cleared rubble edges).
    2. *Dynamic Precedence (Excavator-to-Ambulance Unlocking):* A Truck may traverse rubble edge $e$ only after an Excavator clears $e$ ($t_{\text{truck}, e} \ge t_{\text{clear}, e}$).
    3. *Fleet, Capacity & Single-Sortie Horizon:* Total fleet count, kit capacities, and max operational time window $T_{\max}$.
- **Scalability Fallback:** Use exact MILP for $\le 50$ zones / $\le 500$ edges (benchmark optimal gap = 0%), and an **Adaptive Large Neighborhood Search (ALNS)** metaheuristic (matching Dong et al., 2026) when city-scale OSM graphs exceed MILP time budgets (> 30 s).

### 4.3 Phase 4 Benchmarks & Ablations
Compare on **simulated realistic disaster scenarios** built directly from held-out `OAM` (Philippines/Bangladesh/Nepal) and `CRASAR-U-DROIDs` orthomosaics + real OSM road networks:
- **Baselines:**
  1. *Static-Road Routing + Greedy Nearest-Zone Heuristic* (standard naive baseline).
  2. *Unaligned Road Pruning* (pruning OSM edges without Phase 1 TPS alignment, demonstrating the real logistics failure caused by Manzini et al.'s 9% misaligned roads!).
  3. *Binary-Damage Allocation* (treating all damaged buildings identically instead of typology-matched `T1`-`T4` dispatch).
  4. *Single-Carrier Path-Only (`RS-Routing`-style A\*)* without multi-asset coupling.
- **Metrics:** % of high-severity (`T4` + isolated `T2`) structures reached within $T_{\max}$, median & 95th-percentile arrival time to critical zones, failed/blocked dispatch rate (routes hitting real impassable segments), asset utilization efficiency, and solver runtime.

---

## Phase 5: Coupled Two-Tier XAI & Causal Audit Trail (Novelty #3)

**Goal:** Build a verifiable, end-to-end explanation chain from pixel evidence -> alignment/uncertainty reliability -> zone priority -> MILP routing/allocation constraints.

### 5.1 Tier 1: Perception & Alignment XAI (Building & Road Level)
For every detected building $b_i$ and pruned road segment $e$:
1. **Footprint-Scoped `Grad-CAM++`:** Compute spatial attribution maps specifically for the winning typology logit ($T_1..T_4$) and road blockage class ($R_1..R_2$), overlaid *with* the aligned vector polygon boundary and Esri World Imagery reference layer (visual cross-check only, per Proposal Section 4.1).
2. **Spatial Evidence Decomposition:** Quantify % of saliency energy inside the roof polygon vs. inside the 2 m context halo (distinguishing *roof damage* from *surrounding floodwater/rubble*).
3. **Reliability & Review Banner:** Display calibrated confidence $\hat{p}_{\text{cal}}$, epistemic uncertainty $u_{\text{epi}}$, and TPS alignment residual $u_{\text{align}}$ (e.g., *"FLAGGED FOR AUDIT: Predicted T4 Collapse [0.78], High Epistemic Variance [0.19], Low Road-Anchor Density"*).

### 5.2 Tier 2: Coupled Decision & Optimization XAI (Zone & Fleet Level)
1. **Perception-Linked Zone Priority Attribution (SHAP):**
   - Compute zone urgency score using a transparent surrogate/scoring model over **explicit perception-and-graph outputs** (count of `T4` collapses, count of `T2` inundated buildings, total building footprint area from Phase 1 fusion, mean epistemic confidence, and **graph isolation index / detour factor** from Phase 4).
   - Run exact `TreeSHAP` / `KernelSHAP` so coordinators see quantitative drivers: e.g., `Zone Z3 Priority = 0.89 (+0.34 from 14 T2 buildings, +0.28 from 100% road cut-off, +0.15 from dense informal Google-OB footprints)`.
2. **Optimization Binding-Constraint & Counterfactual Audit (MILP-Native XAI):**
   - Extract **LP relaxation dual variables / shadow prices** and **bottleneck edge cuts** from the Phase 4 MILP solver.
   - Run fast **1-edge / 1-asset counterfactual probes** (e.g., re-solve with edge $e^*$ unpruned, or +1 Boat added) to automatically generate exact causal audit explanations:
     - *Route Explanation:* *"Medical Truck M1 rerouted (+11.4 min) because Edge E-412 is pruned (78% water occlusion, Tier-1 conf 0.93)."*
     - *Allocation/Withholding Explanation:* *"Zone Z5 received 0 Trucks and 2 Boats because all 3 access edges are R2-submerged; clearing Edge E-412 yields highest marginal coverage shadow price (+6.2 buildings/unit)."*
     - *Uncertainty Propagation:* Highlight any zone whose allocation flips when uncertain buildings ($u_{\text{epi}} > \tau$) are toggled between `T3` and `T4`!

---

## Phase 6: End-to-End Verification, Latency Profiling & Human XAI Evaluation

**Goal:** Prove single-sortie operational feasibility and validate that the coupled Two-Tier XAI actually improves human coordinator decisions.

### 6.1 Single-Sortie Turnaround Latency Benchmark
Profile the entire pipeline end-to-end on realistic sortie volumes (e.g., 0.5-1.5 gigapixel orthomosaic or 200-500 overlapping geotagged UAV frames, matching Manzini et al.'s 18-minute operational benchmark at Hurricanes Debby & Helene):
- Measure wall-clock breakdown: `Vector Fetch + Fusion` -> `TPS Road-Anchored Alignment` -> `Tiled Perception + MC-Dropout` -> `Vision-Vector Boolean Fusion` -> `OSMnx Graph Pruning` -> `MILP/ALNS Solve` -> `Tier 1 + Tier 2 XAI Generation`.
- **Target Gate:** Total pipeline latency $\le$ typical UAV flight/battery swap turnaround window (target `< 10 minutes` for a 500-building disaster sector on a single GPU + CPU workstation).

### 6.2 Controlled Human-in-the-Loop XAI Study
Following the empirical evaluation paradigm of **Shin et al. (2021)** and **Morrison et al. (2023)**, run a within-subjects / factorial user study ($N \ge 24$-$30$ participants: civil/GIS engineers, emergency management trainees, or domain-trained evaluators) across realistic post-earthquake and post-flood scenarios (including injected AI misclassifications and localization errors!):
- **Three Conditions:**
  1. *Baseline A:* Raw predictions + allocation table (No XAI).
  2. *Baseline B:* Perception-only XAI (`Grad-CAM++` + map, standard literature baseline).
  3. *Treatment C (Ours):* **Coupled Two-Tier XAI** (`Grad-CAM++` + TPS/epistemic flags + SHAP zone ranking + MILP binding-constraint explanations).
- **Measured Outcomes:**
  - *Error Interception Rate:* How often operators catch false-positive/false-negative collapse classifications or wrong-localization rationalizations (Morrison et al., 2023).
  - *Trust Calibration:* Agreement when AI is right vs. healthy override when AI is wrong/uncertain.
  - *Decision Speed & NASA-TLX Cognitive Workload:* Time to approve or modify a multi-asset dispatch plan.

---

## Master Novelty-to-Evidence Verification Matrix

Before drafting the final manuscript, verify every novelty claim has a dedicated experiment table and figure:

| Novelty Pillar | Target Literature Gap / Competitor | Key Ablation / Baseline Comparison | Primary Quantitative Proof Metrics |
| :--- | :--- | :--- | :--- |
| **1. Road-Anchored TPS + Multi-Source Vector Fusion** | Manzini et al. (2025, 2026) `CRASAR-U-DROIDs` | Unaligned vs. Global Homography vs. **Piecewise TPS**; OSM-only vs. **OSM+Google+MS** | Polygon IoU, Centroid RMSE, Circular Variance, Road Macro-IoU recovery, Rural Recall |
| **2. Multi-Hazard Typology + Calm-Flood Occlusion + Calibration** | Xiao et al. (2026) `Damage-TriageFormer`; Soyhan et al. (2026) | Binary vs. **`T0`-`T4` Typology**; Zero-shot vs. Label-free TTA vs. **Few-shot + Temp Scaling** | Cross-regional Macro-F1 (`AIFloodSense`, `OAM`, `UAVs-TEBDE`), ECE, Missed-Collapse Rate @ review budget |
| **3. Coupled Two-Tier Causal XAI** | Lagap et al. (2025); Hsu (2026); Morrison et al. (2023) | No XAI vs. Grad-CAM only vs. **Coupled Tier 1+2 + Constraint XAI** | Wrong-localization catch rate, Trust calibration, Operator override accuracy, NASA-TLX |
| **4. Dynamic OSM Pruning + Multi-Asset MILP/ALNS** | Dong et al. (2026) `RS-Routing`; Priya et al. (2026) | Static road vs. Unaligned road vs. Binary demand vs. **Dynamic Carrier-Aware MILP/ALNS** | % High-severity served, Blocked-route failure rate, Median response time, End-to-end latency |
