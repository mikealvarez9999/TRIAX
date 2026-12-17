# Multi-Hazard Post-Disaster Damage Analysis & Coupled XAI Resource Allocation

End-to-end UAV-to-logistics research pipeline covering road-anchored non-rigid alignment, multi-hazard typology perception (`T0`-`T4`, `R0`-`R2`), cross-regional domain adaptation with collapse-aware uncertainty calibration, dynamic OSM graph pruning with multi-asset MILP/ALNS optimization, and coupled two-tier XAI.

## Key Documents

- [Research Proposal](docs/research_proposal.md)
- [Literature Review & Novelty Analysis](docs/literature_review_novelty.md)
- [Methodology Plan](docs/methodology_plan.md)
- [Methodology Execution Log](docs/methodology_log.md)

## Package Layout

- `src/common/`: Shared configuration, unified operational ontology (`T0`-`T4`, `R0`-`R2`), and dataset manifest schemas.
- `src/georeg/`: Multi-source vector fusion (OSM, Google Open Buildings, Microsoft Footprints) and road-anchored piecewise TPS registration.
- `src/perception/`: Multi-hazard segmentation, footprint-conditioned typology head, and vision-vector boolean flood occlusion.
- `src/calibration_xai/`: Epistemic uncertainty estimation, target-domain temperature scaling, and coupled Tier 1 + Tier 2 XAI.
- `src/logistics/`: Dynamic `OSMnx` edge pruning and carrier-aware multi-asset MILP/ALNS solver.
- `src/dashboard/`: Operator viewer with Esri World Imagery XYZ visual reference layer.

## Local CPU Setup (Workstation without GPU)

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  --index-strategy unsafe-best-match \
  -e ".[dev]"
.venv/bin/pytest
```

## Cloud GPU Setup (Colab / Kaggle / HPC)

```bash
pip install -e ".[dev]"
```
