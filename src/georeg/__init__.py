"""Geospatial registration and multi-source vector fusion package (Phase 1)."""

from georeg.vector_fusion import (
    FusionConfig,
    compute_coverage_ablation,
    fuse_building_footprints,
    utm_crs_for_bounds,
)

__all__ = [
    "FusionConfig",
    "compute_coverage_ablation",
    "fuse_building_footprints",
    "utm_crs_for_bounds",
]
