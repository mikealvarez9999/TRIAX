"""Geospatial registration and multi-source vector fusion package (Phase 1)."""

from georeg.junctions import RoadJunction, extract_mask_junctions, extract_vector_junctions
from georeg.matcher import AnchorMatch, match_building_cluster_anchors, match_junctions
from georeg.tps_alignment import (
    WarpModel,
    fit_global_affine_warp,
    fit_global_homography_warp,
    fit_tps_warp,
    warp_geodataframe,
)
from georeg.vector_fusion import (
    FusionConfig,
    compute_coverage_ablation,
    fuse_building_footprints,
    utm_crs_for_bounds,
)

__all__ = [
    "AnchorMatch",
    "FusionConfig",
    "RoadJunction",
    "WarpModel",
    "compute_coverage_ablation",
    "extract_mask_junctions",
    "extract_vector_junctions",
    "fit_global_affine_warp",
    "fit_global_homography_warp",
    "fit_tps_warp",
    "fuse_building_footprints",
    "match_building_cluster_anchors",
    "match_junctions",
    "utm_crs_for_bounds",
    "warp_geodataframe",
]
