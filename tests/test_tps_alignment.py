"""Unit tests for piecewise TPS warping vs. global homography under non-uniform distortion."""

import geopandas as gpd
import numpy as np
from shapely.geometry import box

from georeg.matcher import AnchorMatch
from georeg.tps_alignment import (
    fit_global_homography_warp,
    fit_tps_warp,
    warp_geodataframe,
)


def _non_uniform_distortion(pts: np.ndarray) -> np.ndarray:
    """Simulate Manzini et al. spatially varying non-uniform sUAS distortion."""
    x, y = pts[:, 0], pts[:, 1]
    dx = 4.0 * np.sin(x / 120.0) + 2.5 * np.cos(y / 150.0)
    dy = -3.5 * np.cos(x / 140.0) + 3.0 * np.sin(y / 110.0)
    return np.column_stack([x + dx, y + dy])


def test_tps_beats_global_homography_on_non_uniform_distortion() -> None:
    """Verify piecewise TPS recovers sub-meter accuracy where global homography fails."""
    # Build a 4x4 grid of road intersection anchors across 450m x 450m
    xs = np.linspace(0.0, 450.0, 4)
    ys = np.linspace(0.0, 450.0, 4)
    gx, gy = np.meshgrid(xs, ys)
    anchor_src = np.column_stack([gx.ravel(), gy.ravel()])
    anchor_dst = _non_uniform_distortion(anchor_src)

    matches = [
        AnchorMatch(float(sx), float(sy), float(dx), float(dy), 0.0)
        for (sx, sy), (dx, dy) in zip(anchor_src, anchor_dst, strict=True)
    ]

    tps_model = fit_tps_warp(matches, smoothing=0.01)
    hom_model = fit_global_homography_warp(matches)

    # Evaluate on held-out building footprints NOT at anchor locations
    b_centers = np.array([[75.0, 75.0], [225.0, 75.0], [75.0, 375.0], [375.0, 375.0], [225.0, 225.0]])
    vec_blds = gpd.GeoDataFrame(
        {"geometry": [box(cx - 5, cy - 5, cx + 5, cy + 5) for cx, cy in b_centers]},
        crs="EPSG:32646",
    )
    true_centers = _non_uniform_distortion(b_centers)

    tps_blds = warp_geodataframe(vec_blds, tps_model)
    hom_blds = warp_geodataframe(vec_blds, hom_model)

    tps_pred = np.column_stack([tps_blds.geometry.centroid.x, tps_blds.geometry.centroid.y])
    hom_pred = np.column_stack([hom_blds.geometry.centroid.x, hom_blds.geometry.centroid.y])

    tps_rmse = float(np.sqrt(np.mean(np.sum((tps_pred - true_centers) ** 2, axis=1))))
    hom_rmse = float(np.sqrt(np.mean(np.sum((hom_pred - true_centers) ** 2, axis=1))))

    assert tps_rmse < 0.5
    assert tps_rmse < hom_rmse * 0.25
    assert (tps_blds["u_align"] > 0.5).all()
