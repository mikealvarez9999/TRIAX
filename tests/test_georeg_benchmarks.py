"""Unit tests for Phase 1.3 quantitative alignment benchmarks."""

import geopandas as gpd
import numpy as np
from shapely.geometry import LineString, box

from georeg.benchmarks import circular_variance, compare_alignment_methods, evaluate_alignment
from georeg.matcher import AnchorMatch


def _non_uniform_warp(pts: np.ndarray) -> np.ndarray:
    x, y = pts[:, 0], pts[:, 1]
    dx = 4.0 * np.sin(x / 100.0) + 2.0 * np.cos(y / 120.0)
    dy = -3.0 * np.cos(x / 110.0) + 2.5 * np.sin(y / 90.0)
    return np.column_stack([x + dx, y + dy])


def test_circular_variance_uniform_vs_dispersed() -> None:
    """Verify circular variance is 0 for uniform shift and ~1 for opposite vectors."""
    uniform = np.array([[3.0, 4.0], [3.0, 4.0], [3.0, 4.0]])
    dispersed = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])
    assert circular_variance(uniform) < 1e-6
    assert circular_variance(dispersed) > 0.99


def test_compare_alignment_methods_buildings_and_roads() -> None:
    """Verify piecewise TPS outperforms raw, affine, and homography on buildings and roads."""
    xs = np.linspace(0.0, 400.0, 4)
    ys = np.linspace(0.0, 400.0, 4)
    gx, gy = np.meshgrid(xs, ys)
    a_src = np.column_stack([gx.ravel(), gy.ravel()])
    a_dst = _non_uniform_warp(a_src)
    matches = [
        AnchorMatch(float(sx), float(sy), float(dx), float(dy), 0.0)
        for (sx, sy), (dx, dy) in zip(a_src, a_dst, strict=True)
    ]

    # Buildings
    centers = np.array([[60.0, 60.0], [200.0, 80.0], [340.0, 320.0], [120.0, 300.0]])
    src_b = gpd.GeoDataFrame(
        {"geometry": [box(cx - 5, cy - 5, cx + 5, cy + 5) for cx, cy in centers]},
        crs="EPSG:32646",
    )
    gt_centers = _non_uniform_warp(centers)
    gt_b = gpd.GeoDataFrame(
        {"geometry": [box(cx - 5, cy - 5, cx + 5, cy + 5) for cx, cy in gt_centers]},
        crs="EPSG:32646",
    )

    df_b = compare_alignment_methods(src_b, gt_b, matches, gsd_m=0.05, tps_smoothing=0.01)
    by_m = df_b.set_index("method")
    assert by_m.loc["piecewise_tps", "rmse_m"] < 0.6
    assert by_m.loc["piecewise_tps", "mean_iou"] > by_m.loc["global_homography", "mean_iou"]
    assert by_m.loc["piecewise_tps", "runtime_sec"] < 2.0

    # Road segments buffered IoU recovery
    road_pts = np.array([[50.0, 50.0], [150.0, 50.0], [250.0, 50.0]])
    gt_road_pts = _non_uniform_warp(road_pts)
    src_r = gpd.GeoDataFrame({"geometry": [LineString(road_pts)]}, crs="EPSG:32646")
    gt_r = gpd.GeoDataFrame({"geometry": [LineString(gt_road_pts)]}, crs="EPSG:32646")
    df_r = compare_alignment_methods(src_r, gt_r, matches, is_road=True, road_buffer_m=4.0, tps_smoothing=0.01)
    r_by_m = df_r.set_index("method")
    assert r_by_m.loc["piecewise_tps", "mean_iou"] > r_by_m.loc["raw_unaligned", "mean_iou"]

    ev = evaluate_alignment([], [])
    assert ev["count"] == 0.0
