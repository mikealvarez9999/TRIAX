"""Phase 1 quantitative alignment metrics and ablation benchmark suite (Step 1.3)."""

from __future__ import annotations

import time
from collections.abc import Iterable

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry.base import BaseGeometry

from georeg.matcher import AnchorMatch
from georeg.tps_alignment import (
    WarpModel,
    fit_global_affine_warp,
    fit_global_homography_warp,
    fit_tps_warp,
    warp_geodataframe,
)


def circular_variance(displacements: np.ndarray) -> float:
    """Compute circular variance V in [0, 1] of 2D displacement vectors.

    V = 1 - ||mean(cos(theta), sin(theta))||_2, matching Manzini et al. (2025, 2026).
    """
    if len(displacements) == 0:
        return 0.0
    norms = np.linalg.norm(displacements, axis=1)
    valid = norms > 1e-9
    if not np.any(valid):
        return 0.0
    unit = displacements[valid] / norms[valid, None]
    mean_vec = unit.mean(axis=0)
    r_bar = float(np.linalg.norm(mean_vec))
    return float(np.clip(1.0 - r_bar, 0.0, 1.0))


def polygon_iou(geom_a: BaseGeometry, geom_b: BaseGeometry) -> float:
    """Compute IoU between two polygonal geometries (0.0 if disjoint/empty)."""
    if geom_a.is_empty or geom_b.is_empty:
        return 0.0
    inter = geom_a.intersection(geom_b).area
    if inter <= 0.0:
        return 0.0
    union = geom_a.area + geom_b.area - inter
    return float(inter / union) if union > 0.0 else 0.0


def evaluate_alignment(
    pred_geoms: Iterable[BaseGeometry],
    gt_geoms: Iterable[BaseGeometry],
    gsd_m: float = 0.03,
    is_road: bool = False,
    road_buffer_m: float = 4.0,
) -> dict[str, float]:
    """Compute centroid offset (m & px), RMSE, circular variance, and IoU metrics."""
    preds = list(pred_geoms)
    gts = list(gt_geoms)
    if len(preds) != len(gts):
        raise ValueError(f"Length mismatch: {len(preds)} predictions vs {len(gts)} ground truth.")
    if not preds:
        return {
            "count": 0.0,
            "mean_offset_m": 0.0,
            "p95_offset_m": 0.0,
            "rmse_m": 0.0,
            "mean_offset_px": 0.0,
            "p95_offset_px": 0.0,
            "rmse_px": 0.0,
            "mean_iou": 0.0,
            "circular_variance": 0.0,
        }

    pred_pts = np.array([[g.centroid.x, g.centroid.y] for g in preds], dtype=np.float64)
    gt_pts = np.array([[g.centroid.x, g.centroid.y] for g in gts], dtype=np.float64)
    disps = pred_pts - gt_pts
    dists = np.linalg.norm(disps, axis=1)

    ious = []
    for p, g in zip(preds, gts, strict=True):
        if is_road:
            ious.append(polygon_iou(p.buffer(road_buffer_m), g.buffer(road_buffer_m)))
        else:
            ious.append(polygon_iou(p, g))

    rmse_m = float(np.sqrt(np.mean(dists**2)))
    mean_m = float(np.mean(dists))
    p95_m = float(np.percentile(dists, 95))
    px_scale = 1.0 / max(gsd_m, 1e-6)

    return {
        "count": float(len(preds)),
        "mean_offset_m": round(mean_m, 4),
        "p95_offset_m": round(p95_m, 4),
        "rmse_m": round(rmse_m, 4),
        "mean_offset_px": round(mean_m * px_scale, 2),
        "p95_offset_px": round(p95_m * px_scale, 2),
        "rmse_px": round(rmse_m * px_scale, 2),
        "mean_iou": round(float(np.mean(ious)), 4),
        "circular_variance": round(circular_variance(disps), 4),
    }


def compare_alignment_methods(
    src_gdf: gpd.GeoDataFrame,
    gt_gdf: gpd.GeoDataFrame,
    matches: list[AnchorMatch],
    gsd_m: float = 0.03,
    is_road: bool = False,
    road_buffer_m: float = 4.0,
    tps_smoothing: float = 0.5,
) -> pd.DataFrame:
    """Benchmark Raw Unaligned, Global Affine, Global Homography, and Piecewise TPS."""
    rows: list[dict[str, float | str]] = []

    methods: list[tuple[str, WarpModel | None]] = [("raw_unaligned", None)]
    t0 = time.perf_counter()
    affine_model = fit_global_affine_warp(matches)
    t_affine = time.perf_counter() - t0
    methods.append(("global_affine", affine_model))

    t0 = time.perf_counter()
    hom_model = fit_global_homography_warp(matches)
    t_hom = time.perf_counter() - t0
    methods.append(("global_homography", hom_model))

    t0 = time.perf_counter()
    tps_model = fit_tps_warp(matches, smoothing=tps_smoothing)
    t_tps = time.perf_counter() - t0
    methods.append(("piecewise_tps", tps_model))

    fit_times = {
        "raw_unaligned": 0.0,
        "global_affine": t_affine,
        "global_homography": t_hom,
        "piecewise_tps": t_tps,
    }

    for name, model in methods:
        t0 = time.perf_counter()
        warped = src_gdf if model is None else warp_geodataframe(src_gdf, model)
        warp_time = time.perf_counter() - t0
        metrics = evaluate_alignment(
            warped.geometry,
            gt_gdf.geometry,
            gsd_m=gsd_m,
            is_road=is_road,
            road_buffer_m=road_buffer_m,
        )
        rows.append(
            {
                "method": name,
                "runtime_sec": round(fit_times[name] + warp_time, 4),
                **metrics,
            }
        )

    return pd.DataFrame(rows)
