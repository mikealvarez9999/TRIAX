"""Piecewise non-rigid Thin-Plate Spline (TPS) registration and global baselines (Step 1.2)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import cv2
import geopandas as gpd
import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree
from shapely import transform as shapely_transform

from georeg.matcher import AnchorMatch


@dataclass(frozen=True)
class WarpModel:
    """Fitted spatial coordinate mapping from vector CRS to image-aligned CRS."""

    method: str
    transform_fn: Callable[[np.ndarray], np.ndarray]
    anchor_src: np.ndarray
    anchor_dst: np.ndarray
    anchor_residuals: np.ndarray

    def transform_points(self, pts: np.ndarray) -> np.ndarray:
        """Transform an (N, 2) array of (x, y) coordinates."""
        arr = np.asarray(pts, dtype=np.float64)
        if len(arr) == 0:
            return arr
        return self.transform_fn(arr)


def _matches_to_arrays(matches: list[AnchorMatch]) -> tuple[np.ndarray, np.ndarray]:
    """Convert AnchorMatch list into (N, 2) source and destination coordinate arrays."""
    src = np.array([[m.vec_x, m.vec_y] for m in matches], dtype=np.float64)
    dst = np.array([[m.img_x, m.img_y] for m in matches], dtype=np.float64)
    return src, dst


def fit_tps_warp(matches: list[AnchorMatch], smoothing: float = 0.5) -> WarpModel:
    """Fit a regularized Thin-Plate Spline (TPS) mapping over verified anchor pairs.

    Falls back to translation/affine if fewer than 4 anchors are available.
    """
    if not matches:
        return WarpModel(
            method="identity",
            transform_fn=lambda pts: pts,
            anchor_src=np.empty((0, 2), dtype=np.float64),
            anchor_dst=np.empty((0, 2), dtype=np.float64),
            anchor_residuals=np.empty((0,), dtype=np.float64),
        )

    src, dst = _matches_to_arrays(matches)
    if len(matches) < 4:
        shift = np.median(dst - src, axis=0)
        pred = src + shift
        res = np.linalg.norm(pred - dst, axis=1)
        return WarpModel(
            method="translation_fallback",
            transform_fn=lambda pts, s=shift: pts + s,
            anchor_src=src,
            anchor_dst=dst,
            anchor_residuals=res,
        )

    rbf = RBFInterpolator(src, dst, kernel="thin_plate_spline", smoothing=smoothing)
    pred = rbf(src)
    res = np.linalg.norm(pred - dst, axis=1)
    return WarpModel(
        method="piecewise_tps",
        transform_fn=lambda pts, interp=rbf: interp(pts),
        anchor_src=src,
        anchor_dst=dst,
        anchor_residuals=res,
    )


def fit_global_affine_warp(matches: list[AnchorMatch]) -> WarpModel:
    """Fit a global 2D affine baseline (with RANSAC) for Step 1.3 comparison."""
    src, dst = _matches_to_arrays(matches)
    if len(src) < 3:
        return fit_tps_warp(matches)
    mat, _ = cv2.estimateAffine2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=5.0)
    if mat is None:
        return fit_tps_warp(matches[:2])

    def _apply(pts: np.ndarray, m: np.ndarray = mat) -> np.ndarray:
        ones = np.ones((len(pts), 1), dtype=np.float64)
        hom = np.hstack([pts, ones])
        return hom @ m.T

    res = np.linalg.norm(_apply(src) - dst, axis=1)
    return WarpModel(
        method="global_affine",
        transform_fn=_apply,
        anchor_src=src,
        anchor_dst=dst,
        anchor_residuals=res,
    )


def fit_global_homography_warp(matches: list[AnchorMatch]) -> WarpModel:
    """Fit a global projective homography baseline (with RANSAC) for Step 1.3 comparison."""
    src, dst = _matches_to_arrays(matches)
    if len(src) < 4:
        return fit_global_affine_warp(matches)
    h_mat, _ = cv2.findHomography(src, dst, method=cv2.RANSAC, ransacReprojThreshold=5.0)
    if h_mat is None:
        return fit_global_affine_warp(matches)

    def _apply(pts: np.ndarray, h: np.ndarray = h_mat) -> np.ndarray:
        ones = np.ones((len(pts), 1), dtype=np.float64)
        hom = (np.hstack([pts, ones]) @ h.T)
        w = np.where(np.abs(hom[:, 2:3]) > 1e-9, hom[:, 2:3], 1e-9)
        return hom[:, :2] / w

    res = np.linalg.norm(_apply(src) - dst, axis=1)
    return WarpModel(
        method="global_homography",
        transform_fn=_apply,
        anchor_src=src,
        anchor_dst=dst,
        anchor_residuals=res,
    )


def compute_alignment_confidence(
    query_pts: np.ndarray,
    warp_model: WarpModel,
    density_scale_m: float = 100.0,
    residual_scale_m: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-feature alignment confidence u_align in [0, 1] for Tier-1 XAI.

    Combines proximity to nearest road/building anchors with local TPS residual.
    Returns (u_align, nearest_anchor_dist_m, local_residual_m).
    """
    n = len(query_pts)
    if n == 0:
        empty = np.empty((0,), dtype=np.float64)
        return empty, empty, empty

    if len(warp_model.anchor_src) == 0:
        return (
            np.zeros(n, dtype=np.float64),
            np.full(n, np.inf, dtype=np.float64),
            np.full(n, np.inf, dtype=np.float64),
        )

    tree = cKDTree(warp_model.anchor_src)
    k = min(3, len(warp_model.anchor_src))
    dists, idxs = tree.query(query_pts, k=k)
    if k == 1:
        dists = dists[:, None]
        idxs = idxs[:, None]

    nearest_dist = dists[:, 0]
    weights = 1.0 / (dists + 1.0)
    weights /= weights.sum(axis=1, keepdims=True)
    local_res = (weights * warp_model.anchor_residuals[idxs]).sum(axis=1)

    density_score = np.exp(-nearest_dist / density_scale_m)
    residual_score = np.exp(-local_res / residual_scale_m)
    u_align = np.clip(0.5 * density_score + 0.5 * residual_score, 0.0, 1.0)
    return u_align, nearest_dist, local_res


def warp_geodataframe(gdf: gpd.GeoDataFrame, warp_model: WarpModel) -> gpd.GeoDataFrame:
    """Warp all vector geometries and attach Tier-1 XAI alignment confidence columns."""
    out = gdf.copy()
    if len(out) == 0:
        out["u_align"] = np.empty((0,), dtype=np.float64)
        out["nearest_anchor_dist_m"] = np.empty((0,), dtype=np.float64)
        out["local_tps_residual_m"] = np.empty((0,), dtype=np.float64)
        return out

    centroids = np.column_stack([out.geometry.centroid.x.to_numpy(), out.geometry.centroid.y.to_numpy()])
    u_align, nearest_d, local_r = compute_alignment_confidence(centroids, warp_model)

    out["geometry"] = out.geometry.apply(lambda g: shapely_transform(g, warp_model.transform_points))
    out["u_align"] = u_align
    out["nearest_anchor_dist_m"] = nearest_d
    out["local_tps_residual_m"] = local_r
    return out
