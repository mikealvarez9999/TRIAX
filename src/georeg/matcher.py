"""Graph-topology and local-smoothness junction matching (Step 1.2)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from georeg.junctions import RoadJunction

INF_COST = 1e9


@dataclass(frozen=True)
class AnchorMatch:
    """Verified correspondence between a vector map coordinate and an image coordinate."""

    vec_x: float
    vec_y: float
    img_x: float
    img_y: float
    cost: float


def _angle_diff_deg(a: float, b: float) -> float:
    """Smallest unsigned angular difference in [0, 180] degrees."""
    diff = abs(a - b) % 360.0
    return min(diff, 360.0 - diff)


def cyclic_bearing_distance_deg(bearings_a: tuple[float, ...], bearings_b: tuple[float, ...]) -> float:
    """Compute mean minimum-angle mismatch between two bearing tuples."""
    if not bearings_a or not bearings_b:
        return 180.0
    smaller, larger = (bearings_a, bearings_b) if len(bearings_a) <= len(bearings_b) else (bearings_b, bearings_a)
    cost_mat = np.zeros((len(smaller), len(larger)), dtype=np.float64)
    for i, ba in enumerate(smaller):
        for j, bb in enumerate(larger):
            cost_mat[i, j] = _angle_diff_deg(ba, bb)
    row_ind, col_ind = linear_sum_assignment(cost_mat)
    return float(cost_mat[row_ind, col_ind].mean())


def _filter_locally_consistent(
    candidates: list[AnchorMatch],
    neighbor_radius_m: float = 150.0,
    max_local_deviation_m: float = 4.0,
) -> list[AnchorMatch]:
    """Reject outlier matches whose displacement vector violates local neighborhood smoothness."""
    if len(candidates) <= 2:
        return candidates

    vec_pts = np.array([[c.vec_x, c.vec_y] for c in candidates], dtype=np.float64)
    disps = np.array([[c.img_x - c.vec_x, c.img_y - c.vec_y] for c in candidates], dtype=np.float64)
    tree = cKDTree(vec_pts)

    kept: list[AnchorMatch] = []
    for idx, cand in enumerate(candidates):
        nbrs = [n for n in tree.query_ball_point(vec_pts[idx], r=neighbor_radius_m) if n != idx]
        if len(nbrs) >= 2:
            local_med = np.median(disps[nbrs], axis=0)
            dev = float(np.linalg.norm(disps[idx] - local_med))
        else:
            # Global robust median fallback if neighborhood is sparse
            global_med = np.median(disps, axis=0)
            dev = float(np.linalg.norm(disps[idx] - global_med))
        if dev <= max_local_deviation_m:
            kept.append(cand)
    return kept


def match_junctions(
    vec_junctions: list[RoadJunction],
    img_junctions: list[RoadJunction],
    search_radius_m: float = 15.0,
    max_bearing_diff_deg: float = 30.0,
    neighbor_radius_m: float = 150.0,
    max_local_deviation_m: float = 4.0,
) -> list[AnchorMatch]:
    """Match vector road junctions to image road junctions via Hungarian + local smoothness."""
    if not vec_junctions or not img_junctions:
        return []

    n_v, n_i = len(vec_junctions), len(img_junctions)
    cost = np.full((n_v, n_i), INF_COST, dtype=np.float64)

    for vi, vj in enumerate(vec_junctions):
        for ii, ij in enumerate(img_junctions):
            dist = float(np.hypot(ij.x - vj.x, ij.y - vj.y))
            if dist > search_radius_m:
                continue
            b_diff = cyclic_bearing_distance_deg(vj.bearings_deg, ij.bearings_deg)
            if b_diff > max_bearing_diff_deg:
                continue
            deg_pen = 2.0 * abs(vj.degree - ij.degree)
            cost[vi, ii] = dist + 0.25 * b_diff + deg_pen

    row_ind, col_ind = linear_sum_assignment(cost)
    candidates: list[AnchorMatch] = []
    for vi, ii in zip(row_ind, col_ind, strict=True):
        c_val = float(cost[vi, ii])
        if c_val >= INF_COST * 0.5:
            continue
        vj, ij = vec_junctions[vi], img_junctions[ii]
        candidates.append(
            AnchorMatch(
                vec_x=vj.x,
                vec_y=vj.y,
                img_x=ij.x,
                img_y=ij.y,
                cost=c_val,
            )
        )

    return _filter_locally_consistent(
        candidates,
        neighbor_radius_m=neighbor_radius_m,
        max_local_deviation_m=max_local_deviation_m,
    )


def match_building_cluster_anchors(
    vec_centroids: np.ndarray,
    img_centroids: np.ndarray,
    search_radius_m: float = 15.0,
    neighbor_radius_m: float = 150.0,
    max_local_deviation_m: float = 4.0,
) -> list[AnchorMatch]:
    """Rural fallback: match building centroids when road intersections are sparse (< 4)."""
    if len(vec_centroids) == 0 or len(img_centroids) == 0:
        return []

    diff = vec_centroids[:, None, :] - img_centroids[None, :, :]
    dists = np.hypot(diff[..., 0], diff[..., 1])
    cost = np.where(dists <= search_radius_m, dists, INF_COST)

    row_ind, col_ind = linear_sum_assignment(cost)
    candidates: list[AnchorMatch] = []
    for vi, ii in zip(row_ind, col_ind, strict=True):
        c_val = float(cost[vi, ii])
        if c_val >= INF_COST * 0.5:
            continue
        candidates.append(
            AnchorMatch(
                vec_x=float(vec_centroids[vi, 0]),
                vec_y=float(vec_centroids[vi, 1]),
                img_x=float(img_centroids[ii, 0]),
                img_y=float(img_centroids[ii, 1]),
                cost=c_val,
            )
        )

    return _filter_locally_consistent(
        candidates,
        neighbor_radius_m=neighbor_radius_m,
        max_local_deviation_m=max_local_deviation_m,
    )
