"""Road-intersection and local bearing-descriptor extraction (Step 1.2)."""

from __future__ import annotations

from dataclasses import dataclass

import geopandas as gpd
import networkx as nx
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import LineString, MultiLineString, Point
from shapely.ops import unary_union
from skimage.morphology import skeletonize


@dataclass(frozen=True)
class RoadJunction:
    """A road intersection node with local graph-topology bearing descriptors."""

    x: float
    y: float
    degree: int
    bearings_deg: tuple[float, ...]


def _segment_bearing_deg(x0: float, y0: float, x1: float, y1: float) -> float:
    """Return bearing angle in [0, 360) degrees from (x0, y0) to (x1, y1)."""
    angle = float(np.degrees(np.arctan2(y1 - y0, x1 - x0)))
    return angle % 360.0


def _merge_close_points(pts: np.ndarray, radius: float) -> np.ndarray:
    """Merge points within radius into cluster centroids."""
    if len(pts) == 0:
        return pts
    tree = cKDTree(pts)
    visited = np.zeros(len(pts), dtype=bool)
    merged: list[np.ndarray] = []
    for i in range(len(pts)):
        if visited[i]:
            continue
        nbrs = tree.query_ball_point(pts[i], r=radius)
        visited[nbrs] = True
        merged.append(pts[nbrs].mean(axis=0))
    return np.asarray(merged, dtype=np.float64)


def extract_vector_junctions(
    roads_gdf: gpd.GeoDataFrame,
    snap_tolerance_m: float = 2.0,
    min_degree: int = 3,
) -> list[RoadJunction]:
    """Extract road junctions and sorted incident bearings from a vector road GeoDataFrame.

    Assumes roads_gdf is already in a metric CRS (e.g. local UTM).
    """
    if len(roads_gdf) == 0:
        return []

    raw_lines: list[LineString] = []
    for geom in roads_gdf.geometry:
        if geom is None or geom.is_empty:
            continue
        parts = list(geom.geoms) if isinstance(geom, MultiLineString) else [geom]
        for line in parts:
            if isinstance(line, LineString) and len(line.coords) >= 2:
                raw_lines.append(line)

    if not raw_lines:
        return []

    # Node crossing and T-touching LineStrings so shared intersections become graph vertices
    noded = unary_union(raw_lines)
    noded_lines = list(noded.geoms) if isinstance(noded, MultiLineString) else [noded]

    graph = nx.Graph()
    for line in noded_lines:
        if not isinstance(line, LineString) or len(line.coords) < 2:
            continue
        coords = np.asarray(line.coords, dtype=np.float64)[:, :2]
        for idx in range(len(coords) - 1):
            p0 = (
                round(float(coords[idx, 0]) / snap_tolerance_m) * snap_tolerance_m,
                round(float(coords[idx, 1]) / snap_tolerance_m) * snap_tolerance_m,
            )
            p1 = (
                round(float(coords[idx + 1, 0]) / snap_tolerance_m) * snap_tolerance_m,
                round(float(coords[idx + 1, 1]) / snap_tolerance_m) * snap_tolerance_m,
            )
            if p0 != p1:
                graph.add_edge(p0, p1)

    junctions: list[RoadJunction] = []
    for node in graph.nodes:
        nbrs = list(graph.neighbors(node))
        if len(nbrs) < min_degree:
            continue
        bearings = sorted(_segment_bearing_deg(node[0], node[1], nb[0], nb[1]) for nb in nbrs)
        junctions.append(
            RoadJunction(
                x=float(node[0]),
                y=float(node[1]),
                degree=len(nbrs),
                bearings_deg=tuple(bearings),
            )
        )
    return junctions


def extract_mask_junctions(
    road_mask: np.ndarray,
    affine_transform: object | None = None,
    cluster_radius_px: float = 5.0,
    probe_radius_px: float = 8.0,
    min_degree: int = 3,
) -> list[RoadJunction]:
    """Skeletonize a binary road mask and extract branch-point junctions with bearings.

    If affine_transform (rasterio.Affine) is provided, coordinates are mapped to world CRS;
    otherwise, pixel (col, row) coordinates are returned.
    """
    binary = road_mask.astype(bool)
    if not np.any(binary):
        return []

    skel = skeletonize(binary).astype(np.uint8)
    # Count 8-connected neighbors for each skeleton pixel
    padded = np.pad(skel, 1, mode="constant", constant_values=0)
    nbr_count = np.zeros_like(skel, dtype=np.uint8)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            r0, r1 = 1 + dr, 1 + dr + skel.shape[0]
            c0, c1 = 1 + dc, 1 + dc + skel.shape[1]
            nbr_count += padded[r0:r1, c0:c1]

    ys, xs = np.where((skel == 1) & (nbr_count >= min_degree))
    if len(xs) == 0:
        return []

    centers_px = _merge_close_points(np.column_stack([xs, ys]).astype(np.float64), radius=cluster_radius_px)
    skel_pts = np.column_stack(np.where(skel == 1)[::-1]).astype(np.float64)  # (x, y)
    skel_tree = cKDTree(skel_pts)

    junctions: list[RoadJunction] = []
    for cx, cy in centers_px:
        ring_idx = skel_tree.query_ball_point([cx, cy], r=probe_radius_px)
        ring_pts = skel_pts[ring_idx]
        dists = np.hypot(ring_pts[:, 0] - cx, ring_pts[:, 1] - cy)
        outer = ring_pts[(dists >= probe_radius_px * 0.5) & (dists <= probe_radius_px)]
        if len(outer) < min_degree:
            continue

        # Cluster outer-ring skeleton hits by angle to estimate distinct incident branches
        angles = np.sort(
            np.array([_segment_bearing_deg(cx, cy, px, py) for px, py in outer], dtype=np.float64)
        )
        branch_angles: list[float] = [float(angles[0])]
        for ang in angles[1:]:
            if abs(ang - branch_angles[-1]) > 25.0:
                branch_angles.append(float(ang))
        # Check wrap-around between last and first angle
        if len(branch_angles) > 1 and (360.0 - branch_angles[-1] + branch_angles[0]) < 25.0:
            branch_angles.pop()

        if len(branch_angles) < min_degree:
            continue

        wx, wy = (cx, cy)
        if affine_transform is not None:
            wx, wy = affine_transform @ (cx, cy)
            # Note: image y increases downward, world y increases upward -> recompute world bearings
            world_bearings = sorted(
                _segment_bearing_deg(
                    wx,
                    wy,
                    *(affine_transform @ (cx + np.cos(np.radians(a)), cy + np.sin(np.radians(a)))),
                )
                for a in branch_angles
            )
            branch_angles = world_bearings

        junctions.append(
            RoadJunction(
                x=float(wx),
                y=float(wy),
                degree=len(branch_angles),
                bearings_deg=tuple(sorted(branch_angles)),
            )
        )
    return junctions


def junctions_to_geodataframe(junctions: list[RoadJunction], crs: str | object) -> gpd.GeoDataFrame:
    """Convert a list of RoadJunction objects into a GeoDataFrame."""
    if not junctions:
        return gpd.GeoDataFrame(
            columns=["x", "y", "degree", "bearings_deg", "geometry"],
            geometry="geometry",
            crs=crs,
        )
    return gpd.GeoDataFrame(
        [
            {
                "x": j.x,
                "y": j.y,
                "degree": j.degree,
                "bearings_deg": j.bearings_deg,
                "geometry": Point(j.x, j.y),
            }
            for j in junctions
        ],
        geometry="geometry",
        crs=crs,
    )
