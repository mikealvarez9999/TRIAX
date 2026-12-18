"""Hierarchical multi-source building footprint fusion and deduplication (Step 1.1)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import CRS
from shapely import STRtree, make_valid
from shapely.geometry.base import BaseGeometry

SourceName = Literal["osm", "google", "ms"]

# Lower number = higher priority: attribute-rich OSM > Google OB v3 > Microsoft Footprints
SOURCE_PRIORITY: dict[SourceName, int] = {
    "osm": 0,
    "google": 1,
    "ms": 2,
}


@dataclass(frozen=True)
class FusionConfig:
    """Parameters controlling hierarchical building footprint deduplication."""

    iou_threshold: float = 0.30
    containment_threshold: float = 0.70
    google_min_confidence: float = 0.65
    min_area_m2: float = 4.0


def utm_crs_for_bounds(bounds_wgs84: tuple[float, float, float, float]) -> CRS:
    """Return the local UTM CRS (WGS84) for a (minx, miny, maxx, maxy) bounding box."""
    minx, miny, maxx, maxy = bounds_wgs84
    lon = (minx + maxx) / 2.0
    lat = (miny + maxy) / 2.0
    zone = int((lon + 180.0) // 6.0) + 1
    zone = max(1, min(60, zone))
    epsg = (32600 if lat >= 0.0 else 32700) + zone
    return CRS.from_epsg(epsg)


def _clean_polygonal_geometry(geom: BaseGeometry | None) -> BaseGeometry | None:
    """Repair invalid geometries and keep only non-empty Polygon/MultiPolygon."""
    if geom is None or geom.is_empty:
        return None
    if not geom.is_valid:
        geom = make_valid(geom)
    if geom.geom_type in {"Polygon", "MultiPolygon"}:
        return geom if not geom.is_empty else None
    if geom.geom_type == "GeometryCollection":
        polys = [g for g in geom.geoms if g.geom_type in {"Polygon", "MultiPolygon"} and not g.is_empty]
        if not polys:
            return None
        from shapely.ops import unary_union

        merged = unary_union(polys)
        return merged if merged.geom_type in {"Polygon", "MultiPolygon"} and not merged.is_empty else None
    return None


def _prepare_source_layer(
    gdf: gpd.GeoDataFrame | None,
    source: SourceName,
    target_crs: CRS,
    min_confidence: float | None = None,
) -> gpd.GeoDataFrame:
    """Filter, reproject to local UTM, repair geometries, and attach provenance metadata."""
    cols = ["geometry", "source", "priority", "confidence"]
    if gdf is None or len(gdf) == 0:
        return gpd.GeoDataFrame(columns=cols, geometry="geometry", crs=target_crs)

    work = gdf.copy()
    if work.crs is None:
        work = work.set_crs("EPSG:4326")
    if work.crs != target_crs:
        work = work.to_crs(target_crs)

    if "confidence" in work.columns:
        work["confidence"] = pd.to_numeric(work["confidence"], errors="coerce")
        if min_confidence is not None:
            work = work[work["confidence"].fillna(0.0) >= min_confidence]
    else:
        work["confidence"] = np.nan

    work["geometry"] = work.geometry.apply(_clean_polygonal_geometry)
    work = work[work.geometry.notna()].copy()
    if len(work) == 0:
        return gpd.GeoDataFrame(columns=cols, geometry="geometry", crs=target_crs)

    work["source"] = source
    work["priority"] = SOURCE_PRIORITY[source]
    return work[cols].reset_index(drop=True)


class _UnionFind:
    """Disjoint-set structure for clustering duplicate building polygons."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def fuse_building_footprints(
    osm_gdf: gpd.GeoDataFrame | None,
    google_gdf: gpd.GeoDataFrame | None,
    ms_gdf: gpd.GeoDataFrame | None,
    target_crs: CRS | None = None,
    config: FusionConfig | None = None,
) -> gpd.GeoDataFrame:
    """Merge OSM, Google Open Buildings v3, and Microsoft Footprints in local UTM.

    Two polygons are merged into the same cluster when IoU > config.iou_threshold
    or max(inter_area / area_a, inter_area / area_b) > config.containment_threshold.
    Each cluster keeps the highest-priority geometry (OSM > Google > MS) and
    records boolean provenance flags (src_osm, src_google, src_ms).
    """
    cfg = config or FusionConfig()

    # Determine UTM CRS automatically from the first non-empty layer if not provided
    if target_crs is None:
        for layer in (osm_gdf, google_gdf, ms_gdf):
            if layer is not None and len(layer) > 0:
                wgs = layer.to_crs("EPSG:4326") if layer.crs else layer.set_crs("EPSG:4326")
                minx, miny, maxx, maxy = wgs.total_bounds
                target_crs = utm_crs_for_bounds((float(minx), float(miny), float(maxx), float(maxy)))
                break
        if target_crs is None:
            target_crs = CRS.from_epsg(32646)

    prepared = [
        _prepare_source_layer(osm_gdf, "osm", target_crs),
        _prepare_source_layer(google_gdf, "google", target_crs, min_confidence=cfg.google_min_confidence),
        _prepare_source_layer(ms_gdf, "ms", target_crs),
    ]
    non_empty = [df for df in prepared if len(df) > 0]
    out_cols = ["geometry", "primary_source", "src_osm", "src_google", "src_ms", "confidence", "area_m2"]
    if not non_empty:
        return gpd.GeoDataFrame(columns=out_cols, geometry="geometry", crs=target_crs)

    combined = gpd.GeoDataFrame(pd.concat(non_empty, ignore_index=True), geometry="geometry", crs=target_crs)
    combined["area_m2"] = combined.geometry.area
    combined = combined[combined["area_m2"] >= cfg.min_area_m2].reset_index(drop=True)
    if len(combined) == 0:
        return gpd.GeoDataFrame(columns=out_cols, geometry="geometry", crs=target_crs)

    geoms = combined.geometry.to_numpy()
    areas = combined["area_m2"].to_numpy()
    tree = STRtree(geoms)
    left_idx, right_idx = tree.query(geoms, predicate="intersects")

    uf = _UnionFind(len(combined))
    for i, j in zip(left_idx, right_idx, strict=True):
        if i >= j:
            continue
        inter_area = geoms[i].intersection(geoms[j]).area
        if inter_area <= 0.0:
            continue
        union_area = areas[i] + areas[j] - inter_area
        iou = inter_area / union_area if union_area > 0.0 else 0.0
        containment = max(inter_area / areas[i], inter_area / areas[j])
        if iou > cfg.iou_threshold or containment > cfg.containment_threshold:
            uf.union(int(i), int(j))

    clusters: dict[int, list[int]] = {}
    for idx in range(len(combined)):
        root = uf.find(idx)
        clusters.setdefault(root, []).append(idx)

    sources = combined["source"].to_numpy()
    priorities = combined["priority"].to_numpy()
    confs = combined["confidence"].fillna(-1.0).to_numpy()

    merged_rows: list[dict] = []
    for member_indices in clusters.values():
        # Pick lowest priority rank (OSM=0 < Google=1 < MS=2), then higher conf, then larger area
        best_idx = min(
            member_indices,
            key=lambda k: (int(priorities[k]), -float(confs[k]), -float(areas[k])),
        )
        member_sources = {sources[k] for k in member_indices}
        conf_val = combined.iloc[best_idx]["confidence"]
        merged_rows.append(
            {
                "geometry": geoms[best_idx],
                "primary_source": str(sources[best_idx]),
                "src_osm": "osm" in member_sources,
                "src_google": "google" in member_sources,
                "src_ms": "ms" in member_sources,
                "confidence": None if pd.isna(conf_val) else float(conf_val),
                "area_m2": float(areas[best_idx]),
            }
        )

    return gpd.GeoDataFrame(merged_rows, geometry="geometry", crs=target_crs)


def compute_coverage_ablation(fused_gdf: gpd.GeoDataFrame) -> dict[str, float | int]:
    """Summarize building count and area recovery across OSM-only vs. fused layers."""
    total = len(fused_gdf)
    if total == 0:
        return {
            "total_fused": 0,
            "osm_count": 0,
            "osm_plus_google_count": 0,
            "recovered_beyond_osm": 0,
            "recovery_gain_pct": 0.0,
        }
    osm_count = int(fused_gdf["src_osm"].sum())
    osm_google = int((fused_gdf["src_osm"] | fused_gdf["src_google"]).sum())
    recovered = total - osm_count
    gain_pct = round((recovered / osm_count) * 100.0, 2) if osm_count > 0 else 100.0
    return {
        "total_fused": total,
        "osm_count": osm_count,
        "osm_plus_google_count": osm_google,
        "recovered_beyond_osm": recovered,
        "recovery_gain_pct": gain_pct,
    }
