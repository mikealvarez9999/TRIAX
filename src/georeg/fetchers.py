"""AOI vector fetchers for OSM, Microsoft Global ML Footprints, and Google Open Buildings v3."""

from __future__ import annotations

import json
import math
from pathlib import Path

import geopandas as gpd
import osmnx as ox
import pandas as pd
from osmnx._errors import InsufficientResponseError
from shapely import wkt
from shapely.geometry import box, shape

MS_LINKS_URL = "https://minedbuildings.z5.web.core.windows.net/global-buildings/dataset-links.csv"
GOOGLE_OB_TILES_URL = "https://openbuildings-public-dot-gweb-research.uw.r.appspot.com/public/tiles.geojson"


def fetch_osm_vectors(
    bounds_wgs84: tuple[float, float, float, float],
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Fetch OSM building polygons and road centerlines for a WGS84 bbox (minx, miny, maxx, maxy)."""
    buildings = _fetch_osm_tag(bounds_wgs84, {"building": True}, geom_types={"Polygon", "MultiPolygon"})
    roads = _fetch_osm_tag(
        bounds_wgs84,
        {"highway": True},
        geom_types={"LineString", "MultiLineString"},
    )
    return buildings, roads


def _fetch_osm_tag(
    bounds_wgs84: tuple[float, float, float, float],
    tags: dict[str, bool],
    geom_types: set[str],
) -> gpd.GeoDataFrame:
    """Query OSMnx features_from_bbox and return an empty GeoDataFrame if no features exist."""
    try:
        gdf = ox.features_from_bbox(bbox=bounds_wgs84, tags=tags)
    except InsufficientResponseError:
        return gpd.GeoDataFrame(columns=["geometry"], geometry="geometry", crs="EPSG:4326")

    if len(gdf) == 0:
        return gpd.GeoDataFrame(columns=["geometry"], geometry="geometry", crs="EPSG:4326")

    gdf = gdf[gdf.geometry.geom_type.isin(geom_types)].copy()
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    return gdf.reset_index(drop=True)


def _lat_lon_to_tile(lat: float, lon: float, level: int = 9) -> tuple[int, int]:
    """Convert WGS84 lat/lon to Bing Maps slippy tile (x, y) at zoom level."""
    lat = max(-85.05112878, min(85.05112878, lat))
    sin_lat = math.sin(math.radians(lat))
    n = 1 << level
    x = int(max(0, min(n - 1, ((lon + 180.0) / 360.0) * n)))
    y = int(max(0, min(n - 1, (0.5 - math.log((1.0 + sin_lat) / (1.0 - sin_lat)) / (4.0 * math.pi)) * n)))
    return x, y


def _tile_to_quadkey(x: int, y: int, level: int = 9) -> str:
    """Encode Bing Maps tile (x, y) into a quadkey string."""
    digits: list[str] = []
    for i in range(level, 0, -1):
        digit = 0
        mask = 1 << (i - 1)
        if x & mask:
            digit += 1
        if y & mask:
            digit += 2
        digits.append(str(digit))
    return "".join(digits)


def bbox_to_quadkeys(bounds_wgs84: tuple[float, float, float, float], level: int = 9) -> list[str]:
    """Return all level-9 Bing quadkeys intersecting a WGS84 bounding box."""
    minx, miny, maxx, maxy = bounds_wgs84
    x0, y1 = _lat_lon_to_tile(miny, minx, level)
    x1, y0 = _lat_lon_to_tile(maxy, maxx, level)
    qks: list[str] = []
    for x in range(min(x0, x1), max(x0, x1) + 1):
        for y in range(min(y0, y1), max(y0, y1) + 1):
            qks.append(_tile_to_quadkey(x, y, level))
    return qks


def fetch_microsoft_footprints(
    bounds_wgs84: tuple[float, float, float, float],
    links_csv_path: Path | None = None,
) -> gpd.GeoDataFrame:
    """Fetch Microsoft Global ML Building Footprints intersecting bounds_wgs84."""
    links_source: str | Path = links_csv_path if (links_csv_path and links_csv_path.exists()) else MS_LINKS_URL
    links_df = pd.read_csv(links_source, dtype={"QuadKey": str})
    qks = set(bbox_to_quadkeys(bounds_wgs84, level=9))
    matched = links_df[links_df["QuadKey"].isin(qks)]
    if len(matched) == 0:
        return gpd.GeoDataFrame(columns=["geometry"], geometry="geometry", crs="EPSG:4326")

    aoi_box = box(*bounds_wgs84)
    geoms = []
    for url in matched["Url"].unique():
        tile_df = pd.read_json(url, lines=True)
        for feat in tile_df.get("geometry", []):
            geom = shape(feat) if isinstance(feat, dict) else shape(json.loads(feat))
            if geom.intersects(aoi_box):
                geoms.append(geom)

    return gpd.GeoDataFrame({"geometry": geoms}, geometry="geometry", crs="EPSG:4326")


def load_google_open_buildings_file(
    path: Path,
    bounds_wgs84: tuple[float, float, float, float] | None = None,
    min_confidence: float = 0.65,
) -> gpd.GeoDataFrame:
    """Load Google Open Buildings v3 from a cached Parquet, GeoJSON, or CSV(.gz) file."""
    suffix = "".join(path.suffixes).lower()
    if suffix.endswith(".parquet"):
        gdf = gpd.read_parquet(path)
    elif suffix.endswith((".geojson", ".json", ".gpkg")):
        gdf = gpd.read_file(path)
    else:
        df = pd.read_csv(path)
        geom_col = "geometry" if "geometry" in df.columns else "wkt"
        df["geometry"] = df[geom_col].apply(wkt.loads)
        gdf = gpd.GeoDataFrame(df, geometry="geometry", crs="EPSG:4326")

    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    if "confidence" in gdf.columns:
        gdf = gdf[pd.to_numeric(gdf["confidence"], errors="coerce").fillna(0.0) >= min_confidence].copy()
    if bounds_wgs84 is not None and len(gdf) > 0:
        gdf = gdf[gdf.intersects(box(*bounds_wgs84))].copy()
    return gdf.reset_index(drop=True)


def fetch_google_open_buildings(
    bounds_wgs84: tuple[float, float, float, float],
    min_confidence: float = 0.65,
    tiles_geojson_path: Path | None = None,
    chunksize: int = 250_000,
) -> gpd.GeoDataFrame:
    """Fetch Google Open Buildings v3 (no-auth) via public S2 level-4 CSV.gz tiles.

    Streams matching S2 tiles in chunks and filters by lat/lon bounds + confidence
    to keep memory usage low.
    """
    tiles_src: str | Path = (
        tiles_geojson_path if (tiles_geojson_path and tiles_geojson_path.exists()) else GOOGLE_OB_TILES_URL
    )
    tiles_gdf = gpd.read_file(tiles_src)
    aoi_box = box(*bounds_wgs84)
    matched = tiles_gdf[tiles_gdf.intersects(aoi_box)]
    if len(matched) == 0:
        return gpd.GeoDataFrame(columns=["confidence", "geometry"], geometry="geometry", crs="EPSG:4326")

    minx, miny, maxx, maxy = bounds_wgs84
    parts: list[pd.DataFrame] = []
    for tile_url in matched["tile_url"].dropna().unique():
        for chunk in pd.read_csv(tile_url, compression="gzip", chunksize=chunksize):
            if "latitude" in chunk.columns and "longitude" in chunk.columns:
                mask = (
                    (chunk["longitude"] >= minx - 0.01)
                    & (chunk["longitude"] <= maxx + 0.01)
                    & (chunk["latitude"] >= miny - 0.01)
                    & (chunk["latitude"] <= maxy + 0.01)
                )
                chunk = chunk[mask]
            if len(chunk) == 0:
                continue
            if "confidence" in chunk.columns:
                chunk = chunk[pd.to_numeric(chunk["confidence"], errors="coerce").fillna(0.0) >= min_confidence]
            if len(chunk) > 0:
                parts.append(chunk)

    if not parts:
        return gpd.GeoDataFrame(columns=["confidence", "geometry"], geometry="geometry", crs="EPSG:4326")

    df = pd.concat(parts, ignore_index=True)
    geom_col = "geometry" if "geometry" in df.columns else "wkt"
    df["geometry"] = df[geom_col].apply(wkt.loads)
    gdf = gpd.GeoDataFrame(df[["confidence", "geometry"]], geometry="geometry", crs="EPSG:4326")
    gdf = gdf[gdf.intersects(aoi_box)].reset_index(drop=True)
    return gdf
