"""Unit tests for Phase 1.1 hierarchical multi-source building footprint fusion."""

from pathlib import Path

import geopandas as gpd
from shapely.geometry import box

from georeg.fetchers import bbox_to_quadkeys, load_google_open_buildings_file
from georeg.vector_fusion import (
    FusionConfig,
    compute_coverage_ablation,
    fuse_building_footprints,
    utm_crs_for_bounds,
)


def test_utm_crs_for_bangladesh_and_florida() -> None:
    """Verify automatic UTM zone selection across Eastern/Western hemispheres."""
    bd_crs = utm_crs_for_bounds((90.35, 23.75, 90.45, 23.85))
    fl_crs = utm_crs_for_bounds((-85.45, 29.90, -85.35, 30.00))
    assert bd_crs.to_epsg() == 32646
    assert fl_crs.to_epsg() == 32616


def test_priority_deduplication_and_provenance() -> None:
    """Verify OSM > Google (>=0.65) > MS merge rules and provenance flags."""
    # Use local UTM (EPSG:32646) directly with meter-scale boxes
    crs = "EPSG:32646"
    # House 1: Present in OSM, Google (conf 0.90), and MS -> should keep OSM & flag all 3
    osm = gpd.GeoDataFrame({"geometry": [box(100, 100, 110, 110)]}, crs=crs)

    # House 2: Present in Google (conf 0.85) and MS -> should keep Google & flag google+ms
    # House 3: Low-confidence Google detection (0.50 < 0.65) -> should be filtered out
    google = gpd.GeoDataFrame(
        {
            "confidence": [0.90, 0.85, 0.50],
            "geometry": [box(101, 101, 111, 111), box(200, 200, 212, 210), box(400, 400, 410, 410)],
        },
        crs=crs,
    )

    # House 4: Present ONLY in MS (rural unmapped) -> should keep MS
    # Also small nested shed inside House 2 (containment > 0.70) -> should merge with House 2
    ms = gpd.GeoDataFrame(
        {
            "geometry": [
                box(100, 100, 109, 109),
                box(201, 201, 210, 209),
                box(300, 300, 310, 310),
            ]
        },
        crs=crs,
    )

    fused = fuse_building_footprints(osm, google, ms, config=FusionConfig())
    assert len(fused) == 3

    by_src = fused.set_index("primary_source")
    assert bool(by_src.loc["osm", "src_osm"]) is True
    assert bool(by_src.loc["osm", "src_google"]) is True
    assert bool(by_src.loc["osm", "src_ms"]) is True

    assert bool(by_src.loc["google", "src_osm"]) is False
    assert bool(by_src.loc["google", "src_google"]) is True
    assert bool(by_src.loc["google", "src_ms"]) is True

    assert bool(by_src.loc["ms", "src_osm"]) is False
    assert bool(by_src.loc["ms", "src_google"]) is False
    assert bool(by_src.loc["ms", "src_ms"]) is True

    stats = compute_coverage_ablation(fused)
    assert stats["total_fused"] == 3
    assert stats["osm_count"] == 1
    assert stats["recovered_beyond_osm"] == 2
    assert stats["recovery_gain_pct"] == 200.0


def test_quadkey_and_google_csv_loader(tmp_path: Path) -> None:
    """Verify Bing level-9 quadkey generation and Google Open Buildings CSV loader."""
    qks = bbox_to_quadkeys((90.35, 23.75, 90.45, 23.85), level=9)
    assert len(qks) >= 1
    assert all(len(q) == 9 for q in qks)

    csv_path = tmp_path / "google_ob_sample.csv"
    csv_path.write_text(
        'confidence,geometry\n0.82,"POLYGON ((90.39 23.79, 90.3901 23.79, 90.3901 23.7901, 90.39 23.7901, 90.39 23.79))"\n'
        '0.45,"POLYGON ((90.40 23.80, 90.4001 23.80, 90.4001 23.8001, 90.40 23.8001, 90.40 23.80))"\n',
        encoding="utf-8",
    )
    gdf = load_google_open_buildings_file(csv_path, bounds_wgs84=(90.38, 23.78, 90.41, 23.81), min_confidence=0.65)
    assert len(gdf) == 1
    assert float(gdf.iloc[0]["confidence"]) == 0.82
