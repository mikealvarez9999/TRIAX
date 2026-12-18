"""Unit tests for Phase 0.3 unified ontology and leakage-free manifest validation."""

import pytest

from common.manifest import TileManifestEntry, assign_gsd_bucket, verify_zero_event_overlap
from common.ontology import (
    CRASAR_ROAD_MAP,
    FLOODNET_PIXEL_MAP,
    RESCUENET_PIXEL_MAP,
    UAVS_TEBDE_MAP,
    BuildingTypology,
    PixelClass,
    RoadTypology,
    map_xbd_label,
)


def test_ontology_mappings() -> None:
    """Verify source dataset labels map deterministically into T0-T4, R0-R2, and PixelClass."""
    assert map_xbd_label("no-damage", "earthquake") == BuildingTypology.T0_UNDAMAGED
    assert map_xbd_label("destroyed", "earthquake") == BuildingTypology.T4_TOTAL_COLLAPSE
    assert map_xbd_label("major-damage", "flood") == BuildingTypology.T2_INUNDATED_ISOLATED
    assert CRASAR_ROAD_MAP["flooded"] == RoadTypology.R2_BLOCKED
    assert UAVS_TEBDE_MAP["collapsed"] == BuildingTypology.T4_TOTAL_COLLAPSE
    assert FLOODNET_PIXEL_MAP[5] == PixelClass.FLOODWATER
    assert RESCUENET_PIXEL_MAP[8] == RoadTypology.R2_BLOCKED or RESCUENET_PIXEL_MAP[8] == PixelClass.ROAD_OBSTRUCTED


def test_gsd_bucket_assignment() -> None:
    """Verify GSD bucket boundaries."""
    assert assign_gsd_bucket(2.5) == "fine"
    assert assign_gsd_bucket(8.0) == "medium"
    assert assign_gsd_bucket(15.0) == "coarse"
    assert assign_gsd_bucket(50.0) == "satellite"
    assert assign_gsd_bucket(None) == "unknown"


def test_zero_event_overlap_passes_when_disjoint() -> None:
    """Verify disjoint events across train/val/test pass without error."""
    entries = [
        TileManifestEntry(
            sample_id="s1",
            dataset="oam",
            event_id="philippines_leyte_2017",
            region="Philippines",
            hazard_type="hurricane_typhoon",
            split="train",
            image_relpath="oam/philippines_leyte/a.tif",
        ),
        TileManifestEntry(
            sample_id="s2",
            dataset="oam",
            event_id="indonesia_palu_2018",
            region="Indonesia",
            hazard_type="earthquake",
            split="test",
            image_relpath="oam/indonesia_palu_eq/b.tif",
        ),
    ]
    res = verify_zero_event_overlap(entries)
    assert res["train"] == {"philippines_leyte_2017"}
    assert res["test"] == {"indonesia_palu_2018"}


def test_zero_event_overlap_raises_on_leakage() -> None:
    """Verify same event_id in train and test raises ValueError."""
    entries = [
        TileManifestEntry(
            sample_id="s1",
            dataset="oam",
            event_id="bangladesh_coxsbazar_2018",
            region="Bangladesh",
            hazard_type="flood",
            split="train",
            image_relpath="oam/bangladesh/a.tif",
        ),
        TileManifestEntry(
            sample_id="s2",
            dataset="oam",
            event_id="bangladesh_coxsbazar_2018",
            region="Bangladesh",
            hazard_type="flood",
            split="test",
            image_relpath="oam/bangladesh/b.tif",
        ),
    ]
    with pytest.raises(ValueError, match="Event leakage detected"):
        verify_zero_event_overlap(entries)
