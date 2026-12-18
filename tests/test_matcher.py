"""Unit tests for road-junction topology matching and outlier rejection (Step 1.2b)."""

import numpy as np

from georeg.junctions import RoadJunction
from georeg.matcher import (
    cyclic_bearing_distance_deg,
    match_building_cluster_anchors,
    match_junctions,
)


def test_cyclic_bearing_distance_handles_wraparound() -> None:
    """Verify bearing distance handles 0/360 degree wraparound cleanly."""
    d = cyclic_bearing_distance_deg((1.0, 90.0, 180.0), (359.0, 91.0, 181.0))
    assert d < 2.0


def test_match_junctions_rejects_local_outlier() -> None:
    """Verify Hungarian matching + local smoothness rejects a false outlier junction."""
    vec = [
        RoadJunction(0.0, 0.0, 4, (0.0, 90.0, 180.0, 270.0)),
        RoadJunction(50.0, 0.0, 4, (0.0, 90.0, 180.0, 270.0)),
        RoadJunction(0.0, 50.0, 4, (0.0, 90.0, 180.0, 270.0)),
        RoadJunction(50.0, 50.0, 4, (0.0, 90.0, 180.0, 270.0)),
        RoadJunction(100.0, 50.0, 3, (0.0, 90.0, 180.0)),
    ]
    # True shift is (+3.0, -2.0), except the last junction has a wild (-10.0, +10.0) outlier
    img = [
        RoadJunction(3.0, -2.0, 4, (0.0, 90.0, 180.0, 270.0)),
        RoadJunction(53.0, -2.0, 4, (0.0, 90.0, 180.0, 270.0)),
        RoadJunction(3.0, 48.0, 4, (0.0, 90.0, 180.0, 270.0)),
        RoadJunction(53.0, 48.0, 4, (0.0, 90.0, 180.0, 270.0)),
        RoadJunction(90.0, 60.0, 3, (0.0, 90.0, 180.0)),
    ]
    matches = match_junctions(
        vec,
        img,
        search_radius_m=15.0,
        neighbor_radius_m=150.0,
        max_local_deviation_m=3.0,
    )
    assert len(matches) == 4
    assert all(abs((m.img_x - m.vec_x) - 3.0) < 0.1 for m in matches)


def test_building_cluster_fallback_matching() -> None:
    """Verify rural building centroid matching recovers uniform/smooth shift."""
    vec_pts = np.array([[0.0, 0.0], [30.0, 0.0], [0.0, 30.0], [30.0, 30.0]])
    img_pts = vec_pts + np.array([2.5, 1.5])
    matches = match_building_cluster_anchors(vec_pts, img_pts, search_radius_m=10.0)
    assert len(matches) == 4
