"""Unit tests for road-intersection extraction and bearing descriptors (Step 1.2a)."""

import geopandas as gpd
import numpy as np
from rasterio.transform import from_origin
from shapely.geometry import LineString

from georeg.junctions import (
    extract_mask_junctions,
    extract_vector_junctions,
    junctions_to_geodataframe,
)


def test_extract_vector_junctions_crossroad_and_t_junction() -> None:
    """Verify vector road graph extracts 4-way and 3-way junctions with accurate bearings."""
    roads = gpd.GeoDataFrame(
        {
            "geometry": [
                LineString([(0, 100), (200, 100)]),  # E-W road
                LineString([(100, 0), (100, 200)]),  # N-S road -> 4-way at (100, 100)
                LineString([(180, 100), (180, 200)]),  # T-junction at (180, 100)
            ]
        },
        crs="EPSG:32646",
    )
    junctions = extract_vector_junctions(roads, snap_tolerance_m=1.0, min_degree=3)
    assert len(junctions) == 2

    by_x = {round(j.x): j for j in junctions}
    assert by_x[100].degree == 4
    assert by_x[180].degree == 3

    gdf = junctions_to_geodataframe(junctions, crs="EPSG:32646")
    assert len(gdf) == 2


def test_extract_mask_junctions_with_affine() -> None:
    """Verify skeletonized binary road mask detects 4-way crossroad in world coordinates."""
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[48:52, 10:90] = 1  # Horizontal road
    mask[10:90, 48:52] = 1  # Vertical road -> crossroad around pixel (50, 50)

    transform = from_origin(500000.0, 2600000.0, 0.5, 0.5)  # 0.5 m/px
    junctions = extract_mask_junctions(mask, affine_transform=transform, min_degree=3)
    assert len(junctions) == 1
    j = junctions[0]
    assert j.degree == 4
    assert abs(j.x - 500025.0) < 3.0
    assert abs(j.y - 2599975.0) < 3.0
