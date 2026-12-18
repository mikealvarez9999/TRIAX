"""Unified actionable damage ontology (T0-T4, R0-R2) and source dataset mappings."""

from __future__ import annotations

from enum import IntEnum


class BuildingTypology(IntEnum):
    """Operational building damage typology for multi-asset relief dispatch."""

    IGNORE = -1
    T0_UNDAMAGED = 0
    T1_ROOF_DAMAGE = 1
    T2_INUNDATED_ISOLATED = 2
    T3_PARTIAL_COLLAPSE = 3
    T4_TOTAL_COLLAPSE = 4


class RoadTypology(IntEnum):
    """Operational road-segment passability typology."""

    IGNORE = -1
    R0_CLEAR = 0
    R1_DEGRADED = 1
    R2_BLOCKED = 2


class PixelClass(IntEnum):
    """Unified 7-class pixel semantics for Phase 2 Branch A segmentation."""

    BACKGROUND = 0
    BUILDING_ROOF_INTACT = 1
    BUILDING_ROOF_DAMAGED = 2
    RUBBLE_DEBRIS = 3
    FLOODWATER = 4
    ROAD_CLEAR = 5
    ROAD_OBSTRUCTED = 6


# Default asset compatibility per building typology (used by Phase 4 logistics)
TYPOLOGY_DISPATCH_ASSETS: dict[BuildingTypology, tuple[str, ...]] = {
    BuildingTypology.T0_UNDAMAGED: (),
    BuildingTypology.T1_ROOF_DAMAGE: ("tarp_repair_kit", "supply_uav"),
    BuildingTypology.T2_INUNDATED_ISOLATED: ("rescue_boat", "supply_uav"),
    BuildingTypology.T3_PARTIAL_COLLAPSE: ("medical_truck", "shoring_team"),
    BuildingTypology.T4_TOTAL_COLLAPSE: ("usar_excavator", "medical_truck"),
}

# xBD / xView2 JSON subtype strings -> BuildingTypology
XBD_BUILDING_MAP: dict[str, BuildingTypology] = {
    "no-damage": BuildingTypology.T0_UNDAMAGED,
    "minor-damage": BuildingTypology.T1_ROOF_DAMAGE,
    "major-damage": BuildingTypology.T3_PARTIAL_COLLAPSE,
    "destroyed": BuildingTypology.T4_TOTAL_COLLAPSE,
    "un-classified": BuildingTypology.IGNORE,
}

# CRASAR-U-DROIDs building & road labels -> unified ontology
CRASAR_BUILDING_MAP: dict[str, BuildingTypology] = {
    "no damage": BuildingTypology.T0_UNDAMAGED,
    "minor damage": BuildingTypology.T1_ROOF_DAMAGE,
    "major damage": BuildingTypology.T3_PARTIAL_COLLAPSE,
    "destroyed": BuildingTypology.T4_TOTAL_COLLAPSE,
    "un-classified": BuildingTypology.IGNORE,
}

CRASAR_ROAD_MAP: dict[str, RoadTypology] = {
    "no damage": RoadTypology.R0_CLEAR,
    "minor damage": RoadTypology.R1_DEGRADED,
    "major damage": RoadTypology.R2_BLOCKED,
    "destroyed": RoadTypology.R2_BLOCKED,
    "flooded": RoadTypology.R2_BLOCKED,
    "blocked": RoadTypology.R2_BLOCKED,
}

# UAVs-TEBDE folder classes -> BuildingTypology
UAVS_TEBDE_MAP: dict[str, BuildingTypology] = {
    "intact": BuildingTypology.T0_UNDAMAGED,
    "damaged": BuildingTypology.T3_PARTIAL_COLLAPSE,
    "collapsed": BuildingTypology.T4_TOTAL_COLLAPSE,
}

# FloodNet mask IDs -> PixelClass
# Standard FloodNet classes:
# 0: Background, 1: Building-flooded, 2: Building-non-flooded, 3: Road-flooded,
# 4: Road-non-flooded, 5: Water, 6: Tree, 7: Vehicle, 8: Pool, 9: Grass
FLOODNET_PIXEL_MAP: dict[int, PixelClass] = {
    0: PixelClass.BACKGROUND,
    1: PixelClass.BUILDING_ROOF_INTACT,  # Flooded building roof often visually intact; T2 via occlusion
    2: PixelClass.BUILDING_ROOF_INTACT,
    3: PixelClass.ROAD_OBSTRUCTED,
    4: PixelClass.ROAD_CLEAR,
    5: PixelClass.FLOODWATER,
    6: PixelClass.BACKGROUND,
    7: PixelClass.BACKGROUND,
    8: PixelClass.BACKGROUND,
    9: PixelClass.BACKGROUND,
}

# RescueNet mask IDs -> PixelClass
# Standard RescueNet classes:
# 0: Background, 1: Water, 2: Building No Damage, 3: Building Minor Damage,
# 4: Building Major Damage, 5: Building Total Destruction, 6: Vehicle,
# 7: Road-Clear, 8: Road-Blocked, 9: Tree, 10: Pool
RESCUENET_PIXEL_MAP: dict[int, PixelClass] = {
    0: PixelClass.BACKGROUND,
    1: PixelClass.FLOODWATER,
    2: PixelClass.BUILDING_ROOF_INTACT,
    3: PixelClass.BUILDING_ROOF_DAMAGED,
    4: PixelClass.BUILDING_ROOF_DAMAGED,
    5: PixelClass.RUBBLE_DEBRIS,
    6: PixelClass.BACKGROUND,
    7: PixelClass.ROAD_CLEAR,
    8: PixelClass.ROAD_OBSTRUCTED,
    9: PixelClass.BACKGROUND,
    10: PixelClass.BACKGROUND,
}


def map_xbd_label(subtype: str, hazard_type: str = "earthquake") -> BuildingTypology:
    """Map an xBD building subtype string into BuildingTypology."""
    key = subtype.strip().lower()
    if hazard_type == "flood" and key in {"minor-damage", "major-damage"}:
        return BuildingTypology.T2_INUNDATED_ISOLATED
    return XBD_BUILDING_MAP.get(key, BuildingTypology.IGNORE)
