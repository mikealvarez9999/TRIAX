"""Dataset manifest schema and strict event-disjoint split validation."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

SplitName = Literal["train", "val", "test"]
HazardType = Literal["flood", "earthquake", "hurricane_typhoon", "wildfire", "multi"]


class TileManifestEntry(BaseModel):
    """Single indexed imagery/tile record in the unified Phase 0 manifest."""

    sample_id: str
    dataset: str
    event_id: str = Field(..., description="Unique disaster event identifier for disjoint splits.")
    region: str = Field(..., description="Geographic country or state/province.")
    hazard_type: HazardType
    split: SplitName
    image_relpath: str
    label_relpath: str | None = None
    geojson_relpath: str | None = None
    gsd_cm: float | None = Field(default=None, gt=0.0)
    gsd_bucket: Literal["fine", "medium", "coarse", "satellite", "unknown"] = "unknown"
    width_px: int | None = Field(default=None, gt=0)
    height_px: int | None = Field(default=None, gt=0)
    crs: str | None = None
    bounds_wgs84: tuple[float, float, float, float] | None = None


def assign_gsd_bucket(gsd_cm: float | None) -> Literal["fine", "medium", "coarse", "satellite", "unknown"]:
    """Assign explicit GSD bucket matching Phase 0.2 multi-GSD evaluation."""
    if gsd_cm is None:
        return "unknown"
    if gsd_cm <= 5.0:
        return "fine"
    if gsd_cm <= 10.0:
        return "medium"
    if gsd_cm <= 25.0:
        return "coarse"
    return "satellite"


def verify_zero_event_overlap(entries: list[TileManifestEntry]) -> dict[str, set[str]]:
    """Verify no event_id appears in more than one split; raise ValueError on leakage."""
    split_events: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for entry in entries:
        split_events[entry.split].add(entry.event_id)

    overlaps: list[tuple[str, str, set[str]]] = []
    pairs = [("train", "val"), ("train", "test"), ("val", "test")]
    for s1, s2 in pairs:
        inter = split_events[s1] & split_events[s2]
        if inter:
            overlaps.append((s1, s2, inter))

    if overlaps:
        details = "; ".join(f"{s1}<->{s2}: {sorted(ev)}" for s1, s2, ev in overlaps)
        raise ValueError(f"Event leakage detected across splits: {details}")
    return split_events
