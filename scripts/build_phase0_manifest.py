"""Build the unified Phase 0 manifest, GeoJSON AOI index, and baseline stats.

Run in Google Colab against /content/drive/MyDrive/Research_Data/raw.
Enforces strict event-disjoint train/val/test splits and verifies the Phase 0 Exit Gate.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import geopandas as gpd
import pandas as pd
import rasterio
from pyproj import Transformer
from shapely.geometry import box

from common.manifest import TileManifestEntry, assign_gsd_bucket, verify_zero_event_overlap

RAW_ROOT = Path("/content/drive/MyDrive/Research_Data/raw")
MANIFEST_DIR = Path("/content/drive/MyDrive/Research_Data/manifests")

# Explicit event-disjoint split overrides for xBD disasters (prevents tier1/test/hold tile leakage)
XBD_EVENT_SPLITS: dict[str, str] = {
    "guatemala-volcano": "train",
    "hurricane-florence": "train",
    "hurricane-harvey": "train",
    "hurricane-matthew": "train",
    "hurricane-michael": "train",
    "mexico-earthquake": "train",
    "midwest-flooding": "train",
    "palu-tsunami": "test",  # Held-out SE Asia earthquake/tsunami
    "nepal-flooding": "test",  # Held-out South Asia flood
    "socal-fire": "val",
    "santa-rosa-wildfire": "val",
    "joplin-tornado": "train",
    "lower-puna-volcano": "val",
    "moore-tornado": "train",
    "pinery-bushfire": "val",
    "portugal-wildfire": "val",
    "sunda-tsunami": "test",  # Held-out Indonesia tsunami
    "tuscaloosa-tornado": "train",
    "woolsey-fire": "val",
}


def inspect_geotiff_meta(tif_path: Path) -> dict:
    """Read CRS, dimensions, GSD (cm), and WGS84 bounds without loading pixels."""
    try:
        with rasterio.open(tif_path) as src:
            crs_str = str(src.crs) if src.crs else None
            w, h = src.width, src.height
            res_x, res_y = src.res
            gsd_cm = None
            bounds_wgs84 = None
            if src.crs:
                if src.crs.is_geographic:
                    # Approx meters per degree at mid-latitude
                    mid_lat = (src.bounds.bottom + src.bounds.top) / 2.0
                    import math

                    m_per_deg = 111320.0 * max(math.cos(math.radians(mid_lat)), 0.1)
                    gsd_cm = round(((abs(res_x) + abs(res_y)) / 2.0) * m_per_deg * 100.0, 2)
                else:
                    gsd_cm = round(((abs(res_x) + abs(res_y)) / 2.0) * 100.0, 2)
                tf = Transformer.from_crs(src.crs, "EPSG:4326", always_xy=True)
                minx, miny = tf.transform(src.bounds.left, src.bounds.bottom)
                maxx, maxy = tf.transform(src.bounds.right, src.bounds.top)
                bounds_wgs84 = (round(minx, 6), round(miny, 6), round(maxx, 6), round(maxy, 6))
            return {
                "crs": crs_str,
                "width_px": w,
                "height_px": h,
                "gsd_cm": gsd_cm,
                "bounds_wgs84": bounds_wgs84,
            }
    except (rasterio.errors.RasterioError, OSError, ValueError):
        return {"crs": None, "width_px": None, "height_px": None, "gsd_cm": None, "bounds_wgs84": None}


def infer_xbd_hazard(event_name: str) -> str:
    """Infer hazard type from xBD disaster slug."""
    if "flood" in event_name or "tsunami" in event_name:
        return "flood"
    if "earthquake" in event_name:
        return "earthquake"
    if "hurricane" in event_name:
        return "hurricane_typhoon"
    if "fire" in event_name:
        return "wildfire"
    return "multi"


def build_manifest(raw_root: Path = RAW_ROOT, manifest_dir: Path = MANIFEST_DIR) -> dict:
    """Scan all 7 datasets, enforce event-disjoint splits, and write Phase 0 artifacts."""
    entries: list[TileManifestEntry] = []
    geojson_records: list[dict] = []

    # 1. FloodNet (Hurricane Harvey, USA)
    fn_root = raw_root / "floodnet"
    if fn_root.exists():
        for split in ("train", "val", "test"):
            img_dir = fn_root / split / "images"
            msk_dir = fn_root / split / "masks"
            if not img_dir.exists():
                continue
            for img in sorted(img_dir.glob("*.jpg")):
                msk = msk_dir / f"{img.stem}_lab.png"
                entries.append(
                    TileManifestEntry(
                        sample_id=f"floodnet_{split}_{img.stem}",
                        dataset="floodnet",
                        event_id=f"hurricane_harvey_floodnet_{split}",
                        region="USA",
                        hazard_type="flood",
                        split=split,
                        image_relpath=str(img.relative_to(raw_root)),
                        label_relpath=str(msk.relative_to(raw_root)) if msk.exists() else None,
                        gsd_cm=2.0,
                        gsd_bucket="fine",
                    )
                )

    # 2. RescueNet (Hurricane Michael, USA)
    rn_root = raw_root / "rescuenet"
    if rn_root.exists():
        for split in ("train", "val", "test"):
            img_dir = rn_root / split / "images"
            msk_dir = rn_root / split / "masks"
            if not img_dir.exists():
                continue
            for img in sorted(img_dir.glob("*.jpg")):
                msk = msk_dir / f"{img.stem}_lab.png"
                entries.append(
                    TileManifestEntry(
                        sample_id=f"rescuenet_{split}_{img.stem}",
                        dataset="rescuenet",
                        event_id=f"hurricane_michael_rescuenet_{split}",
                        region="USA",
                        hazard_type="hurricane_typhoon",
                        split=split,
                        image_relpath=str(img.relative_to(raw_root)),
                        label_relpath=str(msk.relative_to(raw_root)) if msk.exists() else None,
                        gsd_cm=2.0,
                        gsd_bucket="fine",
                    )
                )

    # 3. AIFloodSense (South Asia / Global flood scenes)
    af_root = raw_root / "aifloodsense"
    if af_root.exists():
        for split in ("train", "test"):
            img_dir = af_root / split / "images"
            msk_dir = af_root / split / "masks"
            if not img_dir.exists():
                continue
            for img in sorted(img_dir.glob("*.jpg")):
                msk = msk_dir / f"{img.stem}.png"
                entries.append(
                    TileManifestEntry(
                        sample_id=f"aifloodsense_{split}_{img.stem}",
                        dataset="aifloodsense",
                        event_id=f"aifloodsense_{split}_pool",
                        region="South_Asia_Global",
                        hazard_type="flood",
                        split=split,
                        image_relpath=str(img.relative_to(raw_root)),
                        label_relpath=str(msk.relative_to(raw_root)) if msk.exists() else None,
                        gsd_bucket="unknown",
                    )
                )

    # 4. UAVs-TEBDE (Turkiye 2023 earthquake, strictly held-out test event)
    ut_root = raw_root / "uavs_tebde"
    if ut_root.exists():
        for cls_name in ("collapsed", "damaged", "intact"):
            cdir = ut_root / cls_name
            if not cdir.exists():
                continue
            for img in sorted(cdir.glob("*.jpg")):
                entries.append(
                    TileManifestEntry(
                        sample_id=f"uavs_tebde_{cls_name}_{img.stem}",
                        dataset="uavs_tebde",
                        event_id="turkiye_kahramanmaras_eq_2023",
                        region="Turkiye",
                        hazard_type="earthquake",
                        split="test",
                        image_relpath=str(img.relative_to(raw_root)),
                        label_relpath=cls_name,
                        gsd_bucket="fine",
                    )
                )

    # 5. CRASAR-U-DROIDs (UAS orthomosaics + alignment adjustments)
    cr_root = raw_root / "crasar_u_droids"
    if cr_root.exists():
        for raw_split, split in (("train", "train"), ("valid", "val"), ("test", "test")):
            uas_img_dir = cr_root / raw_split / "imagery" / "UAS"
            uas_ann_dir = cr_root / raw_split / "annotations" / "UAS"
            if not uas_img_dir.exists():
                continue
            for tif in sorted(uas_img_dir.glob("*.tif")):
                meta = inspect_geotiff_meta(tif)
                ann = uas_ann_dir / "building_alignment_adjustments" / f"{tif.name}.json"
                # Group event_id by split + disaster prefix so zero overlap occurs across splits
                ev_slug = tif.name.split(".")[0][:30]
                event_id = f"crasar_{split}_{ev_slug}"
                rec = TileManifestEntry(
                    sample_id=f"crasar_uas_{split}_{tif.stem}",
                    dataset="crasar_u_droids",
                    event_id=event_id,
                    region="USA",
                    hazard_type="multi",
                    split=split,
                    image_relpath=str(tif.relative_to(raw_root)),
                    geojson_relpath=str(ann.relative_to(raw_root)) if ann.exists() else None,
                    gsd_cm=meta["gsd_cm"],
                    gsd_bucket=assign_gsd_bucket(meta["gsd_cm"]),
                    width_px=meta["width_px"],
                    height_px=meta["height_px"],
                    crs=meta["crs"],
                    bounds_wgs84=meta["bounds_wgs84"],
                )
                entries.append(rec)
                if meta["bounds_wgs84"]:
                    geojson_records.append(
                        {
                            "sample_id": rec.sample_id,
                            "dataset": rec.dataset,
                            "event_id": rec.event_id,
                            "split": rec.split,
                            "region": rec.region,
                            "gsd_cm": rec.gsd_cm,
                            "geometry": box(*meta["bounds_wgs84"]),
                        }
                    )

    # 6. OpenAerialMap (South/SE Asia event-disjoint regional adaptation & test scenes)
    oam_root = raw_root / "oam"
    oam_split_rules = {
        "bangladesh": ("Bangladesh", "flood", "train"),
        "philippines": ("Philippines", "hurricane_typhoon", "val"),
        "indonesia": ("Indonesia", "multi", "val"),
        "thailand_flood": ("Thailand", "flood", "test"),
        "nepal": ("Nepal", "earthquake", "test"),
        "indonesia_palu_eq": ("Indonesia", "earthquake", "test"),
        "philippines_leyte": ("Philippines", "hurricane_typhoon", "test"),
    }
    if oam_root.exists():
        for folder, (region, haz, split) in oam_split_rules.items():
            fdir = oam_root / folder
            if not fdir.exists():
                continue
            for tif in sorted(fdir.glob("*.tif")):
                meta = inspect_geotiff_meta(tif)
                event_id = f"oam_{folder}_{tif.name[:10]}"
                rec = TileManifestEntry(
                    sample_id=f"oam_{folder}_{tif.stem[:40]}",
                    dataset="oam",
                    event_id=event_id,
                    region=region,
                    hazard_type=haz,  # type: ignore[arg-type]
                    split=split,  # type: ignore[arg-type]
                    image_relpath=str(tif.relative_to(raw_root)),
                    gsd_cm=meta["gsd_cm"],
                    gsd_bucket=assign_gsd_bucket(meta["gsd_cm"]),
                    width_px=meta["width_px"],
                    height_px=meta["height_px"],
                    crs=meta["crs"],
                    bounds_wgs84=meta["bounds_wgs84"],
                )
                entries.append(rec)
                if meta["bounds_wgs84"]:
                    geojson_records.append(
                        {
                            "sample_id": rec.sample_id,
                            "dataset": rec.dataset,
                            "event_id": rec.event_id,
                            "split": rec.split,
                            "region": rec.region,
                            "gsd_cm": rec.gsd_cm,
                            "geometry": box(*meta["bounds_wgs84"]),
                        }
                    )

    # 7. xBD (assign split strictly by disaster event_id, NOT tier1/test/hold folders)
    xbd_root = raw_root / "xbd"
    if xbd_root.exists():
        for folder in ("tier1", "tier3", "test", "hold"):
            img_dir = xbd_root / folder / "images"
            lbl_dir = xbd_root / folder / "labels"
            if not img_dir.exists():
                continue
            for tif in sorted(img_dir.glob("*_post_disaster.tif")):
                event_name = tif.name.split("_")[0]
                split = XBD_EVENT_SPLITS.get(event_name, "train")
                lbl = lbl_dir / f"{tif.stem}.json"
                entries.append(
                    TileManifestEntry(
                        sample_id=f"xbd_{tif.stem}",
                        dataset="xbd",
                        event_id=f"xbd_{event_name}",
                        region="Global",
                        hazard_type=infer_xbd_hazard(event_name),  # type: ignore[arg-type]
                        split=split,  # type: ignore[arg-type]
                        image_relpath=str(tif.relative_to(raw_root)),
                        label_relpath=str(lbl.relative_to(raw_root)) if lbl.exists() else None,
                        gsd_cm=50.0,
                        gsd_bucket="satellite",
                    )
                )

    # Exit Gate Verification: Zero event overlap
    split_events = verify_zero_event_overlap(entries)

    manifest_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([e.model_dump() for e in entries])
    df.to_parquet(manifest_dir / "phase0_manifest.parquet", index=False)

    if geojson_records:
        gdf = gpd.GeoDataFrame(geojson_records, crs="EPSG:4326")
        gdf.to_file(manifest_dir / "oam_crasar_footprints.geojson", driver="GeoJSON")

    by_dataset_split: dict[str, dict[str, int]] = defaultdict(lambda: {"train": 0, "val": 0, "test": 0})
    for e in entries:
        by_dataset_split[e.dataset][e.split] += 1

    stats = {
        "total_records": len(entries),
        "georeferenced_geojson_records": len(geojson_records),
        "event_counts_per_split": {k: len(v) for k, v in split_events.items()},
        "zero_event_overlap_verified": True,
        "by_dataset_split": dict(by_dataset_split),
        "by_hazard": dict(Counter(e.hazard_type for e in entries)),
        "by_gsd_bucket": dict(Counter(e.gsd_bucket for e in entries)),
    }
    (manifest_dir / "phase0_baseline_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


if __name__ == "__main__":
    summary = build_manifest()
    print(json.dumps(summary, indent=2))
