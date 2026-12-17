"""Colab dataset downloader, extractor, and cleanup script for Google Drive.

Run inside Google Colab after mounting Google Drive:
    from google.colab import drive
    drive.mount('/content/drive')
    !python colab_download_datasets.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DRIVE_RAW_ROOT = Path("/content/drive/MyDrive/Research_Data/raw")
LOCAL_TMP_ROOT = Path("/content/_dl_tmp")

# Toggle datasets on/off as needed
DOWNLOAD_FLAGS = {
    "aifloodsense": True,
    "uavs_tebde": True,
    "crasar_u_droids": True,
    "floodnet": True,
    "rescuenet": True,
    "oam": True,
    "xbd": True,
}

# OpenAerialMap curation limits (keeps initial pull focused on UAV disaster orthomosaics)
OAM_MAX_PER_COUNTRY = 5
OAM_MAX_GSD_METERS = 0.15

# Paste fresh signed URLs from https://xview2.org/download-links right before running.
# You can use either the GeoTIFF multi-part set OR the Challenge tar.gz set.
XBD_MODE = "geotiff"  # "geotiff" or "challenge"

XBD_GEOTIFF_PARTS: dict[str, tuple[str, str]] = {
    # filename: (signed_url, expected_sha1)
    "xview2_geotiff.tgz.part-aa": ("", "881ed94d1060c91e64c8eae438dfce492a21d9a9"),
    "xview2_geotiff.tgz.part-ab": ("", "4064dddc9aa05f786a3a6f70dd4ca86d79dd9e3a"),
    "xview2_geotiff.tgz.part-ac": ("", "0cfdf761e6f77ac5c423d9fb0927c3f8f8ac43da"),
    "xview2_geotiff.tgz.part-ad": ("", "44a39a7c4a80d386fb71ced95caee040126bb405"),
    "xview2_geotiff.tgz.part-ae": ("", "7fb96fac1d009b6a213d4efef2fbf5f1a475a554"),
    "xview2_geotiff.tgz.part-af": ("", "2ccbd04c4b2e27f8d948de734f661ec0c9d81152"),
}
XBD_GEOTRANSFORMS: tuple[str, str, str] = (
    "xview_geotransforms.json.tgz",
    "",
    "0b3bda08084ac102d8b540261ebbba0094203a2f",
)

XBD_CHALLENGE_TARS: dict[str, tuple[str, str]] = {
    "train_images_labels_targets.tar.gz": ("", "b37a4ef4ee9c909e2b19d046e49d42ee3965714b"),
    "tier3.tar.gz": ("", "5bf6aaf8a71980b633fb4661776a99a200891de5"),
    "test_images_labels_targets.tar.gz": ("", "86ed3dba2f8d16ceceb75d451005054fefa9616f"),
    "hold_images_labels_targets.tar.gz": ("", "fe7f162f0895bfaff134cab3abc23872f38d17da"),
}

USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def run_cmd(cmd: list[str]) -> None:
    """Run a subprocess command and raise on failure."""
    print(f"[CMD] {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def download_file(url: str, dst: Path, resume: bool = True) -> Path:
    """Download a file via curl with redirects, retries, and optional resume."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "curl",
        "-fL",
        "--retry",
        "5",
        "--retry-delay",
        "5",
        "-A",
        USER_AGENT,
        "-o",
        str(dst),
    ]
    if resume and dst.exists():
        cmd.extend(["-C", "-"])
    cmd.append(url)
    run_cmd(cmd)
    return dst


def verify_sha1(path: Path, expected_sha1: str) -> bool:
    """Verify SHA1 checksum of a downloaded file."""
    if not expected_sha1:
        return True
    h = hashlib.sha1()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    actual = h.hexdigest().lower()
    ok = actual == expected_sha1.lower()
    print(f"[SHA1] {path.name}: {'OK' if ok else f'MISMATCH ({actual} != {expected_sha1})'}")
    return ok


def unzip_and_delete(zip_path: Path, extract_dir: Path) -> None:
    """Extract a zip archive cleanly and delete the zip file afterward."""
    extract_dir.mkdir(parents=True, exist_ok=True)
    print(f"[UNZIP] {zip_path} -> {extract_dir}")
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
    except zipfile.BadZipFile:
        # Fallback to system unzip for huge (>4GB) Zip64 edge cases
        run_cmd(["unzip", "-q", "-o", str(zip_path), "-d", str(extract_dir)])
    zip_path.unlink()
    print(f"[CLEANUP] Deleted {zip_path.name}")


def untar_and_delete(tar_path: Path, extract_dir: Path) -> None:
    """Extract a .tgz or .tar.gz archive and delete the archive afterward."""
    extract_dir.mkdir(parents=True, exist_ok=True)
    print(f"[UNTAR] {tar_path} -> {extract_dir}")
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(extract_dir)
    tar_path.unlink()
    print(f"[CLEANUP] Deleted {tar_path.name}")


def is_url_alive(url: str) -> bool:
    """Return True if a signed URL responds with 200/206 on a 1-byte range request."""
    if not url.strip():
        return False
    req = urllib.request.Request(url.strip(), headers={"User-Agent": USER_AGENT, "Range": "bytes=0-0"})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.status in (200, 206)
    except (urllib.error.URLError, TimeoutError, ValueError) as exc:
        print(f"[CHECK] URL check failed: {exc}")
        return False


# ---------------------------------------------------------------------------
# Dataset Downloaders
# ---------------------------------------------------------------------------
def download_aifloodsense(raw_root: Path) -> None:
    """Download and unzip AIFloodSense (~57 MB)."""
    out_dir = raw_root / "aifloodsense"
    zip_path = LOCAL_TMP_ROOT / "aifloodsense.zip"
    url = "https://www.kaggle.com/api/v1/datasets/download/cpanag/aifloodsense"
    download_file(url, zip_path, resume=False)
    unzip_and_delete(zip_path, out_dir)


def download_uavs_tebde(raw_root: Path) -> None:
    """Download and unzip UAVs-TEBDE from Mendeley (~477 MB)."""
    out_dir = raw_root / "uavs_tebde"
    zip_path = LOCAL_TMP_ROOT / "uavs_tebde.zip"
    url = "https://data.mendeley.com/public-api/zip/5m349hfvkb/download/1"
    download_file(url, zip_path, resume=True)
    unzip_and_delete(zip_path, out_dir)
    # Extract any nested zip files shipped inside Mendeley bundle
    for inner_zip in list(out_dir.rglob("*.zip")):
        target = inner_zip.parent / inner_zip.stem
        unzip_and_delete(inner_zip, target)


def download_crasar_u_droids(raw_root: Path) -> None:
    """Download CRASAR-U-DROIDs directly from Hugging Face."""
    out_dir = raw_root / "crasar_u_droids"
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        run_cmd(["pip", "install", "-q", "huggingface_hub"])
        from huggingface_hub import snapshot_download

    print(f"[HF] Downloading CRASAR/CRASAR-U-DROIDs -> {out_dir}")
    snapshot_download(
        repo_id="CRASAR/CRASAR-U-DROIDs",
        repo_type="dataset",
        local_dir=str(out_dir),
    )


def download_floodnet(raw_root: Path) -> None:
    """Download and unzip FloodNet from Dropbox (~13.06 GB)."""
    out_dir = raw_root / "floodnet"
    zip_path = LOCAL_TMP_ROOT / "floodnet.zip"
    url = (
        "https://www.dropbox.com/scl/fo/k33qdif15ns2qv2jdxvhx/ANGaa8iPRhvlrvcKXjnmNRc"
        "?rlkey=ao2493wzl1cltonowjdbrnp7f&e=3&st=nnes8aw7&dl=1"
    )
    download_file(url, zip_path, resume=False)
    unzip_and_delete(zip_path, out_dir)


def download_rescuenet(raw_root: Path) -> None:
    """Download and unzip RescueNet via official Figshare Collection API (~23.5 GB total)."""
    out_dir = raw_root / "rescuenet"
    out_dir.mkdir(parents=True, exist_ok=True)
    collection_url = "https://api.figshare.com/v2/collections/6647354/articles"
    req = urllib.request.Request(collection_url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as r:
        articles = json.loads(r.read().decode("utf-8"))

    for art in articles:
        art_url = f"https://api.figshare.com/v2/articles/{art['id']}"
        with urllib.request.urlopen(
            urllib.request.Request(art_url, headers={"User-Agent": USER_AGENT}),
            timeout=30,
        ) as r2:
            detail = json.loads(r2.read().decode("utf-8"))

        for f in detail.get("files", []):
            fname = f["name"]
            dl_url = f["download_url"]
            if fname.endswith(".zip"):
                tmp_zip = LOCAL_TMP_ROOT / fname
                download_file(dl_url, tmp_zip, resume=True)
                unzip_and_delete(tmp_zip, out_dir / Path(fname).stem)
            else:
                download_file(dl_url, out_dir / fname, resume=True)


def download_oam(raw_root: Path) -> None:
    """Query OpenAerialMap API for South/SE Asia UAV disaster orthomosaics and download curated GeoTIFFs."""
    oam_dir = raw_root / "oam"
    oam_dir.mkdir(parents=True, exist_ok=True)

    regions = {
        "bangladesh": "88.0,20.5,92.7,26.6",
        "philippines": "116.9,4.6,126.6,20.8",
        "indonesia": "95.0,-11.0,141.0,6.0",
        "nepal": "80.0,26.3,88.2,30.4",
        "myanmar": "92.2,9.7,101.2,28.5",
    }
    include_kw = [
        "flood",
        "typhoon",
        "cyclone",
        "quake",
        "earthquake",
        "disaster",
        "hotosm",
        "humanitarian openstreetmap",
        "red cross",
        "tsunami",
        "landslide",
        "camp",
        "iom",
        "haiyan",
        "palu",
    ]
    exclude_kw = ["dsm", "dtm", "dem", "hillshade", "planet", "maxar", "vantor"]

    catalog_rows: list[dict[str, str]] = []
    for country, bbox in regions.items():
        selected: list[dict[str, str]] = []
        for page in range(1, 15):
            url = f"https://api.openaerialmap.org/meta?bbox={bbox}&limit=100&page={page}"
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=30) as r:
                results = json.loads(r.read().decode("utf-8")).get("results", [])
            if not results:
                break
            for item in results:
                title = item.get("title") or ""
                provider = item.get("provider") or ""
                gsd = item.get("gsd")
                tif_url = item.get("uuid") or ""
                text = f"{title} {provider}".lower()
                if not tif_url.endswith(".tif"):
                    continue
                if gsd is None or float(gsd) > OAM_MAX_GSD_METERS:
                    continue
                if any(ex in text for ex in exclude_kw):
                    continue
                is_disaster = any(kw in text for kw in include_kw) or bool(
                    re.search(r"\bhot\b", text)
                )
                if is_disaster:
                    row_id = str(item.get("_id") or hashlib.md5(tif_url.encode()).hexdigest()[:8])
                    row = {
                        "country": country,
                        "id": row_id,
                        "title": title,
                        "provider": provider,
                        "gsd_m": str(gsd),
                        "acquisition_end": str(item.get("acquisition_end", ""))[:10],
                        "file_size_bytes": str(item.get("file_size", "")),
                        "tif_url": tif_url,
                    }
                    catalog_rows.append(row)
                    selected.append(row)

        # Deduplicate by URL and download up to OAM_MAX_PER_COUNTRY
        seen_urls: set[str] = set()
        downloaded = 0
        country_dir = oam_dir / country
        for row in selected:
            if row["tif_url"] in seen_urls:
                continue
            seen_urls.add(row["tif_url"])
            safe_title = "".join(c if c.isalnum() or c in "-_" else "_" for c in row["title"])[:60]
            date_tag = row["acquisition_end"] or "unknown_date"
            out_tif = country_dir / f"{date_tag}_{safe_title}_{row['id'][:8]}.tif"
            if not out_tif.exists():
                download_file(row["tif_url"], out_tif, resume=True)
            downloaded += 1
            if downloaded >= OAM_MAX_PER_COUNTRY:
                break

    catalog_csv = oam_dir / "oam_uav_catalog.csv"
    if catalog_rows:
        with catalog_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(catalog_rows[0].keys()))
            writer.writeheader()
            writer.writerows(catalog_rows)
        print(f"[OAM] Saved catalog ({len(catalog_rows)} UAV rows) -> {catalog_csv}")


def download_xbd(raw_root: Path) -> None:
    """Download, verify SHA1, extract, and clean up xBD / xView2 using fresh signed URLs."""
    out_dir = raw_root / "xbd"
    xbd_tmp = out_dir / "_archives"  # Stage in Drive tmp if Colab VM disk is <120 GB

    if XBD_MODE == "geotiff":
        sample_url = next(iter(XBD_GEOTIFF_PARTS.values()))[0]
        if not is_url_alive(sample_url):
            print("[SKIP xBD] Signed URLs are empty or expired. Paste fresh URLs from xview2.org.")
            return
        xbd_tmp.mkdir(parents=True, exist_ok=True)
        part_paths: list[Path] = []
        for fname, (url, sha1) in XBD_GEOTIFF_PARTS.items():
            part_path = xbd_tmp / fname
            download_file(url, part_path, resume=True)
            if not verify_sha1(part_path, sha1):
                raise RuntimeError(f"SHA1 mismatch on {fname}")
            part_paths.append(part_path)

        combined_tgz = xbd_tmp / "xview2_geotiff.tgz"
        print(f"[MERGE] Combining {len(part_paths)} parts -> {combined_tgz}")
        with combined_tgz.open("wb") as wfd:
            for p in part_paths:
                with p.open("rb") as rfd:
                    shutil.copyfileobj(rfd, wfd, length=16 * 1024 * 1024)
                p.unlink()
        if not verify_sha1(combined_tgz, "6eae3baddf86796c15638682a6432e3e6223cb39"):
            raise RuntimeError("SHA1 mismatch on combined xview2_geotiff.tgz")
        untar_and_delete(combined_tgz, out_dir / "geotiff")

        gt_name, gt_url, gt_sha1 = XBD_GEOTRANSFORMS
        if is_url_alive(gt_url):
            gt_tgz = xbd_tmp / gt_name
            download_file(gt_url, gt_tgz, resume=False)
            if verify_sha1(gt_tgz, gt_sha1):
                untar_and_delete(gt_tgz, out_dir / "geotransforms")
        if xbd_tmp.exists():
            shutil.rmtree(xbd_tmp, ignore_errors=True)
    else:
        for fname, (url, sha1) in XBD_CHALLENGE_TARS.items():
            if not is_url_alive(url):
                print(f"[SKIP xBD {fname}] URL empty or expired.")
                continue
            tar_path = LOCAL_TMP_ROOT / fname
            download_file(url, tar_path, resume=True)
            if not verify_sha1(tar_path, sha1):
                raise RuntimeError(f"SHA1 mismatch on {fname}")
            untar_and_delete(tar_path, out_dir / fname.replace(".tar.gz", ""))


def main() -> None:
    """Run selected dataset downloads into Google Drive."""
    if not Path("/content/drive/MyDrive").exists():
        raise RuntimeError(
            "Google Drive is not mounted at /content/drive/MyDrive. "
            "Run drive.mount('/content/drive') first in Colab."
        )

    DRIVE_RAW_ROOT.mkdir(parents=True, exist_ok=True)
    LOCAL_TMP_ROOT.mkdir(parents=True, exist_ok=True)

    tasks = [
        ("aifloodsense", download_aifloodsense),
        ("uavs_tebde", download_uavs_tebde),
        ("crasar_u_droids", download_crasar_u_droids),
        ("floodnet", download_floodnet),
        ("rescuenet", download_rescuenet),
        ("oam", download_oam),
        ("xbd", download_xbd),
    ]
    for key, fn in tasks:
        if DOWNLOAD_FLAGS.get(key, False):
            print(f"\n=== Starting {key} ===")
            fn(DRIVE_RAW_ROOT)
            print(f"=== Finished {key} ===")

    print(f"\nAll enabled downloads complete under: {DRIVE_RAW_ROOT}")
    os.system(f"ls -lh {DRIVE_RAW_ROOT}")


if __name__ == "__main__":
    main()
