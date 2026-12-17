"""Smoke tests verifying Phase 0.1 modular packages and core dependencies import cleanly."""

import importlib

import pytest


@pytest.mark.parametrize(
    "package_name",
    [
        "common",
        "georeg",
        "perception",
        "calibration_xai",
        "logistics",
        "dashboard",
    ],
)
def test_project_packages_importable(package_name: str) -> None:
    """Verify each modular project package can be imported."""
    module = importlib.import_module(package_name)
    assert module is not None


@pytest.mark.parametrize(
    "dep_name",
    [
        "rasterio",
        "geopandas",
        "shapely",
        "pyproj",
        "scipy",
        "skimage",
        "cv2",
        "torch",
        "timm",
        "segmentation_models_pytorch",
        "albumentations",
        "torchmetrics",
        "shap",
        "pytorch_grad_cam",
        "netcal",
        "osmnx",
        "networkx",
        "ortools",
        "highspy",
        "streamlit",
    ],
)
def test_core_dependencies_importable(dep_name: str) -> None:
    """Verify all required Phase 0.1 scientific and optimization libraries import cleanly."""
    module = importlib.import_module(dep_name)
    assert module is not None
