"""Minimal Streamlit viewer skeleton with Esri World Imagery XYZ reference layer."""

import streamlit as st

from dashboard import ESRI_WORLD_IMAGERY_XYZ


def main() -> None:
    """Render initial Phase 0 dashboard placeholder."""
    st.set_page_config(
        page_title="Multi-Hazard UAV Damage & Logistics XAI",
        layout="wide",
    )
    st.title("Multi-Hazard Post-Disaster UAV Damage & Coupled XAI Dashboard")
    st.info(
        "Phase 0 repository skeleton initialized. "
        f"Reference basemap (visual cross-check only): {ESRI_WORLD_IMAGERY_XYZ}"
    )


if __name__ == "__main__":
    main()
