"""DEV Analytics Screen (Units 1-4) built cleanly on Karnataka Data.

Organizes Units 1-4 sequentially into distinct syllabus tabs powered by:
- Unit 1 (datasets_view summary & City-Level EDA / Wilson vs Beta inference)
- Unit 2 (unit2_lab: reversible derived-copy cleaning, imputation/MLE & verified joins)
- Unit 3 (unit3_stats: univariate, correlation, pivot/crosstab & honest TSA audit)
- Unit 4 (unit4_gallery: question-first Wilke gallery with deterministic chart chooser)
"""

from __future__ import annotations

import streamlit as st

from cultureroute.unit2_lab import render_unit2_transformation_lab
from cultureroute.unit3_stats import render_unit3_statistics_screen
from cultureroute.unit4_gallery import render_unit4_visualization_gallery
from cultureroute.ui_components import render_section_banner


@st.fragment
def _render_dev_analytics_workbench() -> None:
    """Fragmented Units 2-4 + Unit 1 Summary Workbench on read-only Karnataka data."""
    t_u2, t_u3, t_u4 = st.tabs([
        "Unit 2 · Transformations & Missing Data",
        "Unit 3 · Statistics, Correlation & TSA",
        "Unit 4 · Visualization Gallery (Wilke)",
    ])

    with t_u2:
        render_unit2_transformation_lab()
    with t_u3:
        render_unit3_statistics_screen()
    with t_u4:
        render_unit4_visualization_gallery()


def render_insights_screen() -> None:
    """Render DEV Analytics Screen (Units 2-4; Unit 1 lives in Datasets)."""
    render_section_banner(
        section_key="insights",
        title_html="DEV Analytics · <em>Units 2, 3 &amp; 4</em>",
        subtitle="Reversible Unit 2 data cleaning, Unit 3 statistics & chronological TSA audit, and Unit 4 Wilke visualization gallery on karnataka_data/.",
        kicker="05 / DEV SYLLABUS WORKBENCH · KARNATAKA DATASET",
    )
    _render_dev_analytics_workbench()
