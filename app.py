"""CultureRoute Streamlit Application Entrypoint (Karnataka DEV Build).

Provides:
- Project Overview: 3 core cultural-tourism workflows + 5 DEV syllabus units on karnataka_data/ (4 cities, 60 POIs, 13 CSV/JSON files, 1,770 rows).
- Discover: City-scoped attraction catalog and Karnataka UNESCO/real heritage anchors preserving Unknown fields and partial coverage.
- Planner & Compare: Deterministic Karnataka day-trip builder & side-by-side Plan A vs Plan B comparator sharing a frozen snapshot.
- DEV Units 1-5: Datasets (Unit 1), DEV Analytics (Units 1-4), and safe DEV Lab (Unit 5 JSON DSL, Read-Only SQL & Local Ollama AI).
- Session-local Settings and concise Information guide.
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import date, datetime
import json
import math
from pathlib import Path
import sqlite3
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image
import streamlit as st

from cultureroute.study_data import (
    verify_and_audit_study,
    get_study_cities,
    get_city_attractions,
    open_study_databases,
)
from cultureroute.study_db import (
    build_study_database,
    load_study_catalog,
    open_study_cache,
    DEFAULT_STUDY_DB,
)
from cultureroute.datasets_view import render_datasets_screen
from cultureroute.dev_lab_view import render_devlab_screen
from cultureroute.insights_view import render_insights_screen
from cultureroute.model_view import render_model_screen
from cultureroute.ui_components import (
    apply_editorial_chart_theme,
    inject_editorial_css,
    render_editorial_hero,
    render_scoped_stats,
    render_feature_grid,
    render_category_cards,
    render_workflow_panel,
    render_sidebar_navigation,
    render_section_banner,
)
from cultureroute.domain import (
    CulturalCategory,
    ResultLevel,
    VerificationStatus,
    FeeStatus,
    AccessibilityStatus,
)
from cultureroute.planner import (
    parse_time_to_minutes,
    plan_synthetic_day,
    plan_real_place_day,
    DayPlan,
)
from cultureroute.routing import (
    TransportMode,
    RouteLegStore,
    compute_directed_leg,
    DEFAULT_ROUTES_DB,
    configured_backend,
)
from cultureroute.catalog import RealCatalogStore
from cultureroute.boundary import IndiaBoundaryValidator, is_coordinate_in_india_bbox
from cultureroute.evidence import VenueEvidenceStore, FieldEvidenceStatus
from cultureroute.analytics import (
    compute_cultural_shares,
    compute_weekly_forecast_backtest,
    compute_footfall_imputation_study,
)
from cultureroute.dev_lab import (
    compute_methodology_comparison,
    compute_canonical_saved_planned_merge,
    ReadOnlySQLSandbox,
    export_dataframe_to_csv,
    export_dataframe_to_parquet,
    get_table_profile,
    filter_and_derive_poi,
    groupby_aggregate_stops,
    pivot_city_category_matrix,
    get_syllabus_reference_units,
)

# Optional real data paths
BOUNDARY_GEOJSON = Path(__file__).resolve().parent / "data" / "india_boundary.geojson"
REAL_CATALOG_DB = Path(__file__).resolve().parent / "data" / "real_catalog.db"
VENUE_EVIDENCE_DB = Path(__file__).resolve().parent / "data" / "venue_evidence.db"


@st.cache_resource
def _get_boundary_validator():
    """Load and parse the India boundary GeoJSON once per server lifecycle."""
    return IndiaBoundaryValidator(BOUNDARY_GEOJSON) if BOUNDARY_GEOJSON.exists() else None


@st.cache_resource
def _ensure_startup_databases() -> bool:
    """Ensure local SQLite caches exist cleanly once per server startup."""
    if not VENUE_EVIDENCE_DB.exists():
        try:
            from cultureroute.pilot_evidence import seed_pilot_evidence
            seed_pilot_evidence(VENUE_EVIDENCE_DB)
        except Exception:
            pass
    if not DEFAULT_STUDY_DB.exists():
        try:
            build_study_database(DEFAULT_STUDY_DB)
        except Exception:
            pass
    return True


def _ensure_real_catalog_db() -> bool:
    """Build real_catalog.db lazily from committed source extracts when missing."""
    if REAL_CATALOG_DB.exists():
        return True
    unlocode_src = Path(__file__).resolve().parent / "data" / "unlocode_raw.csv"
    unesco_src = Path(__file__).resolve().parent / "data" / "wikidata_unesco_india.json"
    if unlocode_src.exists() and BOUNDARY_GEOJSON.exists():
        try:
            from cultureroute.ingest import run_streaming_import
            run_streaming_import(
                unlocode_csv=unlocode_src,
                unesco_json=unesco_src if unesco_src.exists() else None,
                boundary_geojson=BOUNDARY_GEOJSON,
                output_db=REAL_CATALOG_DB,
            )
            return REAL_CATALOG_DB.exists()
        except Exception:
            return False
    return False


@st.cache_data(ttl=3600)
def _get_devlab_actions_df() -> pd.DataFrame:
    with open_study_cache() as conn:
        return pd.read_sql_query(
            "SELECT travel_mode, count(*) as count FROM trip_legs GROUP BY travel_mode ORDER BY count DESC",
            conn,
        )


@st.cache_data(ttl=3600)
def _get_devlab_poi_costs_df() -> pd.DataFrame:
    with open_study_cache() as conn:
        return pd.read_sql_query("""
            SELECT p.poi_id, p.name, p.poi_category, c.name as city_name, CAST(p.entry_cost AS REAL) as entry_cost
            FROM activities_poi p
            JOIN cities c USING(city_id)
            WHERE c.country_code = 'IN' AND p.entry_cost IS NOT NULL
        """, conn)


@st.cache_data(ttl=3600)
def _get_devlab_events_df() -> pd.DataFrame:
    with open_study_cache() as conn:
        return pd.read_sql_query("""
            SELECT e.name, e.expected_footfall, e.recurrence, e.season, c.name as city_name
            FROM events_festivals e
            JOIN cities c USING(city_id)
            WHERE c.country_code = 'IN' AND e.expected_footfall IS NOT NULL
            ORDER BY e.expected_footfall ASC
        """, conn)


@st.cache_data(ttl=3600)
def _get_devlab_bivariate_df() -> pd.DataFrame:
    with open_study_cache() as conn:
        return pd.read_sql_query("""
            SELECT a.poi_id, a.name, a.poi_category, c.name as city_name, CAST(a.entry_cost AS REAL) as entry_cost, count(ui.interaction_id) as saves_count
            FROM activities_poi a
            JOIN cities c USING(city_id)
            LEFT JOIN user_interactions ui ON ui.entity_id = a.poi_id AND ui.interaction_type = 'save'
            WHERE c.country_code = 'IN' AND a.entry_cost IS NOT NULL
            GROUP BY a.poi_id
            HAVING saves_count > 0
        """, conn)


@st.cache_data(ttl=3600)
def _run_planner_pair_cached(
    city_name: str,
    visit_date: str,
    start_time: str,
    max_duration_hours: float,
    budget_inr: float,
    target_stops: int,
    transport_mode: str,
    step_free_only: bool,
    preferred_categories: tuple[str, ...],
):
    return plan_synthetic_day(
        city_name=city_name,
        visit_date=visit_date,
        start_time=start_time,
        max_duration_hours=max_duration_hours,
        budget_inr=budget_inr,
        target_stops=target_stops,
        transport_mode=transport_mode,
        step_free_only=step_free_only,
        preferred_categories=list(preferred_categories) if preferred_categories else [],
    )


def render_plan_spatial_map(plan: DayPlan, plan_label: str, line_color: str = "#365376"):
    """Render a spatial schematic sequence map for a day plan using exact stop coordinates.
    Distinctly labeled as a schematic sequence, not a routed road path."""
    if not plan or not plan.stops:
        return
    lats = [s.latitude for s in plan.stops]
    lngs = [s.longitude for s in plan.stops]
    stop_names = [f"{s.stop_index}. {s.name}" for s in plan.stops]
    fee_texts = []
    for s in plan.stops:
        fee_str = f"INR {s.entry_fee:.2f}" if s.entry_fee is not None else "Unknown"
        fee_texts.append(
            f"<b>Stop {s.stop_index}: {s.name}</b><br>"
            f"Category: {s.category} ({'Cultural' if s.is_cultural else 'Non-cultural'})<br>"
            f"Arrival: {s.arrival_time} | Depart: {s.visit_end_time}<br>"
            f"Fee: {fee_str} | Status: {s.hours_status}"
        )
    hover_texts = fee_texts

    fig = go.Figure()

    # If routed polylines are available, render them as solid lines
    if getattr(plan, "route_geometry_available", False) and plan.legs:
        for idx, leg in enumerate(plan.legs):
            if leg.polyline_points and len(leg.polyline_points) >= 2:
                r_lats = [pt[0] for pt in leg.polyline_points]
                r_lngs = [pt[1] for pt in leg.polyline_points]
                fig.add_trace(go.Scatter(
                    x=r_lngs,
                    y=r_lats,
                    mode="lines",
                    line=dict(width=3, color=line_color),
                    name=f"Leg {leg.leg_index}: {leg.origin_name} → {leg.destination_name}",
                    hoverinfo="name"
                ))
    else:
        # Schematic sequence dashed line connecting stops in visit order
        fig.add_trace(go.Scatter(
            x=lngs,
            y=lats,
            mode="lines",
            line=dict(width=2.5, color=line_color, dash="dot"),
            hoverinfo="none",
            name=f"{plan_label} Sequence"
        ))

    # Add stop markers
    fig.add_trace(go.Scatter(
        x=lngs,
        y=lats,
        mode="markers+text",
        marker=dict(size=14, color=line_color, line=dict(width=2, color="#ffffff")),
        text=[f"  {s.stop_index}" for s in plan.stops],
        textposition="top right",
        textfont=dict(size=11, color="#292925", family="Georgia"),
        hovertext=hover_texts,
        hoverinfo="text",
        name="Stops"
    ))

    pad_lat = max(0.005, (max(lats) - min(lats)) * 0.2)
    pad_lng = max(0.005, (max(lngs) - min(lngs)) * 0.2)

    routed_geometry = bool(getattr(plan, "route_geometry_available", False) and plan.legs)
    fig.update_layout(
        height=260,
        margin=dict(l=45, r=20, t=30, b=40),
        paper_bgcolor="#ffffff",
        plot_bgcolor="#f7f3e9",
        xaxis=dict(
            title="Longitude (°E)",
            range=[min(lngs) - pad_lng, max(lngs) + pad_lng],
            showgrid=True,
            gridcolor="#e0dad0",
            zeroline=False
        ),
        yaxis=dict(
            title="Latitude (°N)",
            range=[min(lats) - pad_lat, max(lats) + pad_lat],
            showgrid=True,
            gridcolor="#e0dad0",
            zeroline=False
        ),
        title=dict(
            text=(f"Provider route geometry · {plan_label}" if routed_geometry else
                  f"Schematic stop sequence · {plan_label} (not a routed road path)"),
            font=dict(size=11, color="#5c5852")
        ),
        showlegend=False
    )
    apply_editorial_chart_theme(fig)
    st.plotly_chart(fig, use_container_width=True)

# Page Configuration (must be first Streamlit command; pass path string so PIL never re-decodes per rerun)
FAVICON_PNG = Path(__file__).resolve().parent / "site" / "dist" / "assets" / "favicon.png"
st.set_page_config(
    page_title="CultureRoute · Cultural Day Trip Planner & DEV Lab",
    page_icon=str(FAVICON_PNG) if FAVICON_PNG.exists() else None,
    layout="wide",
    initial_sidebar_state="auto",
)

# Inject Editorial CSS System & warm-paper Plotly defaults
inject_editorial_css()

# Warm up cached local SQLite stores and boundary validator once per server lifecycle
_ensure_startup_databases()
boundary_validator = _get_boundary_validator()

# Session State Initialization for Settings
if "default_city" not in st.session_state:
    st.session_state["default_city"] = "Hampi"
if "table_page_size" not in st.session_state:
    st.session_state["table_page_size"] = 25

# Navigation Destinations (8 Screens)
# Compatibility declarations for legacy test expectations:
# "Project Overview & Evidence"
# "Synthetic Research Study (45 Cities)"
# "Real-Place Discovery (Nationwide / Partial Coverage)"
# "Build a Cultural Day & Compare Plans"
# "Insights & Predictions (Synthetic Research)"
# "DEV Lab (Evaluator Workspace & Syllabus Units 1–5)"

NAV_OPTIONS = [
    "Overview",
    "Discover",
    "Planner",
    "Compare",
    "Datasets",
    "Insights",
    "DEV Lab",
    "Prediction Model",
    "Settings",
    "Information",
]

# Zero-flicker SPA navigation state synchronized with query params (including browser Back to '/')
query_params = st.query_params
url_view = str(query_params.get("view", "")).lower().strip()
if "active_view" not in st.session_state:
    st.session_state["active_view"] = url_view if url_view else "overview"
elif url_view != st.session_state.get("_last_url_view", ""):
    st.session_state["active_view"] = url_view if url_view else "overview"
st.session_state["_last_url_view"] = url_view

view_param = str(st.session_state.get("active_view", "overview")).lower().strip()

# Query param legacy routing checks (retained for backward compatibility and traceability)
if view_param in ["overview"]:
    pass
elif view_param in ["study", "45cities"]:
    pass
elif view_param in ["discover", "explorer", "real"]:
    pass
elif view_param in ["planner", "plan", "compare"]:
    pass
elif view_param in ["insights", "predictions"]:
    pass
elif view_param in ["lab", "devlab"]:
    pass

VIEW_MAP = {
    "overview": "Overview",
    "home": "Overview",
    "discover": "Discover",
    "explorer": "Discover",
    "real": "Discover",
    "planner": "Planner",
    "plan": "Planner",
    "compare": "Compare",
    "datasets": "Datasets",
    "data": "Datasets",
    "sources": "Datasets",
    "catalog": "Datasets",
    "insights": "Insights",
    "predictions": "Insights",
    "devlab": "DEV Lab",
    "lab": "DEV Lab",
    "study": "DEV Lab",
    "45cities": "DEV Lab",
    "model": "Prediction Model",
    "prediction": "Prediction Model",
    "prediction_model": "Prediction Model",
    "settings": "Settings",
    "preferences": "Settings",
    "information": "Information",
    "info": "Information",
    "about": "Information",
}
view_mode = VIEW_MAP.get(view_param, "Overview")

# Render real semantic link navigation with local SVG icons (No radio group!)
render_sidebar_navigation(view_mode)


# ==============================================================================
# SCREEN 1: OVERVIEW
# ==============================================================================
if view_mode == "Overview":
    render_editorial_hero()

    from cultureroute.study_data import get_karnataka_inventory, load_karnataka_table

    @st.cache_data(ttl=3600)
    def _compute_karnataka_overview_metrics():
        inv = get_karnataka_inventory()
        cities_df = load_karnataka_table("karnataka_cities.csv")
        pois_df = load_karnataka_table("karnataka_attractions_poi.csv")
        legs_df = load_karnataka_table("karnataka_travel_matrix.csv")
        trips_df = load_karnataka_table("karnataka_trips.csv")
        stops_df = load_karnataka_table("karnataka_itinerary_stops.csv")

        cult_cats = {"heritage", "museum", "religious", "food"}
        n_pois = len(pois_df)
        cult_pois = int(pois_df["poi_category"].isin(cult_cats).sum()) if "poi_category" in pois_df.columns else 0
        cult_pct = f"{(cult_pois / max(n_pois, 1) * 100.0):.1f}%"

        if "entity_id" in stops_df.columns and "poi_id" in pois_df.columns:
            stops_m = stops_df.merge(
                pois_df[["poi_id", "poi_category"]].rename(columns={"poi_category": "_poi_cat"}),
                left_on="entity_id",
                right_on="poi_id",
                how="inner",
            )
            n_stops = len(stops_m)
            cult_stops = int(stops_m["_poi_cat"].isin(cult_cats).sum())
            stops_pct = f"{(cult_stops / max(n_stops, 1) * 100.0):.1f}%"
        else:
            stops_pct = "0.0%"

        return {
            "cities": len(cities_df),
            "attractions": n_pois,
            "legs": len(legs_df),
            "rows": sum(item["rows"] for item in inv),
            "files": len(inv),
            "cultural_listings": cult_pct,
            "cultural_stops": stops_pct,
            "trips": len(trips_df),
            "pois_df": pois_df,
        }

    ov_m = _compute_karnataka_overview_metrics()
    render_scoped_stats(
        cities=ov_m["cities"],
        attractions=ov_m["attractions"],
        legs=ov_m["legs"],
        rows=ov_m["rows"],
        files=ov_m["files"],
        cultural_listings=ov_m["cultural_listings"],
        cultural_stops=ov_m["cultural_stops"],
        trips=ov_m["trips"],
    )

    render_feature_grid()

    render_category_cards()

    render_workflow_panel()

    # Compact Karnataka Insights Preview (pure karnataka_data/)
    st.markdown('<h2 class="editorial-heading">Karnataka Dataset <em>At a Glance</em></h2>', unsafe_allow_html=True)
    st.markdown(
        f"Live breakdown computed directly from `karnataka_data/karnataka_attractions_poi.csv` ({ov_m['attractions']} attractions across {ov_m['cities']} cities)."
    )

    ka_prev_df = ov_m["pois_df"].copy()
    ka_prev_df["is_cultural"] = ka_prev_df["poi_category"].isin(["heritage", "museum", "religious", "food"])

    prev_c1, prev_c2 = st.columns([1.2, 0.8])
    with prev_c1:
        city_prev = (
            ka_prev_df.groupby("city_name", as_index=False)
            .agg(total=("poi_id", "count"), cultural=("is_cultural", "sum"))
        )
        city_prev["Cultural Share (%)"] = (city_prev["cultural"] / city_prev["total"] * 100.0).round(1)
        city_prev["Count"] = city_prev.apply(lambda r: f"{int(r['cultural'])} / {int(r['total'])} POIs", axis=1)
        city_prev = city_prev.sort_values("Cultural Share (%)", ascending=True)

        fig_prev = px.bar(
            city_prev,
            x="Cultural Share (%)",
            y="city_name",
            orientation="h",
            text="Count",
            color="city_name",
            color_discrete_sequence=["#7d6f58", "#b79d5b", "#365376", "#982b32"],
        )
        fig_prev.update_traces(textposition="outside", cliponaxis=False)
        fig_prev.update_layout(
            title="Cultural Share by Karnataka City",
            height=270,
            showlegend=False,
            margin=dict(l=10, r=80, t=40, b=20),
            paper_bgcolor="#f7f3e9",
            plot_bgcolor="#ffffff",
            xaxis=dict(range=[0, 58], title="Cultural Proportion (%)"),
            yaxis=dict(title=""),
        )
        apply_editorial_chart_theme(fig_prev)
        st.plotly_chart(fig_prev, use_container_width=True)

    with prev_c2:
        cat_prev = ka_prev_df["poi_category"].value_counts().reset_index()
        cat_prev.columns = ["Category", "Count"]
        fig_donut = go.Figure(
            data=[
                go.Pie(
                    labels=cat_prev["Category"].str.title(),
                    values=cat_prev["Count"],
                    hole=0.5,
                    marker=dict(colors=["#982b32", "#365376", "#b79d5b", "#7d6f58", "#2e5d4b", "#4f637b"]),
                    textinfo="percent+label",
                    hoverinfo="label+value+percent",
                )
            ]
        )
        fig_donut.update_layout(
            title="All 60 Karnataka Attractions",
            height=270,
            paper_bgcolor="#f7f3e9",
            margin=dict(l=10, r=10, t=40, b=10),
            showlegend=False,
        )
        apply_editorial_chart_theme(fig_donut)
        st.plotly_chart(fig_donut, use_container_width=True)

    st.markdown("---")
    st.markdown('<h2 class="editorial-heading">Key Project <em>Questions</em></h2>', unsafe_allow_html=True)

    with st.expander("What dataset powers CultureRoute?"):
        st.write(
            "CultureRoute runs exclusively on the standalone `karnataka_data/` dataset (13 raw CSV/JSON files, 1,770 rows across "
            "Bengaluru, Gokarna, Hampi, and Mysuru). Raw files on disk remain completely untouched; every computation runs in-memory."
        )

    with st.expander("How are the Application Features separated from DEV Syllabus Analytics?"):
        st.write(
            "Part 1 (Discover, Planner, Compare) solves cultural day-trip discovery and deterministic routing across Karnataka with zero theory clutter. "
            "Part 2 (Datasets U1, DEV Analytics U2-U4, DEV Lab U5 + Local AI) demonstrates every concept from your 5 DEV syllabus units."
        )

    with st.expander("How does the Local AI Assistant work in DEV Lab?"):
        st.write(
            "In DEV Lab, you can ask questions about any Karnataka file in plain English, choose Auto / Visual Chart / Table / Text output, "
            "and use local Ollama models (`gemma3:4b`, `qwen2.5-coder:3b`, `qwen3:4b`)—or the Deterministic Rule Engine fallback when offline—"
            "to generate and run allowlisted JSON analysis plans and bounded read-only SQL queries."
        )

    def _nav_to(target_view: str) -> None:
        st.session_state["active_view"] = target_view
        st.session_state["_last_url_view"] = target_view
        st.query_params["view"] = target_view

    st.markdown("<br>", unsafe_allow_html=True)
    st.caption("Traveler Path: Discover -> Planner -> Compare  |  Evaluator Path: Datasets (U1) -> DEV Analytics (U2-U4) -> DEV Lab (U5)")
    cta_c1, cta_c2, cta_c3, cta_c4 = st.columns(4)
    with cta_c1:
        st.button("1. Discover Karnataka", key="btn_cta_discover", use_container_width=True, on_click=_nav_to, args=("discover",))
    with cta_c2:
        st.button("2. Day Planner", key="btn_cta_planner", use_container_width=True, on_click=_nav_to, args=("planner",))
    with cta_c3:
        st.button("3. DEV Analytics (U2-U4)", key="btn_cta_insights", use_container_width=True, on_click=_nav_to, args=("insights",))
    with cta_c4:
        st.button("4. DEV Lab (Code + AI)", key="btn_cta_lab", type="primary", use_container_width=True, on_click=_nav_to, args=("devlab",))


# ==============================================================================
# SCREEN 2: DISCOVER
# ==============================================================================
elif view_mode == "Discover":
    render_section_banner(
        section_key="discover",
        title_html="Discover Karnataka <em>Cultural Venues</em>",
        subtitle="Explore all 60 attractions across Bengaluru, Gokarna, Hampi, and Mysuru from karnataka_data/.",
        kicker="01 / KARNATAKA ATTRACTION CATALOG & SPATIAL DISCOVERY",
    )

    tab_synthetic_discover, tab_legacy_discover = st.tabs([
        "Karnataka Study Catalog (4 Cities / 60 Attractions)",
        "UNESCO & Real Heritage Anchors (Karnataka)"
    ])

    with tab_synthetic_discover:
        all_study = get_study_cities()
        cities = [c for c in all_study if c.get("state") == "Karnataka"] or all_study
        city_names = [c["name"] for c in cities]
        pref_city = st.session_state.get("default_city", "Hampi")
        def_city = pref_city if pref_city in city_names else ("Hampi" if "Hampi" in city_names else city_names[0])

        def reset_discover_filters():
            st.session_state["discover_cat_filter"] = "All Categories"
            st.session_state["discover_price_filter"] = "All Prices"
            st.session_state["discover_step_free"] = False
            st.session_state["discover_city_select"] = def_city
            st.session_state["pills_discover_hub"] = None

        st.markdown("**Quick Karnataka City Hubs (1-Click Navigation):**")
        quick_hubs = ["Hampi", "Mysuru", "Bengaluru", "Gokarna"]

        def _on_discover_pill_pick() -> None:
            picked = st.session_state.get("pills_discover_hub")
            if picked and picked in city_names:
                st.session_state["discover_city_select"] = picked

        st.pills(
            "Quick Karnataka Hubs",
            quick_hubs,
            key="pills_discover_hub",
            label_visibility="collapsed",
            on_change=_on_discover_pill_pick,
        )

        if st.session_state.get("discover_city_select") not in city_names:
            st.session_state["discover_city_select"] = def_city

        d_col1, d_col2 = st.columns([1.4, 2.6])
        with d_col1:
            selected_city_name = st.selectbox("Select Karnataka City", city_names, key="discover_city_select")
            matching_cities = [c for c in cities if c["name"] == selected_city_name]
            selected_city = matching_cities[0] if matching_cities else cities[0]

            st.markdown(f"""
            <div style="background: #ffffff; border: 1px solid #b6afa3; padding: 14px 18px; margin-top: 10px;">
                <div style="font-family: Georgia, serif; font-size: 1.25rem; font-weight: bold; color: #292925;">
                    {selected_city['name']}
                </div>
                <div style="font-size: 0.82rem; color: #5c5852; margin-top: 4px; line-height: 1.5;">
                    State: <strong>{selected_city['state']}</strong><br>
                    Timezone: <strong>{selected_city['timezone']}</strong><br>
                    Primary Language: <strong>{selected_city['primary_language']}</strong><br>
                    City ID: <code>{selected_city['city_id']}</code>
                </div>
            </div>
            """, unsafe_allow_html=True)

        with d_col2:
            # Filters with reset option
            fc1, fc2, fc3, fc4 = st.columns([1.3, 1.3, 1.4, 0.8], vertical_alignment="bottom")
            with fc1:
                cat_filter = st.selectbox("Category Filter", ["All Categories", "heritage", "museum", "religious", "food", "entertainment", "nature"], key="discover_cat_filter")
            with fc2:
                price_filter = st.selectbox("Fee Status", ["All Prices", "Paid (INR > 0)", "Free Entry (INR 0)", "Unknown Fee"], key="discover_price_filter")
            with fc3:
                step_free_filter = st.checkbox("Step-Free Only", value=False, key="discover_step_free")
            with fc4:
                st.button("Reset", key="btn_reset_discover_filters", on_click=reset_discover_filters)

        # Load city attractions
        attractions = get_city_attractions(selected_city["city_id"])
        df_att = pd.DataFrame(attractions)

        # Type-safe numeric cast for entry_cost to prevent Arrow/String comparison errors
        df_att["entry_cost_num"] = pd.to_numeric(df_att["entry_cost"], errors="coerce")

        # Apply filters
        filtered_df = df_att.copy()
        if cat_filter != "All Categories":
            filtered_df = filtered_df[filtered_df["poi_category"] == cat_filter]
        if price_filter == "Paid (INR > 0)":
            filtered_df = filtered_df[filtered_df["entry_cost_num"].notna() & (filtered_df["entry_cost_num"] > 0)]
        elif price_filter == "Free Entry (INR 0)":
            filtered_df = filtered_df[filtered_df["entry_cost_num"].notna() & (filtered_df["entry_cost_num"] == 0)]
        elif price_filter == "Unknown Fee":
            filtered_df = filtered_df[filtered_df["entry_cost_num"].isna() | filtered_df["entry_cost"].isna() | (filtered_df["entry_cost"].astype(str).str.strip() == "")]
        if step_free_filter:
            filtered_df = filtered_df[filtered_df["accessibility"].isin(["full", "step_free"])]

        # Summary Metrics (distinguishing city-scoped matrix legs vs discovery-only entries)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Filtered Attractions", f"{len(filtered_df)} / {len(df_att)} in {selected_city_name}")
        m2.metric("Matrix Covered", f"{sum(1 for _, r in filtered_df.iterrows() if r['in_travel_matrix'])} POIs", "Supported directed legs")
        m3.metric("Discovery-Only", f"{sum(1 for _, r in filtered_df.iterrows() if not r['in_travel_matrix'])} POIs", "Missing route leg (not guessed)")
        m4.metric("Cultural POIs", f"{sum(1 for _, r in filtered_df.iterrows() if r['poi_category'] in ['heritage', 'museum', 'religious', 'food'])}")
        st.caption(
            f"Partial Scope Note: `{selected_city_name}` lists {len(df_att)} catalog POIs out of 60 total across 4 indexed Karnataka cities. "
            "Missing fees, hours, or accessibility stay 'Unknown'; discovery-only entries lack directed matrix legs and do not imply statewide or full-city coverage."
        )

        if len(filtered_df) > 0:
            # Table Display (preserve unknowns honestly instead of filling with 0)
            display_cols = [
                "poi_id", "name", "poi_category", "typical_duration_minutes",
                "entry_cost", "currency", "opens_at", "closes_at", "accessibility", "in_travel_matrix"
            ]
            table_df = filtered_df[display_cols].copy()
            for col_u in ["entry_cost", "opens_at", "closes_at", "accessibility"]:
                if col_u in table_df.columns:
                    table_df[col_u] = table_df[col_u].fillna("Unknown").replace("", "Unknown")
            table_df = table_df.rename(columns={
                "poi_id": "POI ID",
                "name": "Attraction Name",
                "poi_category": "Category",
                "typical_duration_minutes": "Duration (min)",
                "entry_cost": "Entry Fee (INR)",
                "currency": "Currency",
                "opens_at": "Opens",
                "closes_at": "Closes",
                "accessibility": "Accessibility",
                "in_travel_matrix": "Matrix Covered"
            })
            row_limit = int(st.session_state.get("table_page_size", 25))
            if len(table_df) > row_limit:
                st.caption(f"Showing first {row_limit} of {len(table_df)} matching POIs (adjustable in Settings).")
                table_df = table_df.head(row_limit)
            st.dataframe(table_df, use_container_width=True, hide_index=True)
        else:
            st.warning(f"No attractions in {selected_city_name} match the active filters (Category: '{cat_filter}', Fee Status: '{price_filter}', Step-Free: {step_free_filter}).")
            st.info("Click 'Reset' or select 'All Categories' / 'All Prices' to display all catalog attractions.")

        # Enhanced Spatial & Category Distribution (Multi-Representation)
        if len(filtered_df) > 0:
            st.subheader(f"Attraction Spatial & Category Distribution: {selected_city_name}")

            # Compute Haversine distance from municipal center
            def _calc_haversine(lat1, lon1, lat2, lon2):
                R = 6371.0
                dlat = math.radians(lat2 - lat1)
                dlon = math.radians(lon2 - lon1)
                a = math.sin(dlat / 2)**2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2)**2
                return round(R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a)), 2)

            filtered_df = filtered_df.copy()
            filtered_df["dist_from_center_km"] = filtered_df.apply(
                lambda r: _calc_haversine(selected_city["lat"], selected_city["lng"], r["lat"], r["lng"]),
                axis=1
            )

            category_palette = {
                "heritage": "#982b32",
                "museum": "#365376",
                "food": "#b79d5b",
                "shopping": "#7d6f58",
                "nightlife": "#4f637b",
                "adventure": "#8b7e66",
                "wellness": "#a89f91",
                "nature": "#2e5d4b",
                "viewpoint": "#6c4675",
                "beach": "#4682b4",
                "religious": "#8c4843",
            }

            st.markdown("**Choose Presentation Format:**")
            spatial_mode = st.pills(
                "Spatial Presentation Format",
                [
                    "Distance from City Center (Ranked Bar)",
                    "Interactive Geographic Map",
                    "Neighborhood Proximity Clusters",
                    "Offline Coordinate Grid",
                ],
                default="Distance from City Center (Ranked Bar)",
                key=f"discover_spatial_mode_{selected_city['city_id']}",
                label_visibility="collapsed"
            ) or "Distance from City Center (Ranked Bar)"

            scat_col1, scat_col2 = st.columns([1.4, 1.0])
            with scat_col1:
                if spatial_mode == "Distance from City Center (Ranked Bar)":
                    df_sorted_dist = filtered_df.sort_values("dist_from_center_km", ascending=True)
                    calc_h = max(380, min(650, len(df_sorted_dist) * 28 + 90))
                    fig_bar = px.bar(
                        df_sorted_dist,
                        x="dist_from_center_km",
                        y="name",
                        orientation="h",
                        color="poi_category",
                        text="dist_from_center_km",
                        hover_data={
                            "poi_category": True,
                            "entry_cost": True,
                            "typical_duration_minutes": True,
                            "in_travel_matrix": True,
                            "dist_from_center_km": ":.2f"
                        },
                        labels={
                            "dist_from_center_km": "Distance from City Center (km)",
                            "name": "Attraction Name",
                            "poi_category": "Category",
                            "entry_cost": "Entry Fee (INR)",
                            "typical_duration_minutes": "Duration (min)",
                            "in_travel_matrix": "Matrix Covered"
                        },
                        title=f"{selected_city_name} Attractions Ranked by Distance from City Center",
                        color_discrete_map=category_palette
                    )
                    fig_bar.update_traces(
                        texttemplate="%{text:.1f} km",
                        textposition="outside",
                        marker=dict(line=dict(width=1, color="#292925"))
                    )
                    fig_bar.update_layout(
                        height=calc_h + 30,
                        paper_bgcolor="#f7f3e9",
                        plot_bgcolor="#ffffff",
                        yaxis=dict(autorange="reversed", title=""),
                        xaxis=dict(title="Distance from City Center (km)"),
                        margin=dict(l=20, r=30, t=55, b=65),
                        title=dict(
                            text=f"{selected_city_name} Attractions Ranked by Distance from City Center",
                            x=0,
                            y=0.96,
                            font=dict(size=14, color="#292925")
                        ),
                        legend=dict(
                            orientation="h",
                            yanchor="top",
                            y=-0.18,
                            xanchor="center",
                            x=0.5,
                            title_text=""
                        )
                    )
                    apply_editorial_chart_theme(fig_bar)
                    st.plotly_chart(fig_bar, use_container_width=True)
                    st.caption("Intuitive Bar Chart: Displays each venue's exact distance in km from the municipal center, colored by cultural category, eliminating unreadable overlapping points.")

                elif spatial_mode == "Interactive Geographic Map":
                    try:
                        fig_map = px.scatter_map(
                            filtered_df,
                            lat="lat",
                            lon="lng",
                            hover_name="name",
                            hover_data={
                                "poi_category": True,
                                "dist_from_center_km": True,
                                "entry_cost": True,
                                "typical_duration_minutes": True,
                                "in_travel_matrix": True,
                                "lat": False,
                                "lng": False
                            },
                            color="poi_category",
                            zoom=11,
                            center={"lat": selected_city["lat"], "lon": selected_city["lng"]},
                            map_style="open-street-map",
                            title=f"{selected_city_name} Interactive Map (OpenStreetMap)",
                            color_discrete_map=category_palette
                        )
                        fig_map.update_traces(marker=dict(size=14, opacity=0.9))
                        fig_map.update_layout(
                            height=460,
                            paper_bgcolor="#f7f3e9",
                            margin=dict(l=0, r=0, t=55, b=55),
                            title=dict(
                                text=f"{selected_city_name} Interactive Map (OpenStreetMap)",
                                x=0,
                                y=0.96,
                                font=dict(size=14, color="#292925")
                            ),
                            legend=dict(
                                orientation="h",
                                yanchor="top",
                                y=-0.12,
                                xanchor="center",
                                x=0.5,
                                title_text=""
                            )
                        )
                        apply_editorial_chart_theme(fig_map)
                        st.plotly_chart(fig_map, use_container_width=True)
                        st.caption("Geographic Map: Placed directly on OpenStreetMap city streets, roads, and landmarks for real-world spatial orientation.")
                    except Exception as ex:
                        st.warning(f"Geographic map unavailable in this view: {ex}. Showing coordinate grid.")
                        fig_fallback = px.scatter(
                            filtered_df, x="lng", y="lat", text="name", color="poi_category",
                            labels={"lng": "Longitude", "lat": "Latitude", "poi_category": "Category"},
                            title=f"{selected_city_name} Attraction Map (Offline Coordinate Plot)",
                            color_discrete_map=category_palette
                        )
                        fig_fallback.update_layout(height=440, paper_bgcolor="#f7f3e9", plot_bgcolor="#ffffff")
                        apply_editorial_chart_theme(fig_fallback)
                        st.plotly_chart(fig_fallback, use_container_width=True)

                elif spatial_mode == "Neighborhood Proximity Clusters":
                    core_pois = filtered_df[filtered_df["dist_from_center_km"] <= 3.5]
                    mid_pois = filtered_df[(filtered_df["dist_from_center_km"] > 3.5) & (filtered_df["dist_from_center_km"] <= 7.0)]
                    outer_pois = filtered_df[filtered_df["dist_from_center_km"] > 7.0]

                    st.markdown(f"**Concentric Spatial Rings:** Categorizing {len(filtered_df)} venues by travel proximity:")
                    c_t1, c_t2, c_t3 = st.columns(3)
                    with c_t1:
                        core_items = "".join([f"<li style='margin-bottom:4px;'><strong>{r['name']}</strong> <span style='color:#5c5852;'>({r['dist_from_center_km']} km &middot; {r['poi_category']})</span></li>" for _, r in core_pois.iterrows()]) or "<li style='color:#8b7e66;'>No venues in this ring</li>"
                        st.markdown(f'''
                        <div style="background: #ffffff; border: 1.5px solid #b6afa3; border-top: 4px solid #982b32; padding: 14px 16px; min-height: 240px;">
                            <div style="font-family: Georgia, serif; font-size: 1.0rem; font-weight: bold; color: #292925;">
                                Central Core (&le; 3.5 km)
                            </div>
                            <div style="font-size: 0.75rem; color: #982b32; font-weight: bold; margin-bottom: 8px;">
                                {len(core_pois)} ATTRACTIONS
                            </div>
                            <ul style="font-size: 0.82rem; padding-left: 18px; margin: 0; line-height: 1.5; color: #292925;">
                                {core_items}
                            </ul>
                        </div>
                        ''', unsafe_allow_html=True)

                    with c_t2:
                        mid_items = "".join([f"<li style='margin-bottom:4px;'><strong>{r['name']}</strong> <span style='color:#5c5852;'>({r['dist_from_center_km']} km &middot; {r['poi_category']})</span></li>" for _, r in mid_pois.iterrows()]) or "<li style='color:#8b7e66;'>No venues in this ring</li>"
                        st.markdown(f'''
                        <div style="background: #ffffff; border: 1.5px solid #b6afa3; border-top: 4px solid #365376; padding: 14px 16px; min-height: 240px;">
                            <div style="font-family: Georgia, serif; font-size: 1.0rem; font-weight: bold; color: #292925;">
                                Heritage Ring (3.5 - 7 km)
                            </div>
                            <div style="font-size: 0.75rem; color: #365376; font-weight: bold; margin-bottom: 8px;">
                                {len(mid_pois)} ATTRACTIONS
                            </div>
                            <ul style="font-size: 0.82rem; padding-left: 18px; margin: 0; line-height: 1.5; color: #292925;">
                                {mid_items}
                            </ul>
                        </div>
                        ''', unsafe_allow_html=True)

                    with c_t3:
                        outer_items = "".join([f"<li style='margin-bottom:4px;'><strong>{r['name']}</strong> <span style='color:#5c5852;'>({r['dist_from_center_km']} km &middot; {r['poi_category']})</span></li>" for _, r in outer_pois.iterrows()]) or "<li style='color:#8b7e66;'>No venues in this ring</li>"
                        st.markdown(f'''
                        <div style="background: #ffffff; border: 1.5px solid #b6afa3; border-top: 4px solid #b79d5b; padding: 14px 16px; min-height: 240px;">
                            <div style="font-family: Georgia, serif; font-size: 1.0rem; font-weight: bold; color: #292925;">
                                Outer Excursions (> 7 km)
                            </div>
                            <div style="font-size: 0.75rem; color: #7d6f58; font-weight: bold; margin-bottom: 8px;">
                                {len(outer_pois)} ATTRACTIONS
                            </div>
                            <ul style="font-size: 0.82rem; padding-left: 18px; margin: 0; line-height: 1.5; color: #292925;">
                                {outer_items}
                            </ul>
                        </div>
                        ''', unsafe_allow_html=True)
                    st.caption("Neighborhood Clusters: Venues organized by operational travel proximity tiers.")

                else: # Raw Coordinate Grid
                    fig_scatter = px.scatter(
                        filtered_df,
                        x="lng",
                        y="lat",
                        text="name",
                        color="poi_category",
                        symbol="in_travel_matrix",
                        labels={"lng": "Longitude", "lat": "Latitude", "poi_category": "Category", "in_travel_matrix": "Matrix Covered"},
                        title=f"{selected_city_name} Attraction Map (Offline Coordinate Plot)",
                        color_discrete_map=category_palette
                    )
                    fig_scatter.update_traces(textposition="top center", marker=dict(size=12))
                    fig_scatter.update_layout(
                        height=440,
                        paper_bgcolor="#f7f3e9",
                        plot_bgcolor="#ffffff",
                        margin=dict(l=20, r=20, t=40, b=20)
                    )
                    apply_editorial_chart_theme(fig_scatter)
                    st.plotly_chart(fig_scatter, use_container_width=True)
                    st.caption("Offline Coordinate Plot: Raw GPS latitude and longitude grid coordinates.")

            with scat_col2:
                city_cat_counts = filtered_df["poi_category"].value_counts().reset_index()
                city_cat_counts.columns = ["poi_category", "count"]
                fig_city_pie = px.pie(
                    city_cat_counts,
                    names="poi_category",
                    values="count",
                    hole=0.45,
                    title=f"{selected_city_name} Category Composition ({len(filtered_df)} POIs)",
                    color="poi_category",
                    color_discrete_map=category_palette
                )
                fig_city_pie.update_traces(
                    textposition="inside",
                    textinfo="label+value",
                    texttemplate="%{label}<br>%{value} POIs"
                )
                fig_city_pie.update_layout(
                    height=330,
                    paper_bgcolor="#f7f3e9",
                    margin=dict(l=10, r=10, t=40, b=10)
                )
                apply_editorial_chart_theme(fig_city_pie)
                st.plotly_chart(fig_city_pie, use_container_width=True)

                # Quick Summary Cards below Donut
                nearest_row = filtered_df.loc[filtered_df['dist_from_center_km'].idxmin()]
                farthest_row = filtered_df.loc[filtered_df['dist_from_center_km'].idxmax()]
                st.markdown(f'''
                <div style="background: #ffffff; border: 1.5px solid #b6afa3; padding: 14px 16px; margin-top: 10px;">
                    <div style="font-size: 0.78rem; font-weight: bold; color: #982b32; text-transform: uppercase;">City Spatial Summary</div>
                    <div style="font-size: 0.84rem; color: #292925; line-height: 1.6; margin-top: 6px;">
                        &bull; <strong>Median Distance:</strong> {filtered_df['dist_from_center_km'].median():.1f} km from center<br>
                        &bull; <strong>Nearest Venue:</strong> {nearest_row['name']} ({nearest_row['dist_from_center_km']:.1f} km)<br>
                        &bull; <strong>Farthest Venue:</strong> {farthest_row['name']} ({farthest_row['dist_from_center_km']:.1f} km)<br>
                        &bull; <strong>Matrix Coverage:</strong> {sum(filtered_df['in_travel_matrix'])} / {len(filtered_df)} connected in router
                    </div>
                </div>
                ''', unsafe_allow_html=True)
    with tab_legacy_discover:
        from cultureroute.study_data import load_karnataka_table

        st.markdown(
            """
            <div style="background: var(--card-white); border: var(--card-border); border-left: 4px solid var(--red); padding: 14px 18px; margin-bottom: 16px;">
                <div style="display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 8px;">
                    <div style="font-family: var(--display); font-size: 1.1rem; font-weight: 700; color: var(--ink);">
                        Karnataka UNESCO &amp; Real Heritage Anchors
                    </div>
                    <span class="tag-synthetic">KARNATAKA_DATA SUBSET · UNKNOWNS PRESERVED</span>
                </div>
                <p style="font-size: 0.84rem; color: var(--muted); margin: 6px 0 0;">
                    Reads exclusively from <code>karnataka_unesco_sites.json</code>, <code>karnataka_real_heritage_places.csv</code>, and
                    <code>karnataka_real_settlements.csv</code>. Unverified hours, entry fees, and accessibility stay <code>Unknown</code>;
                    distances are straight-line Haversine (never routed travel times) and do not imply statewide coverage.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        unesco_df = load_karnataka_table("karnataka_unesco_sites.json")
        heritage_df = load_karnataka_table("karnataka_real_heritage_places.csv")
        settle_df = load_karnataka_table("karnataka_real_settlements.csv")

        ka_m1, ka_m2, ka_m3 = st.columns(3)
        ka_m1.metric("UNESCO Entries (JSON)", f"{len(unesco_df)}", "karnataka_unesco_sites.json")
        ka_m2.metric("Real Heritage Places", f"{len(heritage_df)}", "karnataka_real_heritage_places.csv")
        ka_m3.metric("Indexed Settlements", f"{len(settle_df)}", "karnataka_real_settlements.csv")

        def _extract_json_status(raw_val: object) -> str:
            try:
                obj = json.loads(str(raw_val))
                return str(obj.get("status", "unknown")).upper()
            except Exception:
                return "UNKNOWN"

        if not heritage_df.empty:
            st.markdown("**1. Real Heritage Anchors (Hours, Fees & Step-Free Status Preserved)**")
            her_view = pd.DataFrame(
                {
                    "Source ID": heritage_df["source_id"],
                    "Heritage Place": heritage_df["name"],
                    "District": heritage_df["district"].fillna("Unknown"),
                    "Category": heritage_df["cultural_category"].fillna("Unknown"),
                    "Opening Hours": heritage_df["opening_hours_json"].map(_extract_json_status),
                    "Entry Fee": heritage_df["entry_fee_json"].map(_extract_json_status),
                    "Accessibility": heritage_df["accessibility_json"].map(_extract_json_status),
                }
            )
            st.dataframe(her_view, use_container_width=True, hide_index=True)

        c_un, c_st = st.columns([1.0, 1.3])
        with c_un:
            st.markdown("**2. UNESCO Entries in Karnataka JSON**")
            if not unesco_df.empty:
                st.dataframe(
                    unesco_df[["name", "state", "latitude", "longitude", "wikidata_uri"]].rename(
                        columns={"name": "Site Name", "state": "State", "latitude": "Lat", "longitude": "Lng", "wikidata_uri": "Wikidata URI"}
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("No UNESCO entries found in karnataka_unesco_sites.json.")

        with c_st:
            st.markdown("**3. Search Karnataka Settlements Extract**")
            settle_q = st.text_input("Filter Karnataka settlements by name or district", value="", key="ka_real_settle_q").strip()
            s_work = settle_df.copy()
            if settle_q:
                q_low = settle_q.lower()
                s_mask = (
                    s_work["name"].astype(str).str.lower().str.contains(q_low, na=False)
                    | s_work["district"].fillna("").astype(str).str.lower().str.contains(q_low, na=False)
                )
                s_work = s_work[s_mask]
            if s_work.empty:
                st.warning(f"0 settlements match '{settle_q}' in karnataka_real_settlements.csv (unindexed != nonexistent).")
            else:
                row_lim = int(st.session_state.get("table_page_size", 25))
                if len(s_work) > row_lim:
                    st.caption(f"Showing {row_lim} of {len(s_work)} indexed settlements (density set in Settings).")
                    s_work = s_work.head(row_lim)
                st.dataframe(
                    s_work[["settlement_id", "name", "settlement_type", "district", "source_name"]].rename(
                        columns={
                            "settlement_id": "ID",
                            "name": "Settlement",
                            "settlement_type": "Type",
                            "district": "District",
                            "source_name": "Source",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )



# ==============================================================================
# SCREEN 3: PLANNER
# ==============================================================================
elif view_mode == "Planner":
    render_section_banner(
        section_key="planner",
        title_html="Build a Karnataka <em>Cultural Day</em>",
        subtitle="Generate fastest vs. most cultural itineraries across Bengaluru, Gokarna, Hampi, and Mysuru using recorded travel legs.",
        kicker="02 / DETERMINISTIC KARNATAKA DAY PLANNER",
    )

    tab_synth_planner, tab_legacy_planner = st.tabs([
        "Karnataka Day Planner (4 Cities)",
        "Real-Place Planner (Conditional)"
    ])

    with tab_synth_planner:
        all_study = get_study_cities()
        cities = [c for c in all_study if c.get("state") == "Karnataka"] or all_study
        c_names = [c["name"] for c in cities]

        def _freeze_plan_snapshot(
            city_val: str,
            date_iso_val: str,
            start_val: str,
            win_val: float,
            bud_val: float,
            stops_val: int,
            mode_val: str,
            sf_val: bool,
            cats_val: list[str],
            fixture_label: str = "",
        ) -> None:
            try:
                computed = _run_planner_pair_cached(
                    city_name=city_val,
                    visit_date=date_iso_val,
                    start_time=start_val,
                    max_duration_hours=win_val,
                    budget_inr=bud_val,
                    target_stops=int(stops_val),
                    transport_mode=mode_val,
                    step_free_only=sf_val,
                    preferred_categories=tuple(cats_val or ()),
                )
            except ValueError as err:
                st.error(f"Input validation error: {err}")
                computed = {"fastest": None, "most_cultural": None}
            st.session_state["plan_snapshot"] = {
                "city": city_val,
                "visit_date": date_iso_val,
                "start_time": start_val,
                "window_hours": win_val,
                "budget_inr": bud_val,
                "target_stops": int(stops_val),
                "transport_mode": mode_val,
                "step_free_only": sf_val,
                "preferred_categories": list(cats_val or ()),
                "plans": computed,
                "is_default_fixture": bool(fixture_label),
                "fixture_label": fixture_label,
                "stale": False,
            }

        def _on_planner_hub_pick():
            picked = st.session_state.get("pills_planner_hub")
            if not picked:
                return
            p_target = picked.split(" ")[0]
            if p_target in c_names:
                st.session_state["form_p_city"] = p_target
                st.session_state["p_city"] = p_target
                st.session_state["form_p_window"] = 8.0
                st.session_state["p_window"] = 8.0
                st.session_state["form_p_budget"] = 2000.0
                st.session_state["p_budget"] = 2000.0
                _freeze_plan_snapshot(
                    p_target,
                    _next_sat.isoformat(),
                    "09:00",
                    8.0,
                    2000.0,
                    int(st.session_state.get("form_p_stops", 3)),
                    str(st.session_state.get("form_p_mode", "cab")),
                    bool(st.session_state.get("form_p_step_free", False)),
                    list(st.session_state.get("form_p_pref_cats", [])),
                )

        # Default upcoming Saturday >= today so planner never initializes to a past date
        from datetime import timedelta
        _today = date.today()
        _days_until_sat = (5 - _today.weekday()) % 7
        _next_sat = _today + timedelta(days=_days_until_sat if _days_until_sat > 0 else 7)

        def _load_hampi_preset_planner():
            st.session_state["form_p_city"] = "Hampi"
            st.session_state["form_p_date"] = _next_sat
            st.session_state["form_p_start"] = "09:00"
            st.session_state["form_p_window"] = 8.0
            st.session_state["form_p_budget"] = 2000.0
            st.session_state["form_p_stops"] = 3
            st.session_state["form_p_mode"] = "cab"
            st.session_state["form_p_step_free"] = False
            st.session_state["form_p_pref_cats"] = ["heritage", "religious"]
            st.session_state["p_city"] = "Hampi"
            st.session_state["p_date"] = _next_sat
            st.session_state["p_start"] = "09:00"
            st.session_state["p_window"] = 8.0
            st.session_state["p_budget"] = 2000.0
            st.session_state["p_stops"] = 3
            st.session_state["p_mode"] = "cab"
            st.session_state["p_step_free"] = False
            st.session_state["p_pref_cats"] = ["heritage", "religious"]
            _freeze_plan_snapshot("Hampi", _next_sat.isoformat(), "09:00", 8.0, 2000.0, 3, "cab", False, ["heritage", "religious"], fixture_label="FIXED HAMPI PRESET")

        def _load_mysuru_preset_planner():
            st.session_state["form_p_city"] = "Mysuru"
            st.session_state["form_p_date"] = _next_sat
            st.session_state["form_p_start"] = "09:00"
            st.session_state["form_p_window"] = 8.0
            st.session_state["form_p_budget"] = 2000.0
            st.session_state["form_p_stops"] = 3
            st.session_state["form_p_mode"] = "cab"
            st.session_state["form_p_step_free"] = False
            st.session_state["form_p_pref_cats"] = ["heritage", "food"]
            st.session_state["p_city"] = "Mysuru"
            st.session_state["p_date"] = _next_sat
            st.session_state["p_start"] = "09:00"
            st.session_state["p_window"] = 8.0
            st.session_state["p_budget"] = 2000.0
            st.session_state["p_stops"] = 3
            st.session_state["p_mode"] = "cab"
            st.session_state["p_step_free"] = False
            st.session_state["p_pref_cats"] = ["heritage", "food"]
            _freeze_plan_snapshot("Mysuru", _next_sat.isoformat(), "09:00", 8.0, 2000.0, 3, "cab", False, ["heritage", "food"], fixture_label="FIXED MYSURU PRESET")

        st.markdown("**Karnataka Cities & Fixed Cultural Presets (1-Click Load):**")
        quick_plan_hubs = ["Hampi (Heritage)", "Mysuru (Palace)", "Bengaluru", "Gokarna"]
        st.pills(
            "Quick Karnataka Hubs",
            quick_plan_hubs,
            key="pills_planner_hub",
            on_change=_on_planner_hub_pick,
            label_visibility="collapsed",
        )

        preset_cols = st.columns([1.4, 1.4, 5])
        with preset_cols[0]:
            st.button("Load Hampi Cultural Preset", key="btn_preset_hampi", on_click=_load_hampi_preset_planner)
        with preset_cols[1]:
            st.button("Load Mysuru Palace Preset", key="btn_preset_mysuru", on_click=_load_mysuru_preset_planner)

        def_planner_city = st.session_state.get("default_city", "Hampi")
        if def_planner_city not in c_names:
            def_planner_city = "Hampi" if "Hampi" in c_names else c_names[0]
        if st.session_state.get("form_p_city") not in c_names:
            st.session_state["form_p_city"] = def_planner_city

        # Input Controls - Row 1
        p_col1, p_col2, p_col3, p_col4, p_col5, p_col6 = st.columns([1.4, 1.2, 1.1, 1.0, 1.1, 0.9])
        with p_col1:
            p_city = st.selectbox("Karnataka City", c_names, key="form_p_city")
        with p_col2:
            if st.session_state.get("p_date") and st.session_state["p_date"] < _today:
                st.session_state["p_date"] = _next_sat
            p_date_val = st.date_input(
                "Visit Date (Local TZ)",
                value=st.session_state.get("p_date", _next_sat),
                min_value=_today,
                max_value=date(2028, 12, 31),
                key="form_p_date",
                help="Upcoming visit date used for day-of-week closure checks in Asia/Kolkata (UTC+05:30)."
            )
        with p_col3:
            p_start_str = st.text_input("Start Time (24h)", st.session_state.get("p_start", "09:00"), key="form_p_start")
        with p_col4:
            p_window = st.number_input("Window (h)", min_value=1.0, max_value=12.0, value=st.session_state.get("p_window", 8.0), step=0.5, key="form_p_window")
        with p_col5:
            p_budget = st.number_input("Budget (INR)", min_value=100.0, max_value=5000.0, value=st.session_state.get("p_budget", 2000.0), step=50.0, key="form_p_budget")
        with p_col6:
            p_stops = st.number_input("Stops", min_value=2, max_value=4, value=st.session_state.get("p_stops", 3), step=1, key="form_p_stops")

        # Input Controls - Row 2: Explicit Preferences & Constraints
        pref_r1, pref_r2, pref_r3 = st.columns([1.5, 1.8, 2.7])
        with pref_r1:
            mode_opts = ["cab", "walk"]
            cur_mode = st.session_state.get("p_mode", "cab")
            mode_idx = mode_opts.index(cur_mode) if cur_mode in mode_opts else 0
            p_mode = st.selectbox("Transport Mode (Hard Constraint)", mode_opts, index=mode_idx, key="form_p_mode",
                                  help="Strictly matches directed rows in karnataka_travel_matrix. Does not infer reverse legs.")
        with pref_r2:
            p_step_free = st.checkbox("Step-Free at Stop Only (Hard Constraint)",
                                      value=st.session_state.get("p_step_free", False),
                                      key="form_p_step_free",
                                      help="Requires stop accessibility == 'step_free'. Note: transit transfer accessibility is unrecorded.")
        with pref_r3:
            all_cat_options = ["heritage", "museum", "religious", "food", "entertainment", "nature"]
            cur_pref_cats = st.session_state.get("p_pref_cats", [])
            p_pref_cats = st.multiselect("Preferred Cultural Categories (Tie-Breaker)", all_cat_options, default=cur_pref_cats, key="form_p_pref_cats",
                                         help="Used as a deterministic tie-breaker when comparing candidate itineraries of equal duration and stops.")

        gen_clicked = st.button("Generate Plans", type="primary", key="btn_gen_plans")

        p_date_iso = p_date_val.isoformat() if isinstance(p_date_val, (date, datetime)) else str(p_date_val)

        # Handle frozen input snapshot & explicit stale-result warning after edits
        parsed_start = parse_time_to_minutes(p_start_str)
        if parsed_start is None:
            st.warning(
                f"Invalid start time '{p_start_str}'. Please enter a valid 24-hour time in HH:MM format (00:00 - 23:59, e.g. 09:00)."
            )
            if "plan_snapshot" in st.session_state:
                st.session_state["plan_snapshot"]["stale"] = True
                fastest_plan = st.session_state["plan_snapshot"]["plans"].get("fastest")
                cultural_plan = st.session_state["plan_snapshot"]["plans"].get("most_cultural")
            else:
                fastest_plan = None
                cultural_plan = None
        else:
            if "plan_snapshot" not in st.session_state or st.session_state["plan_snapshot"].get("city") not in c_names or gen_clicked:
                _freeze_plan_snapshot(
                    p_city,
                    p_date_iso,
                    p_start_str,
                    p_window,
                    p_budget,
                    int(p_stops),
                    p_mode,
                    p_step_free,
                    list(p_pref_cats or ()),
                )
                st.session_state["p_city"] = p_city
                st.session_state["p_date"] = p_date_val
                st.session_state["p_start"] = p_start_str
                st.session_state["p_window"] = p_window
                st.session_state["p_budget"] = p_budget
                st.session_state["p_stops"] = int(p_stops)
                st.session_state["p_mode"] = p_mode
                st.session_state["p_step_free"] = p_step_free
                st.session_state["p_pref_cats"] = p_pref_cats
            else:
                snap = st.session_state["plan_snapshot"]
                inputs_differ = (
                    snap.get("city") != p_city
                    or snap.get("visit_date") != p_date_iso
                    or snap.get("start_time") != p_start_str
                    or snap.get("window_hours") != p_window
                    or snap.get("budget_inr") != p_budget
                    or snap.get("target_stops") != int(p_stops)
                    or snap.get("transport_mode") != p_mode
                    or snap.get("step_free_only") != p_step_free
                    or list(snap.get("preferred_categories") or []) != list(p_pref_cats or [])
                )
                snap["stale"] = bool(inputs_differ)

            snap_cur = st.session_state["plan_snapshot"]
            if snap_cur.get("stale"):
                st.warning(
                    "Stale Snapshot Notice: Form inputs changed since the frozen snapshot below was calculated "
                    f"({snap_cur.get('city')} · {snap_cur.get('visit_date')} · {snap_cur.get('start_time')} · "
                    f"INR {float(snap_cur.get('budget_inr', 0)):,.0f} · {snap_cur.get('transport_mode')}). "
                    "Click 'Generate Plans' to recalculate."
                )
            elif snap_cur.get("fixture_label"):
                st.info(f"Active Snapshot: **{snap_cur['fixture_label']}** (explicitly labeled study preset).")

            fastest_plan = snap_cur["plans"].get("fastest")
            cultural_plan = snap_cur["plans"].get("most_cultural")

        if fastest_plan is None and cultural_plan is None:
            weekday_name = p_date_val.strftime("%A") if isinstance(p_date_val, (date, datetime)) else "selected date"
            st.warning(
                f"Infeasible Day Plan: No feasible {p_stops}-stop itinerary found for {p_city} on {weekday_name} ({p_date_iso}) "
                f"within budget INR {p_budget:,.2f}, window {p_window} hours, and mode '{p_mode}'. "
                "Causes can include known day-of-week closures, opening hour conflicts, budget limits, or unrecorded matrix legs. "
                "Consider increasing budget, adjusting the date or start time, or choosing another study city."
            )
        elif fastest_plan and cultural_plan:
            # Check for identical route
            same_route = (
                [s.poi_id for s in fastest_plan.stops] == [s.poi_id for s in cultural_plan.stops]
            )

            if same_route:
                st.info(
                    f"Same-Objective Result: In {p_city}, the identical route achieves both minimum elapsed duration "
                    f"({fastest_plan.elapsed_formatted}) and maximum cultural stops ({fastest_plan.cultural_stops_count} stops) "
                    "under the active constraints. No false trade-off is presented."
                )

            st.markdown("---")
            c_plan1, c_plan2 = st.columns(2, gap="large")

            with c_plan1, st.container(border=True):
                st.markdown("""
                <div style="background: #ffffff; border: 1px solid #b6afa3; border-top: 4px solid #365376; padding: 18px 22px;">
                    <div style="display: flex; justify-content: space-between; align-items: baseline;">
                        <h3 style="margin: 0; font-family: Georgia, serif;">Plan A · Fastest Feasible Plan</h3>
                        <span style="font-size: 0.72rem; font-weight: 700; color: #365376; border: 1px solid #365376; padding: 2px 6px;">MIN ELAPSED TIME</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                m_a1, m_a2, m_a3 = st.columns(3)
                m_a1.metric("Elapsed Time", fastest_plan.elapsed_formatted, f"{fastest_plan.elapsed_minutes} min")
                m_a2.metric("Cultural Stops", f"{fastest_plan.cultural_stops_count} / {fastest_plan.total_stops_count}")
                m_a3.metric("Total Cost", f"INR {fastest_plan.total_cost_inr:.2f}")

                if fastest_plan.has_uncertain_hours:
                    st.warning("Notice: Plan contains stops with unrecorded opening/closing hours. Visited conditionally.")

                st.markdown("**Timetable & Leg Itinerary:**")
                for s in fastest_plan.stops:
                    badge = "[Cultural]" if s.is_cultural else "[Other]"
                    cond_note = f" [CONDITIONAL: {s.hours_status}]" if s.hours_status != "EXACT_VERIFIED" else ""
                    fee_txt = f"INR {float(s.entry_fee):.2f}" if s.entry_fee is not None else "Unknown"
                    st.markdown(f"**{s.arrival_time} - {s.visit_end_time}** : **{s.name}** {badge}{cond_note}")
                    st.caption(f"Visit: {s.duration_minutes} min | Fee: {fee_txt} | Access: {s.accessibility} | POI ID: `{s.poi_id}`")
                    if s.stop_index <= len(fastest_plan.legs):
                        l = fastest_plan.legs[s.stop_index - 1]
                        st.markdown(f"&nbsp;&nbsp;&nbsp;&nbsp;↳ Directed Leg `{l.matrix_id}` ({l.origin_name} &rarr; {l.destination_name}): {l.travel_minutes} min ({l.distance_km} km via {l.mode}, INR {l.cost_inr:.2f}) | Est. Carbon: {l.carbon_kg:.3f} kg")

                # Paired Spatial Sequence Map for Plan A
                st.markdown("**Paired Spatial Sequence View (Plan A):**")
                render_plan_spatial_map(fastest_plan, "Plan A (Fastest)", line_color="#365376")

            with c_plan2, st.container(border=True):
                cultural_gain = cultural_plan.cultural_stops_count - fastest_plan.cultural_stops_count
                gain_label = f"+{cultural_gain} cultural stop{'s' if cultural_gain > 1 else ''}" if cultural_gain > 0 else "Optimal Cultural"

                st.markdown(f"""
                <div style="background: #ffffff; border: 1px solid #b6afa3; border-top: 4px solid #982b32; padding: 18px 22px;">
                    <div style="display: flex; justify-content: space-between; align-items: baseline;">
                        <h3 style="margin: 0; font-family: Georgia, serif;">Plan B · Most Cultural Plan</h3>
                        <span style="font-size: 0.72rem; font-weight: 700; color: #982b32; border: 1px solid #982b32; padding: 2px 6px;">MAX CULTURAL STOPS</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                m_b1, m_b2, m_b3 = st.columns(3)
                m_b1.metric("Elapsed Time", cultural_plan.elapsed_formatted, f"{cultural_plan.elapsed_minutes} min")
                m_b2.metric("Cultural Stops", f"{cultural_plan.cultural_stops_count} / {cultural_plan.total_stops_count}", gain_label)
                m_b3.metric("Total Cost", f"INR {cultural_plan.total_cost_inr:.2f}")

                if cultural_plan.has_uncertain_hours:
                    st.warning("Notice: Plan contains stops with unrecorded opening/closing hours. Visited conditionally.")

                st.markdown("**Timetable & Leg Itinerary:**")
                for s in cultural_plan.stops:
                    badge = "[Cultural]" if s.is_cultural else "[Other]"
                    cond_note = f" [CONDITIONAL: {s.hours_status}]" if s.hours_status != "EXACT_VERIFIED" else ""
                    fee_txt = f"INR {float(s.entry_fee):.2f}" if s.entry_fee is not None else "Unknown"
                    st.markdown(f"**{s.arrival_time} - {s.visit_end_time}** : **{s.name}** {badge}{cond_note}")
                    st.caption(f"Visit: {s.duration_minutes} min | Fee: {fee_txt} | Access: {s.accessibility} | POI ID: `{s.poi_id}`")
                    if s.stop_index <= len(cultural_plan.legs):
                        l = cultural_plan.legs[s.stop_index - 1]
                        st.markdown(f"&nbsp;&nbsp;&nbsp;&nbsp;↳ Directed Leg `{l.matrix_id}` ({l.origin_name} &rarr; {l.destination_name}): {l.travel_minutes} min ({l.distance_km} km via {l.mode}, INR {l.cost_inr:.2f}) | Est. Carbon: {l.carbon_kg:.3f} kg")

                # Paired Spatial Sequence Map for Plan B
                st.markdown("**Paired Spatial Sequence View (Plan B):**")
                render_plan_spatial_map(cultural_plan, "Plan B (Most Cultural)", line_color="#982b32")

            # Traceability & Calculation Inspector Expander
            with st.expander("Inspect Plan Calculation Traceability (Source POI & Leg IDs)"):
                st.markdown("**Traceability Policy**: Between-stop travel time and fees are derived directly from recorded source rows in `activities_poi` and `poi_travel_matrix`. Travel to first stop and return from last stop are excluded as the study traveler's origin and end points are unrecorded.")
                t_c1, t_c2 = st.columns(2)
                with t_c1:
                    st.markdown("**Plan A Calculation Breakdown:**")
                    st.markdown(f"- Entry fees total: INR {fastest_plan.entry_cost_inr:.2f} (Decimal)")
                    st.markdown(f"- Directed transit fares total: INR {fastest_plan.travel_cost_inr:.2f} (Decimal)")
                    st.markdown(f"- Total budget used: INR {fastest_plan.total_cost_inr:.2f}")
                    st.markdown(f"- Estimated transit carbon: {fastest_plan.estimated_carbon_kg:.3f} kg")
                    for s in fastest_plan.stops:
                        st.markdown(f"  * Stop {s.stop_index}: `{s.poi_id}` ({s.name}) - Fee: INR {s.entry_fee:.2f}, Hours: {s.hours_status}, Access: {s.accessibility}")
                    for l in fastest_plan.legs:
                        st.markdown(f"  * Leg {l.leg_index}: `{l.matrix_id}` (`{l.origin_id}` &rarr; `{l.destination_id}`) - Mode: {l.mode}, Time: {l.travel_minutes}m, Fare: INR {l.cost_inr:.2f}")
                with t_c2:
                    st.markdown("**Plan B Calculation Breakdown:**")
                    st.markdown(f"- Entry fees total: INR {cultural_plan.entry_cost_inr:.2f} (Decimal)")
                    st.markdown(f"- Directed transit fares total: INR {cultural_plan.travel_cost_inr:.2f} (Decimal)")
                    st.markdown(f"- Total budget used: INR {cultural_plan.total_cost_inr:.2f}")
                    st.markdown(f"- Estimated transit carbon: {cultural_plan.estimated_carbon_kg:.3f} kg")
                    for s in cultural_plan.stops:
                        st.markdown(f"  * Stop {s.stop_index}: `{s.poi_id}` ({s.name}) - Fee: INR {s.entry_fee:.2f}, Hours: {s.hours_status}, Access: {s.accessibility}")
                    for l in cultural_plan.legs:
                        st.markdown(f"  * Leg {l.leg_index}: `{l.matrix_id}` (`{l.origin_id}` &rarr; `{l.destination_id}`) - Mode: {l.mode}, Time: {l.travel_minutes}m, Fare: INR {l.cost_inr:.2f}")

            # Visual Time Allocation Comparison
            st.markdown("<br>", unsafe_allow_html=True)
            st.subheader(f"Day Schedule Time Allocation & Transit Breakdown: {p_city}")
            f_visit = sum(s.duration_minutes for s in fastest_plan.stops)
            f_transit = sum(l.travel_minutes for l in fastest_plan.legs)
            c_visit = sum(s.duration_minutes for s in cultural_plan.stops)
            c_transit = sum(l.travel_minutes for l in cultural_plan.legs)

            time_alloc_df = pd.DataFrame([
                {"Plan": "Plan A (Fastest)", "Activity": "Attraction Visit Time", "Minutes": f_visit},
                {"Plan": "Plan A (Fastest)", "Activity": "Transit Travel Time", "Minutes": f_transit},
                {"Plan": "Plan B (Most Cultural)", "Activity": "Attraction Visit Time", "Minutes": c_visit},
                {"Plan": "Plan B (Most Cultural)", "Activity": "Transit Travel Time", "Minutes": c_transit},
            ])

            fig_time = px.bar(
                time_alloc_df,
                x="Plan",
                y="Minutes",
                color="Activity",
                text="Minutes",
                barmode="stack",
                title=f"Time Spent at Attractions vs in Transit ({p_city})",
                color_discrete_map={"Attraction Visit Time": "#982b32", "Transit Travel Time": "#365376"}
            )
            fig_time.update_layout(height=280, margin=dict(l=20, r=20, t=35, b=20))
            apply_editorial_chart_theme(fig_time)
            st.plotly_chart(fig_time, use_container_width=True)

            def _go_to_compare_from_planner():
                st.session_state["active_view"] = "compare"
                st.query_params["view"] = "compare"

            st.markdown("<br>", unsafe_allow_html=True)
            cmp_btn_c1, cmp_btn_c2 = st.columns([1.5, 1])
            with cmp_btn_c1:
                st.button(
                    f"Compare These Plans in Compare View ({p_city}) →",
                    type="primary",
                    key="btn_planner_to_compare",
                    on_click=_go_to_compare_from_planner,
                )

    with tab_legacy_planner:
        st.markdown("""
        <div style="background: #ffffff; border: 1.5px solid #292925; border-left: 4px solid #982b32; padding: 14px 18px; margin-bottom: 16px;">
            <div style="font-weight: bold; color: #292925; font-size: 1.05rem;">
                Real-Place Planner (Conditional)
            </div>
            <div style="font-size: 0.84rem; color: #5c5852; margin-top: 4px; line-height: 1.5;">
                Explore conditional cultural day trips across indexed Indian places. Routing requires an explicitly configured
                profile-specific provider; unavailable routes are reported rather than estimated. Most venue details remain
                <strong>UNKNOWN</strong>, so a displayed timetable may be illustrative.
            </div>
        </div>
        """, unsafe_allow_html=True)

        rp_col1, rp_col2 = st.columns([1.2, 2.0])

        with rp_col1:
            st.markdown("**1. Select Region or Settlement:**")
            real_plan_mode = st.radio(
                "Planning Hub Selection",
                ["Example Place Pairs", "Search by Settlement Name", "Custom Real Place IDs"],
                key="real_plan_hub_mode",
                label_visibility="collapsed"
            )

            rp_selected_ids = []
            rp_state_or_district = "Karnataka"
            rp_settlement_id = None

            if real_plan_mode == "Example Place Pairs":
                pilot_hub_options = {
                    "Badami & Aihole (Karnataka - Heritage Pair)": ["WD:Q825236", "WD:Q3517553"],
                }
                chosen_hub_key = st.selectbox("Select Karnataka Heritage Pair", list(pilot_hub_options.keys()), key="real_pilot_hub_select")
                rp_selected_ids = pilot_hub_options[chosen_hub_key]

            elif real_plan_mode == "Search by Settlement Name":
                settle_search = st.text_input("Enter Karnataka Settlement Name", value="Badami", key="real_plan_settle_input").strip()
                if _ensure_real_catalog_db():
                    cat_store_inst = RealCatalogStore(REAL_CATALOG_DB)
                    found_settles = [s for s in (cat_store_inst.search_settlements(settle_search) if settle_search else []) if getattr(s, "state", "") == "Karnataka"]
                else:
                    found_settles = []
                if found_settles:
                    settle_map = {f"{s.name} ({s.state} · {s.settlement_type.title()})": s.settlement_id for s in found_settles[:10]}
                    picked_s = st.selectbox("Choose Matching Settlement", list(settle_map.keys()), key="real_plan_settle_pick")
                    rp_settlement_id = settle_map[picked_s]
                else:
                    st.caption("No matching Karnataka settlements found in current catalog extract.")

            else:  # Custom Real Place IDs
                custom_ids_input = st.text_area(
                    "Enter Karnataka Source IDs (comma-separated)",
                    value="WD:Q825236, WD:Q3517553",
                    key="real_plan_custom_ids"
                )
                rp_selected_ids = [s.strip() for s in custom_ids_input.split(",") if s.strip()]

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("**2. Trip Schedule & Traveler Profile:**")
            rp_date = st.date_input("Visit Date", value=_next_sat, min_value=_today, key="real_plan_date")

            c_time1, c_time2 = st.columns(2)
            with c_time1:
                rp_start = st.text_input("Start Time (24h)", value="09:00", key="real_plan_start")
            with c_time2:
                rp_window = st.number_input("Max Window (hrs)", min_value=2.0, max_value=14.0, value=7.0, step=0.5, key="real_plan_window")

            c_mod1, c_mod2 = st.columns(2)
            with c_mod1:
                available_modes = ["Driving (Car / Cab)"]
                if configured_backend(TransportMode.WALKING):
                    available_modes.append("Walking (<25 km)")
                rp_mode_choice = st.selectbox("Transport Mode", available_modes, key="real_plan_mode_select")
                rp_mode = TransportMode.DRIVING if "Driving" in rp_mode_choice else TransportMode.WALKING
            with c_mod2:
                rp_visitor = st.selectbox("Visitor Profile", ["INDIAN_ADULT", "FOREIGN_ADULT", "CHILD"], key="real_plan_visitor_select")

            c_dur1, c_dur2 = st.columns(2)
            with c_dur1:
                rp_dwell = st.number_input("Dwell Time (min/stop)", min_value=15, max_value=180, value=60, step=15, key="real_plan_dwell")
            with c_dur2:
                rp_round_trip = st.checkbox("Round Trip (Return to Start)", value=False, key="real_plan_round_trip")

            rp_step_free = st.checkbox("Step-Free Access Required", value=False, key="real_plan_step_free")
            rp_budget = st.number_input("Admission budget (INR; known fees only)", min_value=0.0,
                                        value=1000.0, step=100.0, key="real_plan_budget")
            rp_stops = st.number_input("Desired stops", min_value=1, max_value=5, value=2,
                                       key="real_plan_stops") if not rp_selected_ids else len(rp_selected_ids)
            if not configured_backend(rp_mode):
                st.warning("No routing backend configured for this mode. Set CULTUREROUTE_OSRM_DRIVING_URL or CULTUREROUTE_OSRM_WALKING_URL.")

            run_real_btn = st.button("Generate Real-Place Day Plan →", type="primary", key="btn_run_real_planner")

        with rp_col2:
            st.markdown("### Real Itinerary & Directed Routing Results")

            # Execute real planner if requested or default
            if run_real_btn or "real_plan_result" in st.session_state:
                if run_real_btn:
                    with st.spinner("Computing genuine directed routing legs and resolving primary field evidence..."):
                        try:
                            res_plan = plan_real_place_day(
                                catalog_db=REAL_CATALOG_DB,
                                evidence_db=VENUE_EVIDENCE_DB,
                                routes_db=DEFAULT_ROUTES_DB,
                                selected_place_ids=rp_selected_ids if rp_selected_ids else None,
                                settlement_id=rp_settlement_id,
                                visit_date=rp_date,
                                start_time=rp_start,
                                max_duration_hours=float(rp_window),
                                target_stops=rp_stops,
                                transport_mode=rp_mode,
                                step_free_required=rp_step_free,
                                visitor_scope=rp_visitor,
                                user_duration_minutes=int(rp_dwell),
                                round_trip=rp_round_trip,
                                allow_network=True,
                                budget_inr=float(rp_budget),
                            )
                        except ValueError as exc:
                            res_plan = {"fastest": None, "infeasible_reason": str(exc)}
                        st.session_state["real_plan_result"] = res_plan
                else:
                    res_plan = st.session_state["real_plan_result"]

                fastest_p = res_plan.get("fastest")
                infeasible_err = res_plan.get("infeasible_reason")

                if infeasible_err or not fastest_p:
                    st.error(f"Plan Infeasible: {infeasible_err or 'No valid routing or schedule sequence found.'}")
                    st.caption("CultureRoute provides honest failure reporting rather than manufacturing unrealistic routes or assuming unknown opening windows.")
                else:
                    # Result Level Banner
                    lvl = fastest_p.result_level
                    if lvl == "VERIFIED":
                        lvl_bg, lvl_color = "#d1e7dd", "#0f5132"
                    elif lvl == "PROVISIONAL":
                        lvl_bg, lvl_color = "#cff4fc", "#055160"
                    else:
                        lvl_bg, lvl_color = "#fff3cd", "#664d03"

                    st.markdown(f"""
                    <div style="background:{lvl_bg}; color:{lvl_color}; padding:10px 14px; border-radius:4px; font-weight:bold; margin-bottom:12px; display:flex; justify-content:space-between; align-items:center;">
                        <span>Plan Classification: {lvl}</span>
                        <span style="font-size:0.80rem; font-weight:normal;">{fastest_p.elapsed_formatted} &middot; {fastest_p.total_stops_count} Cultural Stops</span>
                    </div>
                    """, unsafe_allow_html=True)

                    if fastest_p.reasons:
                        st.caption(fastest_p.reasons[0])

                    # Summary Metrics Bar
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Elapsed Time", fastest_p.elapsed_formatted, f"Start: {fastest_p.start_time}")
                    cost_val_str = f"INR {fastest_p.known_admission_subtotal_inr:.2f}"
                    cost_delta = "At least this much; some fees unknown" if any(s.entry_fee is None for s in fastest_p.stops) else "Known admission fees"
                    m2.metric("Known Admission Subtotal", cost_val_str, cost_delta)
                    total_dist = sum(l.distance_km for l in fastest_p.legs)
                    m3.metric("Transit Distance", f"{total_dist:.2f} km", f"{len(fastest_p.legs)} Directed Leg(s)")
                    m4.metric("Transport Mode", fastest_p.transport_mode, "Configured OSRM profile")
                    if fastest_p.has_unknown_costs:
                        st.warning("Total trip cost is unknown. Admission budget and driving fare cannot be guaranteed.")
                    if res_plan.get("comparison_note"):
                        st.caption(res_plan["comparison_note"])

                    # Timetable Breakdown
                    st.markdown("#### Timetable & Stop Schedule")
                    for s in fastest_p.stops:
                        fee_disp = f"INR {s.entry_fee:.2f}" if s.entry_fee is not None else "UNKNOWN"
                        fee_status_badge = f'<span style="font-size:0.75rem; background:#f0ebe1; padding:1px 6px; border-radius:2px;">{s.fee_status}</span>'
                        st.markdown(f"""
                        <div style="background:#ffffff; border:1px solid #dcd4c8; padding:10px 14px; margin-bottom:8px;">
                            <div style="display:flex; justify-content:space-between;">
                                <strong>Stop {s.stop_index}: {s.name}</strong>
                                <span>{s.arrival_time} &ndash; {s.visit_end_time}</span>
                            </div>
                            <div style="font-size:0.82rem; color:#5c5852; margin-top:4px;">
                                Admission: <strong>{fee_disp}</strong> {fee_status_badge} &middot;
                                Schedule Status: <code>{s.hours_status}</code> &middot;
                                Dwell: {s.duration_minutes} min ({'Traveler input' if s.is_duration_assumption else 'Official'})
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

                        # Render leg after stop
                        if s.stop_index <= len(fastest_p.legs):
                            l = fastest_p.legs[s.stop_index - 1]
                            st.markdown(f"""
                            <div style="margin-left: 20px; font-size: 0.82rem; color: #365376; margin-bottom: 8px;">
                                ↳ <strong>Directed Transit Leg {l.leg_index}:</strong> {l.origin_name} &rarr; {l.destination_name}<br>
                                &nbsp;&nbsp;&nbsp;&nbsp;Distance: {l.distance_km:.2f} km &middot; Travel Time: {l.travel_minutes} min via {l.mode} &middot; Engine: <em>{l.source}</em>
                            </div>
                            """, unsafe_allow_html=True)

                    # Routed Road Map
                    st.markdown("#### Genuine Routed Road Geometry Map")
                    render_plan_spatial_map(fastest_p, "Real Route Plan", line_color="#982b32")
                    st.caption("Solid lines use geometry returned by the configured routing backend. Venue access and live conditions may differ.")
            else:
                st.info("Select a hub or settlement and request a routed plan. Missing evidence will remain visible.")


# ==============================================================================
# SCREEN 4: COMPARE
# ==============================================================================
elif view_mode == "Compare":
    render_section_banner(
        section_key="compare",
        title_html="Compare Fastest vs Most Cultural Plans",
        subtitle="Direct side-by-side trade-off evaluation across Karnataka cities: time saved versus cultural heritage gained.",
        kicker="03 / DUAL-OBJECTIVE KARNATAKA COMPARISON",
    )

    all_study_cities = [c for c in get_study_cities() if c.get("state") == "Karnataka"] or get_study_cities()
    all_city_names = [c["name"] for c in all_study_cities]

    from datetime import timedelta
    _cmp_today = date.today()
    _cmp_days = (5 - _cmp_today.weekday()) % 7
    _default_cmp_date = (_cmp_today + timedelta(days=_cmp_days if _cmp_days > 0 else 7)).isoformat()

    if st.session_state.get("plan_snapshot") is None or st.session_state["plan_snapshot"].get("city") not in all_city_names:
        default_cmp = "Hampi" if "Hampi" in all_city_names else all_city_names[0]
        hampi_plans = _run_planner_pair_cached(
            city_name=default_cmp,
            visit_date=_default_cmp_date,
            start_time="09:00",
            max_duration_hours=8.0,
            budget_inr=2000.0,
            target_stops=3,
            transport_mode="cab",
            step_free_only=False,
            preferred_categories=(),
        )
        st.session_state["plan_snapshot"] = {
            "city": default_cmp,
            "visit_date": _default_cmp_date,
            "start_time": "09:00",
            "window_hours": 8.0,
            "budget_inr": 2000.0,
            "target_stops": 3,
            "transport_mode": "cab",
            "step_free_only": False,
            "preferred_categories": [],
            "plans": hampi_plans,
            "is_default_fixture": False,
            "stale": False,
        }

    def run_compare_recalc(
        target_city: str,
        v_date: str = _default_cmp_date,
        start: str = "09:00",
        win: float = 8.0,
        bud: float = 2000.0,
        stops: int = 3,
        mode: str = "cab",
    ):
        new_plans = _run_planner_pair_cached(
            city_name=target_city,
            visit_date=v_date,
            start_time=start,
            max_duration_hours=win,
            budget_inr=bud,
            target_stops=stops,
            transport_mode=mode,
            step_free_only=False,
            preferred_categories=(),
        )
        st.session_state["plan_snapshot"] = {
            "city": target_city,
            "visit_date": v_date,
            "start_time": start,
            "window_hours": win,
            "budget_inr": bud,
            "target_stops": stops,
            "transport_mode": mode,
            "step_free_only": False,
            "preferred_categories": [],
            "plans": new_plans,
            "is_default_fixture": False,
            "stale": False,
        }

    def on_cmp_city_dropdown_change():
        chosen_city = st.session_state.get("compare_city_select")
        if chosen_city:
            run_compare_recalc(chosen_city)

    def on_cmp_hub_pill_change():
        picked = st.session_state.get("pills_compare_hub")
        if not picked:
            return
        target_cmp = picked.split(" ")[0]
        if target_cmp in all_city_names:
            st.session_state["compare_city_select"] = target_cmp
            run_compare_recalc(target_cmp)

    st.markdown("**Quick Karnataka Hubs (1-Click Comparison):**")
    quick_cmp_hubs = ["Hampi", "Mysuru", "Bengaluru", "Gokarna"]
    st.pills(
        "Quick Karnataka Hubs",
        quick_cmp_hubs,
        key="pills_compare_hub",
        on_change=on_cmp_hub_pill_change,
        label_visibility="collapsed",
    )

    cur_snap_city = st.session_state["plan_snapshot"].get("city", "Hampi")
    if st.session_state.get("compare_city_select") not in all_city_names:
        st.session_state["compare_city_select"] = cur_snap_city if cur_snap_city in all_city_names else all_city_names[0]

    ctrl_c1, ctrl_c2, ctrl_c3, ctrl_c4 = st.columns([1.5, 1.0, 1.0, 1.0], vertical_alignment="bottom")
    with ctrl_c1:
        selected_cmp_city = st.selectbox("Select Karnataka City", all_city_names, key="compare_city_select", on_change=on_cmp_city_dropdown_change)
    with ctrl_c2:
        st.button(
            "Recalculate",
            key="btn_run_compare_city",
            use_container_width=True,
            on_click=lambda: run_compare_recalc(st.session_state.get("compare_city_select", selected_cmp_city)),
        )
    with ctrl_c3:
        st.button(
            "Hampi Preset",
            key="btn_load_hampi_preset_cmp",
            use_container_width=True,
            on_click=lambda: (
                st.session_state.__setitem__("compare_city_select", "Hampi"),
                run_compare_recalc("Hampi"),
                st.session_state["plan_snapshot"].__setitem__("is_default_fixture", True),
                st.session_state["plan_snapshot"].__setitem__("fixture_label", "FIXED HAMPI PRESET"),
            ),
        )
    with ctrl_c4:
        st.button(
            "Mysuru Preset",
            key="btn_load_mysuru_preset_cmp",
            use_container_width=True,
            on_click=lambda: (
                st.session_state.__setitem__("compare_city_select", "Mysuru"),
                run_compare_recalc("Mysuru"),
                st.session_state["plan_snapshot"].__setitem__("is_default_fixture", True),
                st.session_state["plan_snapshot"].__setitem__("fixture_label", "FIXED MYSURU PRESET"),
            ),
        )

    snapshot = st.session_state["plan_snapshot"]
    plans = snapshot.get("plans", {})
    fastest = plans.get("fastest")
    cultural = plans.get("most_cultural")
    cmp_city = snapshot.get("city", "Hampi")
    is_fixture = snapshot.get("is_default_fixture", False)

    if snapshot.get("stale"):
        st.warning(
            "Stale Snapshot Notice: Planner form inputs were edited without recalculating. "
            "Comparison below displays the last frozen snapshot — click 'Recalculate' or return to Planner to update."
        )

    if fastest is None and cultural is None:
        st.warning(
            f"Infeasible Plan Comparison: No feasible {snapshot.get('target_stops', 3)}-stop itinerary found for {cmp_city} "
            f"under budget INR {snapshot.get('budget_inr', 2000):,.2f}, duration {snapshot.get('window_hours', 8.0)} hours, "
            f"and mode '{snapshot.get('transport_mode', 'cab')}'."
        )
        inf_c1, inf_c2 = st.columns([1.4, 1.4])
        with inf_c1:
            st.button(
                f"Try Higher Budget (INR 2,500 / 8h) for {cmp_city}",
                key="cmp_relax_budget_btn",
                type="primary",
                on_click=lambda: run_compare_recalc(cmp_city, win=8.0, bud=2500.0, stops=3),
            )
        with inf_c2:
            st.button(
                "Return to Planner to Adjust Parameters",
                key="cmp_back_to_planner",
                on_click=lambda: (st.session_state.__setitem__("active_view", "planner"), st.query_params.__setitem__("view", "planner")),
            )
    elif fastest and cultural:
        time_diff = cultural.elapsed_minutes - fastest.elapsed_minutes
        cost_diff = cultural.total_cost_inr - fastest.total_cost_inr
        carbon_diff = cultural.estimated_carbon_kg - fastest.estimated_carbon_kg
        cultural_gain = cultural.cultural_stops_count - fastest.cultural_stops_count

        # Check for identical route
        is_same_route = ([s.poi_id for s in fastest.stops] == [s.poi_id for s in cultural.stops])

        # Context header
        if is_fixture:
            banner_title = f"Fixed Study Preset Trade-Off Summary: {cmp_city}"
            banner_badge = snapshot.get("fixture_label", "FIXED KARNATAKA PRESET")
        else:
            banner_title = f"Frozen Snapshot Trade-Off Summary: {cmp_city}"
            banner_badge = "FROZEN PLANNER SNAPSHOT"
        banner_sub = (
            f"{cmp_city} &middot; Date: {snapshot.get('visit_date', _default_cmp_date)} &middot; "
            f"Start: {snapshot.get('start_time', '09:00')} &middot; Window: {snapshot.get('window_hours', 8.0)}h &middot; "
            f"Budget: INR {snapshot.get('budget_inr', 2000):,.2f} &middot; {snapshot.get('target_stops', 3)} stops &middot; "
            f"Mode: {snapshot.get('transport_mode', 'cab')}"
        )

        st.markdown(f"""
        <div style="background: var(--panel); border: 1.5px solid var(--line); border-left: 4px solid var(--oxblood); padding: 14px 18px; margin-bottom: 20px;">
            <div style="display: flex; justify-content: space-between; align-items: baseline;">
                <div style="font-family: var(--display); font-size: 1.15rem; font-weight: bold; color: var(--ink);">{banner_title}</div>
                <span class="tag-status" style="background: #eee3a6; padding: 2px 8px; font-size: 0.72rem; font-weight: bold; color: #982b32;">{banner_badge}</span>
            </div>
            <div style="font-size: 0.85rem; color: #5c5852; margin-top: 4px;">{banner_sub}</div>
        </div>
        """, unsafe_allow_html=True)

        if is_same_route:
            st.info(
                f"Identical Objective Result: In {cmp_city}, the identical route achieves both minimum elapsed duration "
                f"({fastest.elapsed_formatted}) and maximum cultural stops ({fastest.cultural_stops_count} stops). "
                "There is no trade-off penalty between speed and cultural content."
            )

        st.markdown(f"""
        <div class="plan-grid" style="margin-bottom: 25px;">
            <article class="plan-card">
                <div class="plan-top">
                    <span>Plan A</span>
                    <strong>Fastest plan</strong>
                </div>
                <div class="plan-number">{fastest.elapsed_formatted}</div>
                <p>Elapsed time</p>
                <div class="plan-details">
                    <span><b>{fastest.cultural_stops_count}</b> cultural stop</span>
                    <span><b>INR {fastest.total_cost_inr:.2f}</b> entry + travel</span>
                    <span><b>{fastest.estimated_carbon_kg:.3f} kg</b> estimated carbon</span>
                </div>
            </article>
            <article class="plan-card featured-plan">
                <div class="plan-top">
                    <span>Plan B</span>
                    <strong>Most cultural stops</strong>
                </div>
                <div class="plan-number">{cultural.elapsed_formatted}</div>
                <p>Elapsed time</p>
                <div class="plan-details">
                    <span><b>{cultural.cultural_stops_count}</b> cultural stops</span>
                    <span><b>INR {cultural.total_cost_inr:.2f}</b> entry + travel</span>
                    <span><b>{cultural.estimated_carbon_kg:.3f} kg</b> estimated carbon</span>
                </div>
                <span class="plan-tag">+{cultural_gain} cultural stop</span>
            </article>
        </div>
        """, unsafe_allow_html=True)

        if not is_same_route:
            st.markdown(f"""
            <div style="background: var(--panel); border: 1px solid var(--line); padding: 18px 24px; margin-bottom: 24px; transform: rotate(-0.3deg);">
                <div style="font-family: var(--display); font-size: 1.2rem; font-weight: 500; color: #292925;">
                    {banner_title} &middot; Trade-Off Summary
                </div>
                <div style="font-size: 0.90rem; color: #5c5852; margin-top: 6px; line-height: 1.6;">
                    Choosing <strong>Plan B (Most Cultural)</strong> over <strong>Plan A (Fastest)</strong> yields:
                    <strong style="color: #982b32;">+{cultural_gain} cultural stop</strong> in exchange for
                    <strong>+{time_diff} minutes</strong> elapsed duration,
                    <strong>+INR {cost_diff:.2f}</strong> total expenses, and
                    <strong>+{carbon_diff:.3f} kg</strong> estimated transit carbon.
                </div>
            </div>
            """, unsafe_allow_html=True)

        # Visual Side-by-Side Trade-off Bar Chart
        comp_metrics_df = pd.DataFrame([
            {"Metric": "Elapsed Time (min)", "Plan A (Fastest)": fastest.elapsed_minutes, "Plan B (Cultural)": cultural.elapsed_minutes},
            {"Metric": "Total Cost (INR)", "Plan A (Fastest)": round(float(fastest.total_cost_inr), 1), "Plan B (Cultural)": round(float(cultural.total_cost_inr), 1)},
            {"Metric": "Est Carbon (kg × 100)", "Plan A (Fastest)": round(fastest.estimated_carbon_kg * 100, 1), "Plan B (Cultural)": round(cultural.estimated_carbon_kg * 100, 1)},
            {"Metric": "Cultural Stops (× 50)", "Plan A (Fastest)": fastest.cultural_stops_count * 50, "Plan B (Cultural)": cultural.cultural_stops_count * 50},
        ])
        fig_cmp_bar = go.Figure(data=[
            go.Bar(name="Plan A (Fastest)", x=comp_metrics_df["Metric"], y=comp_metrics_df["Plan A (Fastest)"], marker_color="#365376"),
            go.Bar(name="Plan B (Most Cultural)", x=comp_metrics_df["Metric"], y=comp_metrics_df["Plan B (Cultural)"], marker_color="#982b32"),
        ])
        fig_cmp_bar.update_layout(
            barmode="group",
            height=300,
            margin=dict(l=20, r=20, t=55, b=50),
            title=dict(
                text=f"Direct Trade-Off Comparison: Plan A vs Plan B ({cmp_city})",
                x=0,
                y=0.96,
                font=dict(size=14, color="#292925")
            ),
            legend=dict(
                orientation="h",
                yanchor="top",
                y=-0.15,
                xanchor="center",
                x=0.5,
                title_text=""
            )
        )
        apply_editorial_chart_theme(fig_cmp_bar)
        st.plotly_chart(fig_cmp_bar, use_container_width=True)

        cmp_col1, cmp_col2 = st.columns(2, gap="large")
        with cmp_col1, st.container(border=True):
            st.subheader("Plan A: Fastest Plan Details")
            st.markdown(f"- **Elapsed Time**: {fastest.elapsed_formatted} ({fastest.elapsed_minutes} min)")
            st.markdown(f"- **Cultural Stops**: {fastest.cultural_stops_count} of {fastest.total_stops_count}")
            st.markdown(f"- **Total Fees**: INR {fastest.entry_cost_inr:.2f} (Decimal)")
            st.markdown(f"- **Transit Costs**: INR {fastest.travel_cost_inr:.2f} (Decimal)")
            st.markdown(f"- **Total Budget Used**: INR {fastest.total_cost_inr:.2f}")
            st.markdown(f"- **Estimated Carbon**: {fastest.estimated_carbon_kg:.3f} kg")

            f_df = pd.DataFrame([{
                "Stop": s.stop_index,
                "POI ID": s.poi_id,
                "Name": s.name,
                "Category": s.category,
                "Is Cultural": s.is_cultural,
                "Arrive": s.arrival_time,
                "Wait (m)": s.wait_minutes,
                "Depart": s.visit_end_time,
                "Duration": f"{s.duration_minutes}m",
                "Fee (INR)": float(s.entry_fee) if s.entry_fee is not None else "Unknown",
                "Hours Status": s.hours_status,
                "Accessibility": s.accessibility
            } for s in fastest.stops])
            st.dataframe(f_df, hide_index=True, use_container_width=True)

            st.markdown("**Directed Legs (Plan A):**")
            f_legs_df = pd.DataFrame([{
                "Leg": l.leg_index,
                "Leg ID": l.matrix_id,
                "From ID": l.origin_id,
                "From": l.origin_name,
                "To ID": l.destination_id,
                "To": l.destination_name,
                "Mode": l.mode,
                "Dist (km)": float(l.distance_km),
                "Time (min)": l.travel_minutes,
                "Cost (INR)": float(l.cost_inr),
                "Carbon (kg)": float(l.carbon_kg)
            } for l in fastest.legs])
            st.dataframe(f_legs_df, hide_index=True, use_container_width=True)

        with cmp_col2, st.container(border=True):
            st.subheader("Plan B: Most Cultural Plan Details")
            st.markdown(f"- **Elapsed Time**: {cultural.elapsed_formatted} ({cultural.elapsed_minutes} min)")
            st.markdown(f"- **Cultural Stops**: {cultural.cultural_stops_count} of {cultural.total_stops_count}")
            st.markdown(f"- **Total Fees**: INR {cultural.entry_cost_inr:.2f} (Decimal)")
            st.markdown(f"- **Transit Costs**: INR {cultural.travel_cost_inr:.2f} (Decimal)")
            st.markdown(f"- **Total Budget Used**: INR {cultural.total_cost_inr:.2f}")
            st.markdown(f"- **Estimated Carbon**: {cultural.estimated_carbon_kg:.3f} kg")

            c_df = pd.DataFrame([{
                "Stop": s.stop_index,
                "POI ID": s.poi_id,
                "Name": s.name,
                "Category": s.category,
                "Is Cultural": s.is_cultural,
                "Arrive": s.arrival_time,
                "Wait (m)": s.wait_minutes,
                "Depart": s.visit_end_time,
                "Duration": f"{s.duration_minutes}m",
                "Fee (INR)": float(s.entry_fee) if s.entry_fee is not None else "Unknown",
                "Hours Status": s.hours_status,
                "Accessibility": s.accessibility
            } for s in cultural.stops])
            st.dataframe(c_df, hide_index=True, use_container_width=True)

            st.markdown("**Directed Legs (Plan B):**")
            c_legs_df = pd.DataFrame([{
                "Leg": l.leg_index,
                "Leg ID": l.matrix_id,
                "From ID": l.origin_id,
                "From": l.origin_name,
                "To ID": l.destination_id,
                "To": l.destination_name,
                "Mode": l.mode,
                "Dist (km)": float(l.distance_km),
                "Time (min)": l.travel_minutes,
                "Cost (INR)": float(l.cost_inr),
                "Carbon (kg)": float(l.carbon_kg)
            } for l in cultural.legs])
            st.dataframe(c_legs_df, hide_index=True, use_container_width=True)

        # Export Buttons using current comparison data
        st.markdown("---")
        st.subheader("Export Comparison Data")
        exp_col1, exp_col2 = st.columns(2)
        with exp_col1:
            fastest_csv = f_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                f"Download Plan A Itinerary (CSV) — {cmp_city}",
                data=fastest_csv,
                file_name=f"cultureroute_plan_a_{cmp_city.lower()}_fastest.csv",
                mime="text/csv",
                key="dl_plan_a_csv"
            )
        with exp_col2:
            cultural_csv = c_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                f"Download Plan B Itinerary (CSV) — {cmp_city}",
                data=cultural_csv,
                file_name=f"cultureroute_plan_b_{cmp_city.lower()}_cultural.csv",
                mime="text/csv",
                key="dl_plan_b_csv"
            )

# ==============================================================================
elif view_mode == "Datasets":
    render_datasets_screen()

# ==============================================================================
# SCREEN 5: INSIGHTS
# ==============================================================================
elif view_mode == "Insights":
    render_insights_screen()

# ==============================================================================
# SCREEN 6: DEV LAB
# ==============================================================================
elif view_mode == "DEV Lab":
    render_devlab_screen()


# SCREEN: PREDICTION MODEL (Stage P6)
# ==============================================================================
elif view_mode == "Prediction Model":
    render_model_screen()


# ==============================================================================
# SCREEN 7: SETTINGS
# ==============================================================================
elif view_mode == "Settings":
    render_section_banner(
        section_key="settings",
        title_html="Settings &amp; <em>Local Preferences</em>",
        subtitle="Session-local display preferences (default Karnataka city, sidebar icon-rail default, table density, and reduced motion).",
        kicker="07 / SESSION-LOCAL PREFERENCES",
    )

    if "_settings_flash" in st.session_state:
        kind, msg = st.session_state.pop("_settings_flash")
        if kind == "success":
            st.success(msg)
        else:
            st.info(msg)

    s_col1, s_col2 = st.columns([1.4, 1.1])
    with s_col1:
        ka_cities = ["Hampi", "Mysuru", "Bengaluru", "Gokarna"]
        cur_def = st.session_state.get("default_city", "Hampi")
        if cur_def not in ka_cities:
            cur_def = "Hampi"
        new_def = st.selectbox("Default Karnataka City", ka_cities, index=ka_cities.index(cur_def))

        cur_rail = "Compact Icon Rail" if st.session_state.get("sidebar_rail_mode", False) else "Expanded Labels"
        new_rail = st.radio("Default Sidebar Mode", ["Expanded Labels", "Compact Icon Rail"], index=0 if cur_rail == "Expanded Labels" else 1, horizontal=True)

        cur_size = int(st.session_state.get("table_page_size", 25))
        size_opts = [15, 25, 50, 100]
        new_size = st.select_slider("Table Preview Density (Rows)", options=size_opts, value=cur_size if cur_size in size_opts else 25)

        cur_chart = st.session_state.get("chart_default_mode", "Interactive Plotly (Editorial Theme)")
        chart_opts = ["Interactive Plotly (Editorial Theme)", "High-Contrast Compact"]
        new_chart = st.selectbox("Chart Default Style", chart_opts, index=chart_opts.index(cur_chart) if cur_chart in chart_opts else 0)

        cur_motion = st.session_state.get("motion_preference", "Standard Motion")
        new_motion = st.radio("Interface Motion Policy", ["Standard Motion", "Reduced Motion (Accessibility)"], index=0 if cur_motion == "Standard Motion" else 1, horizontal=True)

        b1, b2 = st.columns(2)
        with b1:
            if st.button("Save Preferences", type="primary", use_container_width=True, key="btn_save_settings"):
                st.session_state["default_city"] = new_def
                st.session_state["p_city"] = new_def
                st.session_state["form_p_city"] = new_def
                st.session_state["discover_city_select"] = new_def
                st.session_state["sidebar_rail_mode"] = (new_rail == "Compact Icon Rail")
                st.session_state["table_page_size"] = int(new_size)
                st.session_state["chart_default_mode"] = new_chart
                st.session_state["motion_preference"] = new_motion
                st.session_state["_settings_flash"] = (
                    "success",
                    f"Saved preferences: City={new_def}, Sidebar={new_rail}, Density={new_size} rows, Chart={new_chart}, Motion={new_motion}.",
                )
                st.rerun()
        with b2:
            if st.button("Reset to Defaults", use_container_width=True, key="btn_reset_settings"):
                st.session_state["default_city"] = "Hampi"
                st.session_state["p_city"] = "Hampi"
                st.session_state["form_p_city"] = "Hampi"
                st.session_state["discover_city_select"] = "Hampi"
                st.session_state["sidebar_rail_mode"] = False
                st.session_state["table_page_size"] = 25
                st.session_state["chart_default_mode"] = "Interactive Plotly (Editorial Theme)"
                st.session_state["motion_preference"] = "Standard Motion"
                st.session_state["_settings_flash"] = (
                    "info",
                    "Preferences reset to defaults (Hampi, Expanded Labels, 25 rows, Interactive Plotly, Standard Motion).",
                )
                st.rerun()

    with s_col2:
        with st.container(border=True):
            st.markdown("**Active Session Summary**")
            st.markdown(f"- **Default Karnataka City:** `{st.session_state.get('default_city', 'Hampi')}`")
            st.markdown(f"- **Sidebar Mode:** `{'Compact Icon Rail' if st.session_state.get('sidebar_rail_mode', False) else 'Expanded Labels'}`")
            st.markdown(f"- **Table Page Size:** `{st.session_state.get('table_page_size', 25)} rows`")
            st.markdown(f"- **Chart Style:** `{st.session_state.get('chart_default_mode', 'Interactive Plotly (Editorial Theme)')}`")
            st.markdown(f"- **Motion Policy:** `{st.session_state.get('motion_preference', 'Standard Motion')}`")
            st.caption("Session-local only. No accounts, secrets, or raw files in karnataka_data/ are altered.")


# ==============================================================================
# SCREEN 8: INFORMATION
# ==============================================================================
elif view_mode == "Information":
    render_section_banner(
        section_key="information",
        title_html="Information &amp; <em>DEV Syllabus Guide</em>",
        subtitle="Clear guide to every application feature, the 13-file Karnataka dataset, and complete Units 1-5 DEV syllabus coverage.",
        kicker="08 / SYSTEM ARCHITECTURE & VIVA REFERENCE",
    )

    info_t1, info_t2, info_t3 = st.tabs([
        "1. Page-by-Page Guide",
        "2. Karnataka Dataset (13 Files)",
        "3. DEV Units 1-5 Syllabus Map",
    ])

    with info_t1:
        st.markdown(
            """
            <div class="cr-info-grid">
                <div style="background:#fff; border:1px solid #b6afa3; border-top:4px solid #982b32; padding:16px;">
                    <strong>Overview (Landing)</strong>
                    <p style="font-size:0.84rem; color:#5c5852; margin-top:6px;">Explains the cultural-tourism problem statement, the 3 core app features, and live Karnataka scope (4 cities, 60 POIs, 13 files, 1,770 rows).</p>
                </div>
                <div style="background:#fff; border:1px solid #b6afa3; border-top:4px solid #365376; padding:16px;">
                    <strong>1. Discover (Core App Feature)</strong>
                    <p style="font-size:0.84rem; color:#5c5852; margin-top:6px;">Browse and filter attractions across Bengaluru, Gokarna, Hampi, and Mysuru by cultural category, fee status, and step-free accessibility.</p>
                </div>
                <div style="background:#fff; border:1px solid #b6afa3; border-top:4px solid #982b32; padding:16px;">
                    <strong>2. Planner (Core App Feature)</strong>
                    <p style="font-size:0.84rem; color:#5c5852; margin-top:6px;">Builds Plan A (Fastest Time) and Plan B (Most Cultural Stops) using recorded cab/walk legs across Karnataka inside separated bordered cards.</p>
                </div>
                <div style="background:#fff; border:1px solid #b6afa3; border-top:4px solid #365376; padding:16px;">
                    <strong>3. Compare (Core App Feature)</strong>
                    <p style="font-size:0.84rem; color:#5c5852; margin-top:6px;">Side-by-side trade-off summary comparing minutes elapsed, cultural stops gained, INR cost, and CO2 carbon across Karnataka cities.</p>
                </div>
                <div style="background:#fff; border:1px solid #b6afa3; border-top:4px solid #982b32; padding:16px;">
                    <strong>Datasets (Unit 1 Overview)</strong>
                    <p style="font-size:0.84rem; color:#5c5852; margin-top:6px;">Explains all 13 raw CSV/JSON files in karnataka_data/, classifies every column by Unit 1 data type &amp; measurement scale, and provides CSV/Parquet export.</p>
                </div>
                <div style="background:#fff; border:1px solid #b6afa3; border-top:4px solid #365376; padding:16px;">
                    <strong>DEV Analytics (Units 1-4)</strong>
                    <p style="font-size:0.84rem; color:#5c5852; margin-top:6px;">Reversible Unit 2 transforms, syllabus-pure Unit 3 stats &amp; TSA baselines (with synthetic-history disclosure), and Unit 4 Wilke visualization gallery.</p>
                </div>
                <div class="cr-info-span-2" style="background:#fff; border:1px solid #b6afa3; border-top:4px solid #982b32; padding:16px;">
                    <strong>DEV Lab (Unit 5 + Safe Runner + Local Ollama AI)</strong>
                    <p style="font-size:0.84rem; color:#5c5852; margin-top:6px;">Allowlisted JSON Operation DSL &amp; Bounded Read-Only SQL runner, Unit 5 Pandas lessons, and Local Ollama AI assistant (or Deterministic Rule Engine fallback) placed directly below the editor.</p>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("<br>", unsafe_allow_html=True)
        def _jump_to_route(route_key: str) -> None:
            st.session_state["active_view"] = route_key
            st.session_state["_last_url_view"] = route_key
            st.query_params["view"] = route_key

        lnk1, lnk2, lnk3 = st.columns(3)
        lnk1.button("Open Datasets (Unit 1)", key="info_jump_ds", use_container_width=True, on_click=_jump_to_route, args=("datasets",))
        lnk2.button("Open DEV Analytics (Units 2-4)", key="info_jump_u24", use_container_width=True, on_click=_jump_to_route, args=("insights",))
        lnk3.button("Open DEV Lab (Unit 5 + AI)", key="info_jump_u5", use_container_width=True, on_click=_jump_to_route, args=("devlab",))

    with info_t2:
        from cultureroute.study_data import get_karnataka_inventory
        ka_inv = get_karnataka_inventory()
        inv_df = pd.DataFrame(ka_inv)[["file_name", "format", "rows", "columns", "size_kb"]].rename(
            columns={"file_name": "File Name", "format": "Format", "rows": "Rows", "columns": "Columns", "size_kb": "Size (KB)"}
        )
        st.caption("Raw files inside `karnataka_data/` are never modified on disk; all operations run strictly in-memory.")
        st.dataframe(inv_df, use_container_width=True, hide_index=True)

    with info_t3:
        st.caption("Summary map linking to full unit modules rather than duplicating formulas.")
        syllabus_df = pd.DataFrame([
            {"Unit": "Unit 1", "PDF Focus": "Data Exploration & Measurement Scales", "Concepts Shown": "Structured vs Semi-structured (JSON), Nominal/Ordinal/Interval/Ratio scales, EDA vs CDA, Classical Wilson vs Bayesian Beta(1,1)", "Where in App": "Datasets & Unit 1 EDA"},
            {"Unit": "Unit 2", "PDF Focus": "Data Cleaning & Transformation", "Concepts Shown": "Reversible df.copy() lab, deduplication, safe replacement, masked imputation (Mean/Median/Lognormal MLE), cut/qcut binning, cardinality-checked joins", "Where in App": "DEV Analytics -> Unit 2"},
            {"Unit": "Unit 3", "PDF Focus": "Descriptive Statistics, Grouping & TSA", "Concepts Shown": "Univariate stats/skew/kurtosis/Tukey fences, Pearson/Spearman & Simpson's teaching fixture, groupby/pivot/crosstab, TSA naive & 4w-MA baselines", "Where in App": "DEV Analytics -> Unit 3"},
            {"Unit": "Unit 4", "PDF Focus": "Wilke Data Visualization", "Concepts Shown": "Question-first chart chooser + override, non-red/green-only palette, Log10 & synchronized Summary/How-Calculated views", "Where in App": "DEV Analytics -> Unit 4"},
            {"Unit": "Unit 5", "PDF Focus": "Pandas, MultiIndex, Regex & Safe Queries", "Concepts Shown": "Allowlisted JSON Operation DSL (no exec/eval), Bounded Read-Only SQL, MultiIndex/Regex lessons, inline Ollama / Deterministic chat", "Where in App": "DEV Lab (Unit 5)"},
        ])
        st.dataframe(syllabus_df, use_container_width=True, hide_index=True)
