"""Stage 3: Teacher-Presentable Dataset Viewer & Unit 1 EDA (Karnataka-Only).

Recomputes inventory directly from read-only `karnataka_data/` files (12 CSV, 1 JSON),
exposes no absolute filesystem paths, puts tables & schemas first, parses JSON
faithfully, provides a semantic Unit 1 field dictionary, and demonstrates guided EDA
distinct from confirmatory classical/Bayesian intervals.
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict, Tuple

import pandas as pd
import plotly.express as px
from scipy import stats
import streamlit as st

from cultureroute.dev_lab import export_dataframe_to_csv, export_dataframe_to_parquet
from cultureroute.folder_explorer import render_folder_explorer
from cultureroute.study_data import (
    KARNATAKA_DIR,
    get_karnataka_inventory,
    load_karnataka_table,
)
from cultureroute.ui_components import apply_editorial_chart_theme, render_section_banner


TABLE_GRAIN_NOTES: Dict[str, str] = {
    "karnataka_cities.csv": "1 row per Karnataka study city (4 indexed cities)",
    "karnataka_attractions_poi.csv": "1 row per curated attraction / POI (15 per city = 60 total)",
    "karnataka_travel_matrix.csv": "1 row per directed origin -> destination travel leg (cab or walk)",
    "karnataka_trips.csv": "1 row per synthetic study trip record",
    "karnataka_itinerary_stops.csv": "1 row per scheduled itinerary stop row",
    "karnataka_user_interactions.csv": "1 row per simulated attraction interaction event",
    "karnataka_events_festivals.csv": "1 row per regional event / festival entry",
    "karnataka_hotels.csv": "1 row per sample accommodation listing",
    "karnataka_airports.csv": "1 row per regional Karnataka airport entry",
    "karnataka_tour_guides.csv": "1 row per sample guide profile",
    "karnataka_real_heritage_places.csv": "1 row per OpenStreetMap heritage anchor (Hampi/Badami belt)",
    "karnataka_real_settlements.csv": "1 row per OpenStreetMap settlement node",
    "karnataka_unesco_sites.json": "1 object per Karnataka UNESCO World Heritage record (semi-structured JSON)",
}


SEMANTIC_FIELD_DICTIONARY: Dict[str, Tuple[str, str, str, str, str]] = {
    # col_name: (meaning, discrete_or_cont, scale, rationale, units_caution)
    "poi_id": ("Unique POI identifier", "Polytomous Categorical", "Nominal", "Arbitrary identifier string", "Identifier — do not compute mean/correlation"),
    "city_id": ("Unique city key", "Polytomous Categorical", "Nominal", "Arbitrary key", "Identifier label only"),
    "city_name": ("City display label", "Polytomous Categorical", "Nominal", "Unordered place labels", "Nominal group key"),
    "poi_category": ("Attraction category", "Polytomous Categorical", "Nominal", "Distinct domain categories", "4 cultural + 2 non-cultural classes"),
    "mode": ("Transit mode (cab/walk)", "Binary Categorical", "Nominal", "Two named transport modes", "No numeric rank"),
    "accessibility": ("Step-free access status", "Polytomous Categorical", "Nominal", "Named accessibility categories", "Nulls denote Unknown, not accessible"),
    "day_index": ("Itinerary day sequence", "Discrete Numeric", "Ordinal", "Ordered day rank within trip", "Ordinal order within itinerary"),
    "sort_order": ("Stop sequence position", "Discrete Numeric", "Ordinal", "Sequential order", "Ordinal sequence number"),
    "entry_cost": ("Adult entry fee", "Continuous Numeric", "Ratio", "True zero = free entry; ratios valid", "INR; missing = Unknown (never assume 0)"),
    "distance_km": ("Leg route distance", "Continuous Numeric", "Ratio", "True zero = zero distance", "Kilometers (km)"),
    "minutes": ("Directed travel duration", "Continuous Numeric", "Ratio", "True zero elapsed duration", "Minutes (min)"),
    "typical_duration_minutes": ("Typical dwell duration", "Continuous Numeric", "Ratio", "True zero time ratio", "Minutes (min)"),
    "cost": ("Directed transit cost", "Continuous Numeric", "Ratio", "True zero currency scale", "INR"),
    "carbon_kg": ("Estimated CO2 emissions", "Continuous Numeric", "Ratio", "True zero emissions scale", "kg CO2"),
    "expected_footfall": ("Estimated visitor count", "Discrete Numeric", "Ratio", "Zero-anchored visitor count", "Visitors; nulls preserved"),
    "lat": ("WGS84 Latitude", "Continuous Numeric", "Interval", "No true zero origin", "Degrees north; geographic coordinate"),
    "lng": ("WGS84 Longitude", "Continuous Numeric", "Interval", "No true zero origin", "Degrees east; geographic coordinate"),
    "popularity_score": ("Synthetic popularity index", "Continuous Numeric", "Interval", "Arbitrary zero score scale", "Relative index (0-100 / rating)"),
    "value_score": ("Synthetic value score", "Continuous Numeric", "Interval", "No physical zero unit", "Relative index"),
    "created_at": ("Record creation timestamp", "Temporal", "Interval", "Calendar origin is arbitrary", "ISO-8601 +05:30"),
}


def _semantic_classify(series: pd.Series, col_name: str) -> Dict[str, str]:
    """Classify a field semantically first, falling back carefully for unlisted columns."""
    if col_name in SEMANTIC_FIELD_DICTIONARY:
        meaning, kind, scale, rationale, caution = SEMANTIC_FIELD_DICTIONARY[col_name]
        return {
            "Meaning": meaning,
            "Unit 1 Type": kind,
            "Scale": scale,
            "Scale Rationale": rationale,
            "Units / Caution": caution,
        }

    name_l = col_name.lower()
    if any(k in name_l for k in ("_id", "id_", "code", "name", "status", "currency", "state", "region")):
        return {
            "Meaning": col_name.replace("_", " ").title(),
            "Unit 1 Type": "Polytomous Categorical",
            "Scale": "Nominal",
            "Scale Rationale": "Unordered identifier/label",
            "Units / Caution": "Label — never average",
        }
    if any(k in name_l for k in ("is_", "has_", "active", "locked")):
        return {
            "Meaning": col_name.replace("_", " ").title(),
            "Unit 1 Type": "Binary (Boolean/Discrete)",
            "Scale": "Nominal",
            "Scale Rationale": "Two-state flag",
            "Units / Caution": "Yes/No indicator",
        }
    if any(k in name_l for k in ("_at", "date", "time")):
        return {
            "Meaning": col_name.replace("_", " ").title(),
            "Unit 1 Type": "Temporal",
            "Scale": "Interval",
            "Scale Rationale": "Arbitrary calendar zero",
            "Units / Caution": "Verify timezone/gaps",
        }
    if pd.api.types.is_numeric_dtype(series):
        kind = "Discrete Numeric" if pd.api.types.is_integer_dtype(series) else "Continuous Numeric"
        return {
            "Meaning": col_name.replace("_", " ").title(),
            "Unit 1 Type": kind,
            "Scale": "Ratio",
            "Scale Rationale": "Numeric measurement/count",
            "Units / Caution": "Check missingness before aggregating",
        }
    return {
        "Meaning": col_name.replace("_", " ").title(),
        "Unit 1 Type": "Categorical / Text",
        "Scale": "Nominal",
        "Scale Rationale": "Qualitative text label",
        "Units / Caution": "Preserve missing strings as Unknown",
    }


def _build_semantic_dictionary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    n = len(df)
    for col in df.columns:
        s = df[col]
        sem = _semantic_classify(s, str(col))
        nulls = int(s.isna().sum())
        rows.append(
            {
                "Column": str(col),
                "Dtype": str(s.dtype),
                "Unit 1 Type": sem["Unit 1 Type"],
                "Scale": sem["Scale"],
                "Scale Rationale": sem["Scale Rationale"],
                "Units / Caution": sem["Units / Caution"],
                "Non-Null": n - nulls,
                "Missing (%)": round((nulls / max(n, 1)) * 100.0, 1),
                "Distinct": int(s.nunique(dropna=True)),
            }
        )
    return pd.DataFrame(rows)


def _wilson_and_beta(k: int, n: int) -> Tuple[float, float, float, float]:
    if n <= 0:
        return 0.0, 0.0, 0.0, 0.0
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (
        max(0.0, center - half),
        min(1.0, center + half),
        float(stats.beta.ppf(0.025, 1 + k, 1 + max(0, n - k))),
        float(stats.beta.ppf(0.975, 1 + k, 1 + max(0, n - k))),
    )


@st.fragment
def _render_dataset_and_unit1_workspace() -> None:
    """Data-first interactive workspace for the 13 Karnataka source files + Unit 1 EDA."""
    ka_inv = get_karnataka_inventory()
    if not ka_inv:
        st.error("No Karnataka data files found in the source catalog.")
        return

    inv_df = pd.DataFrame(ka_inv)
    inv_df["Grain"] = inv_df["file_name"].map(lambda f: TABLE_GRAIN_NOTES.get(f, "File row grain"))

    tab_view, tab_eda, tab_upload = st.tabs([
        "1. Source Table & Semantic Schema",
        "2. Guided Unit 1 EDA & Interval Comparison",
        "3. Custom File / Upload Inspector",
    ])

    with tab_view:
        ka_files = [item["file_name"] for item in ka_inv]
        c_sel, c_info = st.columns([1.4, 2.2])
        with c_sel:
            selected_file = st.selectbox(
                "Select Karnataka Source File",
                ka_files,
                index=ka_files.index("karnataka_attractions_poi.csv") if "karnataka_attractions_poi.csv" in ka_files else 0,
                key="ds_ka_file_select",
            )
        meta = next((item for item in ka_inv if item["file_name"] == selected_file), ka_inv[0])

        try:
            df = load_karnataka_table(selected_file)
        except Exception as exc:
            st.error(f"Could not parse '{selected_file}': {exc}")
            return

        with c_info:
            keys_str = ", ".join(str(c) for c in df.columns[:10]) + ("..." if len(df.columns) > 10 else "")
            st.markdown(
                f"**Format:** `{meta['format']}` &nbsp;|&nbsp; **Provenance:** Read-only `karnataka_data/{selected_file}` &nbsp;|&nbsp; "
                f"**Grain:** {TABLE_GRAIN_NOTES.get(selected_file, 'Per row')} &nbsp;|&nbsp; "
                f"**Rows:** `{len(df):,}` &nbsp;|&nbsp; **Duplicates:** `{int(df.duplicated().sum())}` &nbsp;|&nbsp; "
                f"**Missing cells:** `{int(df.isna().sum().sum()):,}`"
            )
            st.caption(f"Fields / Keys ({len(df.columns)}): `{keys_str}`")

        if df.empty:
            st.warning(f"`{selected_file}` contains 0 rows.")
        elif selected_file.endswith(".json"):
            st.markdown("**Semi-Structured JSON Structure (Preserved Nested View vs. Normalized Preview)**")
            st.caption("Transformation: `pd.json_normalize(...)` flattens each nested JSON record into tabular columns while keeping the raw nested objects intact on the left.")
            raw_json = json.loads((KARNATAKA_DIR / selected_file).read_text(encoding="utf-8"))
            j1, j2 = st.columns(2)
            with j1:
                st.caption("Nested JSON objects (`list[dict]`, preserving raw keys/hierarchy):")
                st.json(raw_json[:3] if isinstance(raw_json, list) else raw_json)
            with j2:
                st.caption("Derived tabular view via `pd.json_normalize(...)` (explicit flattening):")
                st.dataframe(df, width="stretch", hide_index=True)
            st.download_button(
                f"Export Derived Normalized CSV ({len(df):,} rows)",
                data=export_dataframe_to_csv(df),
                file_name=f"derived_{selected_file.replace('.json', '.csv')}",
                mime="text/csv",
            )
        else:
            # Filterable/Paginated Sample Preview FIRST (ahead of explanations)
            q_col, sz_col, pg_col = st.columns([1.8, 0.9, 1.0])
            default_sz = int(st.session_state.get("table_page_size", 25))
            size_opts = [15, 25, 50, 100]
            with q_col:
                row_filter = st.text_input("Filter rows (substring across any column)", value="", key="ds_row_search")
            with sz_col:
                page_sz = st.selectbox("Rows/page", size_opts, index=size_opts.index(default_sz) if default_sz in size_opts else 1, key="ds_psize")

            work_df = df.copy()
            if row_filter.strip():
                mask = work_df.astype(str).apply(lambda col: col.str.contains(row_filter.strip(), case=False, na=False)).any(axis=1)
                work_df = work_df[mask]

            total_pages = max(1, (len(work_df) + page_sz - 1) // page_sz)
            with pg_col:
                page_num = st.number_input(f"Page (of {total_pages})", min_value=1, max_value=total_pages, value=1, step=1, key="ds_pnum")

            if len(work_df) == 0:
                st.warning(f"0 rows in `{selected_file}` match `{row_filter}`.")
            else:
                start = (int(page_num) - 1) * page_sz
                end = min(len(work_df), start + page_sz)
                st.caption(f"Showing derived read-only view: rows {start + 1}–{end} of {len(work_df):,} filtered rows ({len(df):,} raw rows).")
                st.dataframe(work_df.iloc[start:end], width="stretch", hide_index=True)

            d1, d2 = st.columns(2)
            d1.download_button(
                f"Export Derived CSV ({len(work_df):,} rows)",
                data=export_dataframe_to_csv(work_df),
                file_name=f"derived_{selected_file}",
                mime="text/csv",
                use_container_width=True,
            )
            d2.download_button(
                f"Export Derived Parquet ({len(work_df):,} rows)",
                data=export_dataframe_to_parquet(work_df),
                file_name=f"derived_{selected_file.rsplit('.', 1)[0]}.parquet",
                mime="application/octet-stream",
                use_container_width=True,
            )

        with st.expander(f"Semantic Unit 1 Field Dictionary ({selected_file})", expanded=True):
            st.dataframe(_build_semantic_dictionary(df), width="stretch", hide_index=True)

        with st.expander("All 13 Karnataka Source Files & Grains (Read-Only Inventory)", expanded=False):
            st.dataframe(
                inv_df[["file_name", "format", "rows", "columns", "size_kb", "Grain"]].rename(
                    columns={"file_name": "File Name", "format": "Format", "rows": "Rows", "columns": "Columns", "size_kb": "Size (KB)"}
                ),
                width="stretch",
                hide_index=True,
            )

    with tab_eda:
        st.markdown("#### Guided Unit 1 EDA Workflow (On Current Karnataka POIs)")
        pois = load_karnataka_table("karnataka_attractions_poi.csv")
        city_opts = ["All 4 Cities (n=60)"] + sorted(pois["city_name"].dropna().unique().tolist())
        chosen_city = st.selectbox("EDA City Scope", city_opts, index=0, key="u1_eda_city_scope")
        sub = pois if chosen_city.startswith("All") else pois[pois["city_name"] == chosen_city]

        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Attractions (n)", f"{len(sub)}")
        e2.metric("Missing Fee Rows", f"{int(sub['entry_cost'].isna().sum())}")
        e3.metric("Duplicate Rows", f"{int(sub.duplicated().sum())}")
        e4.metric("Median Entry Fee", f"INR {pd.to_numeric(sub['entry_cost'], errors='coerce').median():,.1f}")

        cat_tbl = (
            sub.assign(poi_category=sub["poi_category"].fillna("Unknown"))
            .groupby("poi_category", as_index=False)
            .agg(
                attractions=("poi_id", "count"),
                known_fees=("entry_cost", lambda s: int(s.notna().sum())),
                median_fee=("entry_cost", lambda s: round(float(pd.to_numeric(s, errors="coerce").median()), 1) if s.notna().any() else None),
            )
            .sort_values("attractions", ascending=False)
        )
        cat_tbl["Share (%)"] = (cat_tbl["attractions"] / max(len(sub), 1) * 100.0).round(1)

        c_eda1, c_eda2 = st.columns([1.2, 1.0])
        with c_eda1:
            fig_u1 = px.bar(
                cat_tbl,
                x="poi_category",
                y="attractions",
                text="Share (%)",
                color_discrete_sequence=["#982b32"],
                title=f"Unit 1 EDA · Category Counts ({chosen_city}, n={len(sub)})",
                labels={"poi_category": "Category", "attractions": "Attraction Count"},
            )
            fig_u1.update_traces(texttemplate="%{text}%", textposition="outside", cliponaxis=False)
            fig_u1.update_layout(height=320, margin=dict(l=15, r=20, t=45, b=20))
            apply_editorial_chart_theme(fig_u1)
            st.plotly_chart(fig_u1, width="stretch")
        with c_eda2:
            st.markdown("**Grouped Category Summary Table**")
            st.dataframe(cat_tbl, width="stretch", hide_index=True)

        # Univariate Entry Fee & Anomaly Scan (1.5 * IQR fence)
        fee_s = pd.to_numeric(sub["entry_cost"], errors="coerce").dropna()
        if not fee_s.empty:
            q1, med, q3 = float(fee_s.quantile(0.25)), float(fee_s.median()), float(fee_s.quantile(0.75))
            iqr = q3 - q1
            upper_fence = q3 + 1.5 * iqr
            anomalies = sub[pd.to_numeric(sub["entry_cost"], errors="coerce") > upper_fence]
            st.info(
                f"**Guided EDA Summary (`{chosen_city}`, n={len(sub)}):** "
                f"Entry Fee Q1={q1:.1f}, Median={med:.1f}, Q3={q3:.1f} INR (valid n={len(fee_s)}, missing={int(sub['entry_cost'].isna().sum())}). "
                f"Upper Tukey fence (`Q3 + 1.5*IQR` = {upper_fence:.1f} INR) flags **{len(anomalies)}** high-fee record(s). "
                "Note: Exploratory observations only — kept strictly separate from confirmatory hypothesis testing."
            )
            if not anomalies.empty:
                st.dataframe(
                    anomalies[["poi_id", "name", "city_name", "poi_category", "entry_cost"]].rename(
                        columns={"poi_id": "POI ID", "name": "Attraction", "city_name": "City", "poi_category": "Category", "entry_cost": "Fee (INR)"}
                    ),
                    width="stretch",
                    hide_index=True,
                )

        st.markdown("#### Exploratory Observation vs. Confirmatory Proportion Intervals (Cultural POI Share)")
        k_cult = int(sub["poi_category"].isin(["heritage", "museum", "religious", "food"]).sum())
        n_cult = len(sub)
        w_lo, w_hi, b_lo, b_hi = _wilson_and_beta(k_cult, n_cult)

        ic1, ic2, ic3 = st.columns(3)
        ic1.metric("Observed Proportion (p)", f"{(k_cult / max(n_cult, 1)):.1%}", f"{k_cult} / {n_cult} attractions")
        ic2.metric("Classical 95% Wilson CI", f"[{w_lo:.1%}, {w_hi:.1%}]", f"n={n_cult}")
        ic3.metric("Bayesian Beta(1,1) 95% CrI", f"[{b_lo:.1%}, {b_hi:.1%}]", "Uniform Beta(1,1) prior")
        st.caption(
            "Frame & Method Note: Exploration describes what is inside the 4-city curated catalog; intervals assume binomial independence "
            "within this finite sample and do not claim statewide representation across all of Karnataka."
        )

    with tab_upload:
        render_folder_explorer()


def render_datasets_screen() -> None:
    """Render Stage 3 Dataset Viewer & Unit 1 EDA."""
    render_section_banner(
        section_key="datasets",
        title_html="Datasets &amp; <em>Unit 1 EDA</em>",
        subtitle="Inspect all 13 read-only Karnataka files by grain, semantic Unit 1 field scales, JSON structure, missingness, and exploratory summaries.",
        kicker="04 / UNIT 1 · DATA INVENTORY & EXPLORATION",
    )

    ka_inv = get_karnataka_inventory()
    total_rows = sum(item["rows"] for item in ka_inv)
    csv_cnt = sum(1 for item in ka_inv if item["format"] == "CSV")
    json_cnt = sum(1 for item in ka_inv if item["format"] == "JSON")
    pois_cnt = next((item["rows"] for item in ka_inv if item["file_name"] == "karnataka_attractions_poi.csv"), 0)
    cities_cnt = next((item["rows"] for item in ka_inv if item["file_name"] == "karnataka_cities.csv"), 0)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Indexed Cities", f"{cities_cnt}", "Bengaluru, Gokarna, Hampi, Mysuru")
    m2.metric("Attractions Catalog", f"{pois_cnt}", "15 curated POIs per city")
    m3.metric("Source Files", f"{len(ka_inv)}", f"{csv_cnt} CSV + {json_cnt} JSON (read-only)")
    m4.metric("Rows Across All Grains", f"{total_rows:,}", "Sum of distinct table grains")

    _render_dataset_and_unit1_workspace()
