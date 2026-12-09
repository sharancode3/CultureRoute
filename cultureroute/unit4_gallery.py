"""Stage 6: Unit 4 Question-First Visualization Gallery & Selection Rules.

Implements Wilke visualization principles exclusively on `karnataka_data/`:
- Deterministic question -> chart rule with explicit student override
- Accessible non-red/green-only palette (#365376, #982b32, #b79d5b, #7d6f58, #4f637b)
- Shared filter state across Chart, Table, and How-Calculated disclosure
- Raw counts shown alongside proportions and uncertainty intervals
"""

from __future__ import annotations

import math
from typing import Any, Dict

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats
import streamlit as st

from cultureroute.study_data import load_karnataka_table
from cultureroute.unit3_stats import audit_and_evaluate_karnataka_tsa
from cultureroute.ui_components import apply_editorial_chart_theme


ACCESSIBLE_PALETTE = ["#365376", "#982b32", "#b79d5b", "#7d6f58", "#4f637b", "#292925"]


QUESTIONS: Dict[str, Dict[str, str]] = {
    "How many attractions belong to each category?": {
        "recommended": "Sorted Bar Chart (Amounts & Proportions)",
        "reason": "Discrete nominal categories map cleanly to sorted bar lengths from zero baseline with exact numerator/denominator labels.",
    },
    "How are attraction entry fees distributed?": {
        "recommended": "Histogram + Smooth KDE",
        "reason": "Single continuous ratio variable (`entry_cost` in INR) shows shape, skew, and spikes across adjustable bin width and KDE bandwidth.",
    },
    "How do entry fees compare across categories?": {
        "recommended": "Box + Violin Multi-Distribution",
        "reason": "Box + violin compares median, IQR, spread, and density simultaneously on a common quantitative axis.",
    },
    "Do travel distances follow a Normal distribution (ECDF / Q-Q)?": {
        "recommended": "ECDF + Normal Q-Q Check",
        "reason": "ECDF requires zero binning assumptions; Q-Q directly compares empirical quantiles against Normal expectation.",
    },
    "How does leg distance relate to transit duration?": {
        "recommended": "Bivariate Scatter (Color by Mode)",
        "reason": "Two continuous ratio measurements (`distance_km` -> `minutes`) encoded on Cartesian position with nominal `mode` hue (no causal claim).",
    },
    "What is the cultural POI share & its uncertainty?": {
        "recommended": "Proportions + 95% Wilson CI & Quantile Dots",
        "reason": "Discrete frequency framing (20-unit quantile dot plot) + error bars prevent false precision on finite samples.",
    },
    "How do synthetic trip records vary over ordered weeks?": {
        "recommended": "Chronological Time Line",
        "reason": "Ordered Monday-start dates map cleanly along a chronological x-axis (unordered categories would never use connected lines).",
    },
}


def render_unit4_visualization_gallery() -> None:
    """Render deterministic question-first Unit 4 gallery with shared filter state."""
    pois = load_karnataka_table("karnataka_attractions_poi.csv")
    legs = load_karnataka_table("karnataka_travel_matrix.csv")

    q_choice = st.selectbox("1. Analytical Question", list(QUESTIONS.keys()), key="u4_question")
    q_meta = QUESTIONS[q_choice]

    chart_options = [
        "Use Recommended Rule",
        "Sorted Bar Chart (Amounts & Proportions)",
        "Histogram + Smooth KDE",
        "Box + Violin Multi-Distribution",
        "ECDF + Normal Q-Q Check",
        "Bivariate Scatter (Color by Mode)",
        "Proportions + 95% Wilson CI & Quantile Dots",
        "Chronological Time Line",
    ]
    c1, c2, c3 = st.columns([1.4, 1.1, 0.9])
    with c1:
        override = st.selectbox("2. Chart Type (Rule + Override)", chart_options, index=0, key="u4_chart_override")
    with c2:
        city_opts = ["All 4 Cities (n=60)"] + sorted(pois["city_name"].dropna().unique().tolist())
        city_filter = st.selectbox("3. Shared City Filter", city_opts, index=0, key="u4_city_filter")
    with c3:
        log_scale = st.checkbox("Log10 Axis (where > 0)", value=False, key="u4_log_scale")

    active_chart = q_meta["recommended"] if override == "Use Recommended Rule" else override
    st.info(
        f"**Recommended Chart:** `{q_meta['recommended']}` | **Active Selection:** `{active_chart}`  \n"
        f"**Selection Rationale:** {q_meta['reason']}"
    )

    f_pois = pois.copy() if city_filter.startswith("All") else pois[pois["city_name"] == city_filter].copy()
    f_legs = legs.copy() if city_filter.startswith("All") else legs[legs["city_name"] == city_filter].copy()

    # Shared Chart + Table + Calculation view state
    summary_df = pd.DataFrame()
    how_text = ""
    aesthetics_spec = ""

    if log_scale and active_chart in {
        "Sorted Bar Chart (Amounts & Proportions)",
        "ECDF + Normal Q-Q Check",
        "Proportions + 95% Wilson CI & Quantile Dots",
        "Chronological Time Line",
    }:
        st.info(
            f"`Log10 Axis` is disabled for `{active_chart}` because counts/proportions/ordered dates include zero or require a linear/zero-anchored baseline."
        )

    if active_chart == "Sorted Bar Chart (Amounts & Proportions)":
        summary_df = (
            f_pois.assign(poi_category=f_pois["poi_category"].fillna("Unknown"))
            .groupby("poi_category", as_index=False)
            .agg(Count=("poi_id", "count"))
            .sort_values("Count", ascending=True)
        )
        n_tot = len(f_pois)
        summary_df["Denominator"] = n_tot
        summary_df["Share (%)"] = (summary_df["Count"] / max(n_tot, 1) * 100.0).round(1)
        fig = px.bar(
            summary_df,
            x="Count",
            y="poi_category",
            orientation="h",
            text="Share (%)",
            color_discrete_sequence=["#365376"],
            title=f"Attraction Counts by Category ({city_filter}, n={n_tot})",
            labels={"Count": "Attraction Count", "poi_category": "Category"},
        )
        fig.update_traces(texttemplate="%{x} (%{text}%)", textposition="outside", cliponaxis=False)
        fig.update_layout(height=340, margin=dict(l=15, r=60, t=45, b=20))
        aesthetics_spec = "x=Count (Linear Ratio, zero-anchored), y=Category (Ordered by count), color=Single Blue (#365376), size=None, coords=Cartesian, clipping=False."
        how_text = f"Exact count per `poi_category` divided by `n={n_tot}` filtered rows in `karnataka_attractions_poi.csv`."

    elif active_chart == "Histogram + Smooth KDE":
        b_col1, b_col2 = st.columns(2)
        with b_col1:
            bin_w = st.slider("Histogram Bin Width (INR)", 25, 250, 75, 25, key="u4_hist_binw")
        with b_col2:
            bw_mul = st.slider("KDE Bandwidth Multiplier", 0.3, 2.0, 1.0, 0.1, key="u4_kde_bw")

        s = pd.to_numeric(f_pois["entry_cost"], errors="coerce").dropna()
        n_miss = int(f_pois["entry_cost"].isna().sum())
        if len(s) < 3:
            st.warning(f"Only {len(s)} known fee rows available after filtering ({n_miss} unknown).")
            return
        plot_s = np.log10(s[s > 0]) if log_scale else s
        if log_scale and len(plot_s) < 3:
            st.warning("Not enough strictly positive (>0 INR) attractions for Log10 scale.")
            return

        fig = go.Figure()
        fig.add_trace(
            go.Histogram(x=plot_s, xbins=dict(size=bin_w if not log_scale else 0.25), histnorm="probability density", name="Histogram", marker_color="#365376", opacity=0.65)
        )
        if plot_s.std() > 0:
            kde = stats.gaussian_kde(plot_s, bw_method=bw_mul)
            xs = np.linspace(float(plot_s.min()), float(plot_s.max()), 150)
            fig.add_trace(go.Scatter(x=xs, y=kde(xs), mode="lines", name="Gaussian KDE", line=dict(color="#982b32", width=2.5)))
        x_lbl = "Log10(Entry Cost > 0 INR)" if log_scale else "Entry Cost (INR)"
        fig.update_layout(title=f"Entry Cost Distribution ({city_filter}, n={len(plot_s)}, unknown={n_miss})", height=340, xaxis_title=x_lbl, yaxis_title="Probability Density")
        summary_df = s.describe().reset_index().rename(columns={"index": "Statistic", "entry_cost": "INR"})
        aesthetics_spec = f"x={x_lbl}, y=Density (Linear), color=Bars (#365376) + KDE (#982b32), transform={'log10(>0)' if log_scale else 'raw INR'}, coords=Cartesian."
        how_text = f"Histogram (bin width={bin_w} INR) overlaid with Gaussian KDE (`bw_method={bw_mul}`) on `{len(s)}` valid numeric fees (`{n_miss}` unknown omitted)."

    elif active_chart == "Box + Violin Multi-Distribution":
        df_v = f_pois.copy()
        df_v["entry_cost_num"] = pd.to_numeric(df_v["entry_cost"], errors="coerce")
        df_v = df_v.dropna(subset=["entry_cost_num"])
        if log_scale:
            df_v = df_v[df_v["entry_cost_num"] > 0]
        if df_v.empty:
            st.warning("No valid positive observations match current filters.")
            return
        fig = px.violin(
            df_v,
            x="poi_category",
            y="entry_cost_num",
            color="poi_category",
            box=True,
            points="all",
            log_y=log_scale,
            color_discrete_sequence=ACCESSIBLE_PALETTE,
            title=f"Entry Cost Across Categories ({city_filter}, n={len(df_v)})",
            labels={"poi_category": "Category", "entry_cost_num": "Entry Cost (INR)"},
        )
        fig.update_layout(height=360, showlegend=False)
        summary_df = df_v.groupby("poi_category")["entry_cost_num"].agg(["count", "median", "mean", "max"]).round(2).reset_index()
        aesthetics_spec = f"x=Category (Nominal), y=Entry Cost (INR, {'Log10' if log_scale else 'Linear'}), color=Category (Accessible Palette), coords=Cartesian."
        how_text = f"Tukey boxplot (IQR whiskers) + kernel violin per category across `{len(df_v)}` known-fee attractions."

    elif active_chart == "ECDF + Normal Q-Q Check":
        s = pd.to_numeric(f_legs["distance_km"], errors="coerce").dropna()
        if len(s) < 5:
            st.warning("At least 5 valid distance legs required for ECDF / Q-Q check.")
            return
        col_q1, col_q2 = st.columns(2)
        with col_q1:
            sv = np.sort(s.values)
            ecdf_y = np.arange(1, len(sv) + 1) / len(sv)
            fig_e = go.Figure(go.Scatter(x=sv, y=ecdf_y, mode="lines", line=dict(shape="hv", color="#982b32", width=2.4), name="ECDF"))
            fig_e.update_layout(title=f"ECDF of Leg Distance (n={len(s)})", height=320, xaxis_title="Distance (km)", yaxis_title="F(x)")
            apply_editorial_chart_theme(fig_e)
            st.plotly_chart(fig_e, width="stretch")
        with col_q2:
            (osm, osr), (slope, intercept, _) = stats.probplot(s.values, dist="norm")
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=osm, y=osr, mode="markers", name="Sample Quantiles", marker=dict(color="#365376", size=5)))
            fig.add_trace(go.Scatter(x=osm, y=slope * osm + intercept, mode="lines", name="Normal Ref Line", line=dict(color="#982b32", dash="dash")))
            fig.update_layout(title=f"Normal Q-Q Plot (n={len(s)})", height=320, xaxis_title="Normal Theoretical Quantiles", yaxis_title="Ordered Distances (km)")
        summary_df = s.describe().reset_index().rename(columns={"index": "Statistic", "distance_km": "km"})
        aesthetics_spec = "Left: x=Distance (km), y=ECDF F(x) [0,1]; Right: x=Normal Quantiles, y=Sample Quantiles (km), coords=Cartesian."
        how_text = f"ECDF plots step function `i/n`; Q-Q compares ordered `distance_km` (`n={len(s)}`) against N(0,1) quantiles."

    elif active_chart == "Bivariate Scatter (Color by Mode)":
        plot_l = f_legs.dropna(subset=["distance_km", "minutes", "mode"])
        fig = px.scatter(
            plot_l,
            x="distance_km",
            y="minutes",
            color="mode",
            log_x=log_scale,
            log_y=log_scale,
            color_discrete_map={"cab": "#365376", "walk": "#982b32"},
            title=f"Distance (km) vs. Duration (min) by Mode ({city_filter}, n={len(plot_l)})",
            labels={"distance_km": "Distance (km)", "minutes": "Duration (min)", "mode": "Mode"},
        )
        fig.update_layout(height=340)
        summary_df = plot_l.groupby("mode")[["distance_km", "minutes"]].agg(["count", "mean", "median"]).round(2).reset_index()
        summary_df.columns = [c if isinstance(c, str) else "_".join(c).strip("_") for c in summary_df.columns]
        aesthetics_spec = f"x=Distance (km, {'Log10' if log_scale else 'Linear'}), y=Minutes ({'Log10' if log_scale else 'Linear'}), color=Mode (cab/walk), size=Fixed, coords=Cartesian."
        how_text = f"Plots `{len(plot_l)}` directed route legs colored by categorical `mode` (`cab` vs `walk`). Association is descriptive, not causal."

    elif active_chart == "Proportions + 95% Wilson CI & Quantile Dots":
        k_c = int(f_pois["poi_category"].isin(["heritage", "museum", "religious", "food"]).sum())
        n_c = len(f_pois)
        z = 1.95996
        p = k_c / max(n_c, 1)
        denom = 1.0 + z * z / max(n_c, 1)
        ctr = (p + z * z / (2.0 * max(n_c, 1))) / denom
        half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * max(n_c, 1))) / max(n_c, 1))) / denom
        lo, hi = max(0.0, ctr - half), min(1.0, ctr + half)

        n_dots = 20
        filled = int(round(p * n_dots))
        p_non = 1.0 - p
        fig = go.Figure(
            go.Scatter(
                x=[i % 5 for i in range(n_dots)],
                y=[i // 5 for i in range(n_dots)],
                mode="markers",
                marker=dict(size=24, color=["#982b32" if i < filled else "#b6afa3" for i in range(n_dots)], line=dict(color="#292925", width=1)),
                hovertext=["Cultural" if i < filled else "Non-Cultural" for i in range(n_dots)],
                hoverinfo="text",
            )
        )
        fig.update_layout(
            title=f"Quantile Dot Plot: {k_c}/{n_c} ({p:.1%}) Cultural | 95% Wilson CI [{lo:.1%}, {hi:.1%}]",
            height=290,
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
        )
        st.caption(f"100% Composition Split: **Cultural = {k_c}/{n_c} ({p:.1%})** vs **Non-Cultural = {n_c - k_c}/{n_c} ({p_non:.1%})** | 95% Wilson CI: `[{lo:.1%}, {hi:.1%}]` (n={n_c}).")
        summary_df = pd.DataFrame([{"City Filter": city_filter, "Cultural Count": k_c, "Non-Cultural Count": n_c - k_c, "Denominator (n)": n_c, "Proportion": round(p, 4), "Wilson Low": round(lo, 4), "Wilson High": round(hi, 4)}])
        aesthetics_spec = "x/y=Discrete 5x4 frequency grid (20 dots = 5% each), color=Cultural (#982b32) vs Other (#b6afa3), size=Fixed, coords=Cartesian."
        how_text = f"Represents `p={k_c}/{n_c}={p:.1%}` as `{filled}` out of 20 discrete equal-probability units paired with exact 95% Wilson bounds."

    else:  # Chronological Time Line
        if not city_filter.startswith("All"):
            st.caption(f"Note: Trip timestamps in `karnataka_trips.csv` cover all 4 cities combined; city filter applies to POI and Travel Matrix views.")
        tsa = audit_and_evaluate_karnataka_tsa()
        if not tsa["ok"]:
            st.warning(tsa["reason"])
            return
        wdf = tsa["weekly_df"]
        fig = px.line(
            wdf,
            x="week_start",
            y="trips_count",
            markers=True,
            color_discrete_sequence=["#365376"],
            title=f"Chronological Weekly Trip Count ({tsa['start_date']} to {tsa['end_date']}, n={tsa['total_trips']})",
            labels={"week_start": "Monday Week Start (+05:30)", "trips_count": "Trips Created"},
        )
        fig.update_layout(height=320)
        summary_df = wdf.tail(12)
        aesthetics_spec = "x=Ordered Monday Week Start (+05:30), y=Trips Created (Linear Ratio, zero-anchored), color=Single Blue (#365376), coords=Cartesian."
        how_text = f"Ordered chronological count per Monday-start week across `{tsa['total_trips']}` timestamps (`{tsa['zero_week_pct']}%` empty weeks disclosed)."

    apply_editorial_chart_theme(fig)
    st.plotly_chart(fig, width="stretch")

    c_tbl, c_how = st.columns([1.2, 1.0])
    with c_tbl:
        with st.expander("Underlying Data Table (Shared Filter State)", expanded=True):
            st.dataframe(summary_df, width="stretch", hide_index=True)
    with c_how:
        with st.expander("How Calculated & Visualized", expanded=True):
            st.markdown(how_text)
            if aesthetics_spec:
                st.caption(f"**Aesthetics & Scale Spec:** {aesthetics_spec}")
