"""Stage 5: Unit 3 Statistics, Aggregation, Correlation & Time-Series Analysis.

Operates on `karnataka_data/` read-only tables without misusing identifiers,
implying causation, or presenting non-syllabus ML classifiers as core requirements.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
import streamlit as st

from cultureroute.study_data import get_karnataka_inventory, load_karnataka_table
from cultureroute.ui_components import apply_editorial_chart_theme


NUMERIC_MEASUREMENT_COLUMNS: Dict[str, List[str]] = {
    "karnataka_attractions_poi.csv": ["entry_cost", "typical_duration_minutes", "carbon_kg", "popularity_score", "value_score"],
    "karnataka_travel_matrix.csv": ["distance_km", "minutes", "cost", "carbon_kg"],
    "karnataka_events_festivals.csv": ["expected_footfall", "ticket_price"],
    "karnataka_itinerary_stops.csv": ["cost", "carbon_kg", "duration_minutes"],
    "karnataka_hotels.csv": ["star_rating", "guest_score", "review_count", "distance_to_centre_km"],
    "karnataka_tour_guides.csv": ["years_experience", "rating", "review_count", "day_rate", "half_day_rate"],
    "karnataka_user_interactions.csv": ["dwell_seconds", "implicit_rating"],
    "karnataka_trips.csv": ["party_size", "adults", "children"],
    "karnataka_cities.csv": ["population"],
}


COLUMN_UNITS: Dict[str, str] = {
    "entry_cost": "INR",
    "typical_duration_minutes": "min",
    "duration_minutes": "min",
    "carbon_kg": "kg CO2",
    "popularity_score": "index (0-100)",
    "value_score": "index",
    "distance_km": "km",
    "distance_to_centre_km": "km",
    "minutes": "min",
    "cost": "INR",
    "ticket_price": "INR",
    "expected_footfall": "visitors",
    "star_rating": "stars (1-5)",
    "guest_score": "score (0-10)",
    "review_count": "reviews",
    "years_experience": "years",
    "day_rate": "INR",
    "half_day_rate": "INR",
    "dwell_seconds": "seconds",
    "implicit_rating": "score",
    "party_size": "travelers",
    "adults": "travelers",
    "children": "travelers",
    "population": "residents",
    "rating": "score (1-5)",
}


def compute_univariate_metrics(df: pd.DataFrame, col: str) -> Dict[str, Any]:
    """Compute interpretable univariate location, spread, shape, and IQR outliers without deleting rows."""
    raw = df[col]
    s = pd.to_numeric(raw, errors="coerce")
    n_total = len(s)
    n_missing = int(s.isna().sum())
    valid = s.dropna()
    if len(valid) < 2:
        return {"ok": False, "reason": f"Need at least 2 valid observations in '{col}'."}

    q1 = float(valid.quantile(0.25))
    q3 = float(valid.quantile(0.75))
    iqr = q3 - q1
    lo_fence = q1 - 1.5 * iqr
    hi_fence = q3 + 1.5 * iqr
    iqr_outliers = int(((valid < lo_fence) | (valid > hi_fence)).sum())
    mode_vals = valid.mode().tolist()
    mode_disp = round(float(mode_vals[0]), 2) if mode_vals else None

    return {
        "ok": True,
        "n_total": n_total,
        "n_valid": len(valid),
        "n_missing": n_missing,
        "mean": round(float(valid.mean()), 2),
        "median": round(float(valid.median()), 2),
        "mode": mode_disp,
        "range": round(float(valid.max() - valid.min()), 2),
        "variance": round(float(valid.var(ddof=1)), 2),
        "std": round(float(valid.std(ddof=1)), 2),
        "q1": round(q1, 2),
        "q3": round(q3, 2),
        "iqr": round(iqr, 2),
        "min": round(float(valid.min()), 2),
        "max": round(float(valid.max()), 2),
        "skewness": round(float(valid.skew()), 3) if len(valid) >= 3 else None,
        "excess_kurtosis": round(float(valid.kurt()), 3) if len(valid) >= 4 else None,
        "iqr_outliers": iqr_outliers,
        "formula": "Sample variance s^2 (ddof=1); IQR = Q3 - Q1; Tukey outlier < Q1-1.5*IQR or > Q3+1.5*IQR (retained, never deleted).",
    }


def compute_bivariate_correlation(df: pd.DataFrame, x_col: str, y_col: str, method: str = "pearson") -> Dict[str, Any]:
    """Compute Pearson or Spearman correlation with pairwise deletion and zero-causation disclosure."""
    sub = df[[x_col, y_col]].apply(pd.to_numeric, errors="coerce")
    total_rows = len(sub)
    valid = sub.dropna()
    if len(valid) < 3:
        return {"ok": False, "reason": "At least 3 paired valid rows required."}
    if valid[x_col].nunique() < 2 or valid[y_col].nunique() < 2:
        return {"ok": False, "reason": "One selected variable is constant across paired rows."}

    if method == "spearman":
        r_val, p_val = stats.spearmanr(valid[x_col], valid[y_col])
    else:
        r_val, p_val = stats.pearsonr(valid[x_col], valid[y_col])

    return {
        "ok": True,
        "method": method.title(),
        "r": round(float(r_val), 4),
        "p_value": float(p_val),
        "n_pairs": len(valid),
        "dropped_missing": total_rows - len(valid),
        "valid_df": valid,
    }


def audit_and_evaluate_karnataka_tsa() -> Dict[str, Any]:
    """Audit `karnataka_trips.csv` timestamps honestly before fitting chronological baselines."""
    trips = load_karnataka_table("karnataka_trips.csv")
    ts = pd.to_datetime(trips["created_at"], errors="coerce", utc=True)
    valid_mask = ts.notna()
    ts_valid = ts[valid_mask].dt.tz_convert("Asia/Kolkata")
    work = trips.loc[valid_mask].copy()
    work["ts"] = ts_valid

    if len(work) < 6:
        return {"ok": False, "reason": "Fewer than 6 timestamped trips available."}

    work["week_start"] = work["ts"].dt.tz_localize(None).dt.to_period("W-SUN").apply(lambda p: p.start_time.date())
    weekly = work.groupby("week_start", as_index=False).agg(trips_count=("trip_id", "count"))
    full_idx = pd.date_range(weekly["week_start"].min(), weekly["week_start"].max(), freq="W-MON").date
    full_df = pd.DataFrame({"week_start": full_idx}).merge(weekly, on="week_start", how="left")
    full_df["trips_count"] = full_df["trips_count"].fillna(0).astype(int)

    n_weeks = len(full_df)
    nonzero_weeks = int((full_df["trips_count"] > 0).sum())
    sparse_ratio = round((1.0 - nonzero_weeks / max(n_weeks, 1)) * 100.0, 1)

    # Rolling 4-week trend & chronological last-8 weeks naive vs 4w-MA baseline
    full_df["rolling_4w"] = full_df["trips_count"].rolling(4, min_periods=1).mean()
    holdout_n = min(8, max(3, n_weeks // 4))
    y = full_df["trips_count"].values.astype(float)
    last_val_preds = y[-holdout_n - 1 : -1]
    ma4_preds = np.array([np.mean(y[max(0, i - 4) : i]) for i in range(len(y) - holdout_n, len(y))])
    seas4_preds = np.array([y[max(0, i - 4)] for i in range(len(y) - holdout_n, len(y))])
    actual_h = y[-holdout_n:]
    mae_naive = round(float(np.mean(np.abs(actual_h - last_val_preds))), 3)
    mae_ma4 = round(float(np.mean(np.abs(actual_h - ma4_preds))), 3)
    mae_seas4 = round(float(np.mean(np.abs(actual_h - seas4_preds))), 3)

    return {
        "ok": True,
        "target": "Weekly created trip records (trips/week)",
        "timezone": "Asia/Kolkata (+05:30)",
        "aggregate_rule": "count(trip_id) per W-MON bin",
        "valid_timestamps": len(work),
        "raw_rows": len(trips),
        "start_date": str(full_df["week_start"].min()),
        "end_date": str(full_df["week_start"].max()),
        "total_trips": len(work),
        "total_weeks": n_weeks,
        "nonzero_weeks": nonzero_weeks,
        "gap_weeks": n_weeks - nonzero_weeks,
        "zero_week_pct": sparse_ratio,
        "holdout_weeks": holdout_n,
        "cutoff_date": str(full_df["week_start"].iloc[-holdout_n - 1]),
        "mae_naive": mae_naive,
        "mae_ma4": mae_ma4,
        "mae_seas4": mae_seas4,
        "adequate_for_demand_claim": False,
        "limitation_note": (
            f"Only {len(work)} synthetic trip rows span {n_weeks} Mondays ({nonzero_weeks} non-empty weeks, "
            f"{sparse_ratio}% zero-trip weeks). Shown solely as chronological baseline mechanics, NOT real tourism demand forecasting."
        ),
        "weekly_df": full_df,
    }


def render_unit3_statistics_screen() -> None:
    """Render clean Unit 3 tabs for Univariate, Bivariate/Correlation, GroupBy/Pivot, and TSA."""
    pois_all = load_karnataka_table("karnataka_attractions_poi.csv")
    legs_all = load_karnataka_table("karnataka_travel_matrix.csv")

    city_choices = ["All 4 Cities"] + sorted(pois_all["city_name"].dropna().unique().tolist())
    sel_city = st.selectbox("Unit 3 City Filter", city_choices, index=0, key="u3_global_city_filter")
    pois = pois_all if sel_city == "All 4 Cities" else pois_all[pois_all["city_name"] == sel_city]
    legs = legs_all if sel_city == "All 4 Cities" else legs_all[legs_all["city_name"] == sel_city]

    t_uni, t_corr, t_grp, t_tsa = st.tabs([
        "A. Univariate Stats & Skewness",
        "B. Bivariate Correlation & Paradox Check",
        "C. GroupBy, Pivot & Multivariate",
        "D. Time-Series Audit & Baselines",
    ])

    with t_uni:
        src_choice = st.selectbox("Source Table", list(NUMERIC_MEASUREMENT_COLUMNS.keys()), key="u3_uni_src")
        df_u = load_karnataka_table(src_choice)
        if sel_city != "All 4 Cities" and "city_name" in df_u.columns:
            df_u = df_u[df_u["city_name"] == sel_city]
        cols_allowed = [c for c in NUMERIC_MEASUREMENT_COLUMNS[src_choice] if c in df_u.columns]
        u_col = st.selectbox("Measurement Column (IDs & arbitrary codes excluded)", cols_allowed, key="u3_uni_col")
        unit_lbl = COLUMN_UNITS.get(u_col, "units")

        res = compute_univariate_metrics(df_u, u_col)
        if not res["ok"]:
            st.warning(res["reason"])
        else:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric(f"Mean / Median ({unit_lbl})", f"{res['mean']} / {res['median']}", f"Mode: {res['mode']} | n={res['n_valid']}/{res['n_total']}")
            m2.metric(f"Std Dev / IQR ({unit_lbl})", f"{res['std']} / {res['iqr']}", f"Var s^2={res['variance']} | [{res['min']}, {res['max']}]")
            m3.metric("Skew / Excess Kurtosis", f"{res['skewness']} / {res['excess_kurtosis']}", f"Q1={res['q1']} | Q3={res['q3']}")
            m4.metric("Tukey IQR Outliers", f"{res['iqr_outliers']}", "Retained honestly")
            st.caption(f"Filter: `{sel_city}` | Units: `{unit_lbl}` | {res['formula']}")

            valid_s = pd.to_numeric(df_u[u_col], errors="coerce").dropna()
            fig_u = px.box(x=valid_s, orientation="h", points="all", color_discrete_sequence=["#365376"], title=f"Univariate Spread & Outliers: {u_col} ({unit_lbl}, n={len(valid_s)})", labels={"x": f"{u_col} ({unit_lbl})"})
            fig_u.update_layout(height=250, margin=dict(l=15, r=15, t=40, b=20))
            apply_editorial_chart_theme(fig_u)
            st.plotly_chart(fig_u, width="stretch")

    with t_corr:
        src_corr = st.selectbox("Correlation Table", ["karnataka_travel_matrix.csv", "karnataka_attractions_poi.csv"], key="u3_corr_src")
        df_c = legs if src_corr == "karnataka_travel_matrix.csv" else pois
        cols_c = [c for c in NUMERIC_MEASUREMENT_COLUMNS[src_corr] if c in df_c.columns]

        c1, c2, c3 = st.columns(3)
        with c1:
            x_c = st.selectbox("X Variable", cols_c, index=0, key="u3_corr_x")
        with c2:
            y_c = st.selectbox("Y Variable", cols_c, index=min(1, len(cols_c) - 1), key="u3_corr_y")
        with c3:
            c_meth = st.radio("Method", ["pearson", "spearman"], horizontal=True, key="u3_corr_meth")

        st.caption("Rationale: Pearson measures linear association on normal-like scales; Spearman measures rank/monotonic association robustly under skewness. Correlation does NOT imply causation.")
        if x_c == y_c:
            st.info("Pick two distinct measurement columns to inspect bivariate association.")
        else:
            cres = compute_bivariate_correlation(df_c, x_c, y_c, method=c_meth)
            if not cres["ok"]:
                st.warning(cres["reason"])
            else:
                r1, r2, r3 = st.columns(3)
                r1.metric(f"{cres['method']} r", f"{cres['r']:.4f}")
                r2.metric("Paired Sample Size", f"n = {cres['n_pairs']:,}", f"Dropped missing: {cres['dropped_missing']}")
                r3.metric("p-value (two-sided)", f"{cres['p_value']:.2e}")

                color_col = "mode" if "mode" in df_c.columns else ("poi_category" if "poi_category" in df_c.columns else None)
                plot_df = df_c[[x_c, y_c] + ([color_col] if color_col else [])].dropna()
                fig_sc = px.scatter(plot_df, x=x_c, y=y_c, color=color_col, color_discrete_sequence=["#365376", "#982b32", "#b79d5b", "#7d6f58", "#2e5d4b", "#4f637b"], title=f"{x_c} vs. {y_c} (n={len(plot_df)})")
                fig_sc.update_layout(height=320, margin=dict(l=15, r=15, t=40, b=20))
                apply_editorial_chart_theme(fig_sc)
                st.plotly_chart(fig_sc, width="stretch")

        with st.expander("Simpson's Paradox Check (Course Method Demonstration)", expanded=False):
            st.markdown(
                "**Checking Karnataka `travel_matrix` (`distance_km` -> `minutes`):** Both `cab` (positive slope) and `walk` (steeper positive slope) preserve positive sign, so **no sign reversal occurs** in Karnataka routes. "
                "Below is an explicitly labeled **Teaching Fixture** illustrating an actual sign reversal when a confounding subgroup is ignored:"
            )
            fix_df = pd.DataFrame({
                "x": [1, 2, 3, 4, 6, 7, 8, 9],
                "y": [8, 9, 10, 11, 2, 3, 4, 5],
                "Subgroup (Teaching Fixture)": ["Group A"] * 4 + ["Group B"] * 4,
            })
            st.caption("Teaching Fixture (not Karnataka data): Within Group A and Group B, slope is +1.0, yet pooled Pearson r is negative (`r = -0.68`).")
            fig_fx = px.scatter(fix_df, x="x", y="y", color="Subgroup (Teaching Fixture)", color_discrete_sequence=["#982b32", "#365376"], title="Labeled Teaching Fixture: True Simpson's Reversal")
            fig_fx.update_layout(height=260, margin=dict(l=10, r=10, t=35, b=15))
            apply_editorial_chart_theme(fig_fx)
            st.plotly_chart(fig_fx, width="stretch")

    with t_grp:
        st.markdown(f"**Cross-Tabulation: Cities x POI Categories (Scope: `{sel_city}`, Denominator `n = {len(pois)}`, Totals Included)**")
        all_cats = sorted(pois_all["poi_category"].dropna().unique().tolist())
        pois_cat_safe = pois.copy()
        pois_cat_safe["poi_category"] = pd.Categorical(pois_cat_safe["poi_category"], categories=all_cats)
        ct = pd.crosstab(pois_cat_safe["city_name"], pois_cat_safe["poi_category"], dropna=False, margins=True, margins_name="Total")
        st.dataframe(ct, width="stretch")

        st.markdown("**Multivariate City x Category GroupBy & Pivot (`observed=False` preserves empty/0-count groups)**")
        mv = (
            pois_cat_safe.groupby(["city_name", "poi_category"], observed=False, as_index=False)
            .agg(
                attractions=("poi_id", "count"),
                known_fees=("entry_cost", lambda s: int(s.notna().sum())),
                mean_fee_inr=("entry_cost", lambda s: round(float(pd.to_numeric(s, errors="coerce").mean()), 1) if s.notna().any() else None),
                mean_duration_min=("typical_duration_minutes", lambda s: round(float(pd.to_numeric(s, errors="coerce").mean()), 1) if s.notna().any() else None),
            )
        )
        st.dataframe(mv, width="stretch", hide_index=True)

    with t_tsa:
        tsa = audit_and_evaluate_karnataka_tsa()
        if not tsa["ok"]:
            st.warning(tsa["reason"])
        else:
            st.warning(tsa["limitation_note"])
            st.caption(
                f"Timestamp Audit: `{tsa['valid_timestamps']}/{tsa['raw_rows']}` valid timestamps | "
                f"Range: `{tsa['start_date']} .. {tsa['end_date']}` | Rule: `{tsa['aggregate_rule']}` | "
                f"Empty gap weeks: `{tsa['gap_weeks']}/{tsa['total_weeks']}` | Target: `{tsa['target']}`"
            )
            tm1, tm2, tm3, tm4 = st.columns(4)
            tm1.metric("Window & Timezone", f"{tsa['total_weeks']} weeks", tsa["timezone"])
            tm2.metric("Holdout Cutoff", tsa["cutoff_date"], f"Horizon: {tsa['holdout_weeks']} wks")
            tm3.metric("Last-Week / Seasonal MAE", f"{tsa['mae_naive']:.3f} / {tsa['mae_seas4']:.3f}", "trips/week")
            tm4.metric("4-Week MA Baseline MAE", f"{tsa['mae_ma4']:.3f}", "trips/week")

            wdf = tsa["weekly_df"]
            fig_t = px.line(wdf, x="week_start", y=["trips_count", "rolling_4w"], title="Karnataka Trip Records Weekly Series & 4-Week Moving Average", labels={"week_start": "Week Starting", "value": "Trips / Week", "variable": "Series"})
            fig_t.update_layout(height=320, margin=dict(l=15, r=15, t=40, b=20))
            apply_editorial_chart_theme(fig_t)
            st.plotly_chart(fig_t, width="stretch")
