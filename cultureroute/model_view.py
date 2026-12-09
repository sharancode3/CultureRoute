"""Simple Statistical & Syllabus Models View for CultureRoute.

Showcases transparent Unit 3 simple models (Multiple Linear Regression,
Logistic Classifier, K-Means Attraction Clustering) across Karnataka and
SmartTrip, alongside the SmartTrip Weekly Cultural Stops Poisson GLM.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from cultureroute.prediction_model import (
    fit_attraction_kmeans_clusters,
    fit_cultural_logistic_classifier,
    fit_travel_linear_regression,
    load_model_artifact,
    train_and_evaluate_poisson_model,
)
from cultureroute.ui_components import apply_editorial_chart_theme, render_section_banner


@st.fragment
def _render_model_workspace() -> None:
    """Fragmented model workspace with Karnataka vs SmartTrip selector."""
    c_scope, c_desc = st.columns([1.2, 2.8])
    with c_scope:
        dataset_scope = st.selectbox(
            "Dataset Scope (Unit 3 Simple Models)",
            ["Karnataka", "SmartTrip"],
            index=0,
            key="model_dataset_scope",
        )
    with c_desc:
        st.info(
            "All models below are transparent, deterministic statistical/Unit-3 models "
            "(OLS Linear Regression, Logistic Classification, K-Means Segmentation, and Poisson Count GLM)."
        )

    tab_ols, tab_logit, tab_kmeans, tab_poisson = st.tabs([
        "1. OLS Travel Regression",
        "2. Logistic Cultural Classifier",
        "3. K-Means Attraction Clusters",
        "4. Weekly Poisson Count GLM",
    ])

    with tab_ols:
        ols = fit_travel_linear_regression(dataset=dataset_scope)
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric("R-Squared", f"{ols['r2']:.3f}")
        with m2:
            st.metric("MAE (Minutes)", f"{ols['mae']:.2f}")
        with m3:
            st.metric("Intercept", f"{ols['intercept']:.2f} min")
        with m4:
            st.metric("Evaluated Legs", f"{ols['n_rows']:,}")

        c_o1, c_o2 = st.columns([1.0, 1.5])
        with c_o1:
            coef_df = pd.DataFrame([
                {"Feature": "Intercept", "OLS Coefficient (min)": round(ols["intercept"], 3)},
                {"Feature": "distance_km", "OLS Coefficient (min)": round(ols["coef_distance_km"], 3)},
                {"Feature": "is_cab (vs walk)", "OLS Coefficient (min)": round(ols["coef_is_cab"], 3)},
            ])
            st.dataframe(coef_df, use_container_width=True, hide_index=True)
        with c_o2:
            pred_df = ols["eval_df"]
            if not pred_df.empty:
                fig_ols = px.scatter(
                    pred_df,
                    x="actual_minutes",
                    y="predicted_minutes",
                    color="mode" if "mode" in pred_df.columns else None,
                    color_discrete_map={"cab": "#365376", "walk": "#982b32"},
                    title=f"OLS Actual vs. Predicted ({dataset_scope})",
                    labels={"actual_minutes": "Actual Duration (min)", "predicted_minutes": "Predicted Duration (min)"},
                )
                max_v = float(max(pred_df["actual_minutes"].max(), pred_df["predicted_minutes"].max(), 10.0))
                fig_ols.add_trace(
                    go.Scatter(x=[0, max_v], y=[0, max_v], mode="lines", name="Ideal y=x", line=dict(color="#292925", dash="dash"))
                )
                fig_ols.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=20))
                apply_editorial_chart_theme(fig_ols)
                st.plotly_chart(fig_ols, use_container_width=True)

    with tab_logit:
        logit = fit_cultural_logistic_classifier(dataset=dataset_scope)
        l1, l2 = st.columns(2)
        with l1:
            st.metric("Holdout Accuracy", f"{logit['accuracy']:.1%}")
        with l2:
            st.metric("Evaluated Attractions", f"{logit['n_rows']:,}")

        st.dataframe(logit["coef_df"], use_container_width=True, hide_index=True)
        st.caption("Predicts whether an attraction belongs to the cultural domain (heritage, museum, temple, food) from entry cost, visit duration, and popularity.")

    with tab_kmeans:
        k_clusters = st.slider("Number of Clusters (k)", min_value=2, max_value=5, value=3, key="kmeans_k_slider")
        km = fit_attraction_kmeans_clusters(dataset=dataset_scope, n_clusters=k_clusters)
        k_c1, k_c2 = st.columns([1.1, 1.4])
        with k_c1:
            st.metric("Attractions Clustered", f"{len(km['clustered_df']):,}")
            st.dataframe(km["summary_df"], use_container_width=True, hide_index=True)
        with k_c2:
            pts = km["clustered_df"].copy()
            if not pts.empty:
                if "cluster" in pts.columns:
                    pts["cluster"] = "Cluster " + pts["cluster"].astype(str)
                fig_km = px.scatter(
                    pts,
                    x="entry_cost",
                    y="typical_duration_minutes",
                    color="cluster" if "cluster" in pts.columns else None,
                    hover_data=[c for c in ["name", "poi_category", "city_name"] if c in pts.columns],
                    color_discrete_sequence=["#982b32", "#365376", "#b79d5b", "#2e5d4b", "#7d6f58"],
                    title=f"K-Means Clusters ({dataset_scope}, k={k_clusters})",
                    labels={"entry_cost": "Entry Cost (INR)", "typical_duration_minutes": "Typical Visit (min)"},
                )
                fig_km.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=20))
                apply_editorial_chart_theme(fig_km)
                st.plotly_chart(fig_km, use_container_width=True)

    with tab_poisson:
        artifact = load_model_artifact()
        if artifact is None or "dated_prediction" not in artifact:
            artifact = train_and_evaluate_poisson_model(save_artifact=True)

        dated_pred = artifact["dated_prediction"]
        metrics = artifact["metrics"]
        p1, p2, p3, p4 = st.columns(4)
        with p1:
            st.metric("Next Forecast Week", str(dated_pred["target_week_start"]))
        with p2:
            st.metric("Predicted Cultural Stops", f"{dated_pred['total_predicted_interactions']:.1f}")
        with p3:
            st.metric("Holdout Poisson MAE", f"{metrics['model_mae']:.3f}")
        with p4:
            st.metric("Prev-Week Baseline MAE", f"{metrics['baseline_prev_mae']:.3f}")

        city_preds = pd.DataFrame(dated_pred.get("city_predictions", []))
        if not city_preds.empty:
            fig_p = px.bar(
                city_preds.sort_values("predicted_interactions", ascending=False).head(15),
                x="city_name",
                y="predicted_interactions",
                color_discrete_sequence=["#982b32"],
                title=f"Top 15 Cities: Predicted Weekly Cultural Stops ({dated_pred['target_week_start']})",
                labels={"city_name": "City", "predicted_interactions": "Predicted Stops"},
            )
            fig_p.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=20))
            apply_editorial_chart_theme(fig_p)
            st.plotly_chart(fig_p, use_container_width=True)

        params = artifact.get("model_parameters", {})
        if params:
            st.markdown("**Poisson GLM Fitted Parameters**")
            st.json(params)


def render_model_screen() -> None:
    """Render Screen 8: Prediction Model & Unit 3 Statistical Models."""
    render_section_banner(
        section_key="model",
        title_html="Prediction &amp; <em>Statistical Models</em>",
        subtitle="Transparent Unit 3 simple models (OLS Linear Regression, Logistic Classification, K-Means Clustering) plus Weekly Cultural Stops Poisson GLM.",
        kicker="07 / UNIT 3 SIMPLE MODELS & POISSON GLM",
    )
    _render_model_workspace()
