"""CultureRoute Simple Predictive & Syllabus Unit 3 Models Engine.

Provides clean, interpretable models aligned strictly with DEV Unit 3:
1. Multiple Linear Regression (OLS):
   - Predicts directed leg duration (minutes) and carbon (kg) from distance & mode
     across Karnataka (424 legs) or SmartTrip India (4,832 legs).
2. Logistic Regression Classifier:
   - Classifies cultural vs non-cultural attractions from cost, duration, popularity, and value.
3. K-Means Cluster Analysis:
   - Segments Karnataka (60 POIs) or SmartTrip (675 POIs) into tourism profiles.
4. Weekly Cultural Stops Count GLM (PoissonRegressor):
   - Chronological panel across 45 SmartTrip Indian cities using trip creation weeks
     (strict past-only lag_1, lag_2, trailing_4w_mean) with 95% Poisson CI.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from functools import lru_cache
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, LogisticRegression, PoissonRegressor
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from cultureroute.study_data import (
    CULTURAL_CATEGORIES,
    _scoped_selected_sql,
    load_karnataka_table,
    open_study_database,
)

ARTIFACT_DIR = Path(__file__).resolve().parent.parent / "models"
ARTIFACT_PATH = ARTIFACT_DIR / "poisson_model_artifact.json"


@dataclass(frozen=True)
class PanelDataset:
    panel_df: pd.DataFrame
    eligible_df: pd.DataFrame
    train_df: pd.DataFrame
    test_df: pd.DataFrame
    cities: List[Dict[str, Any]]
    complete_weeks: List[date]
    total_cities: int
    total_weeks: int
    total_panel_rows: int
    qualifying_actions: int
    zero_count_rows: int
    eligible_rows: int
    train_rows: int
    test_rows: int


@dataclass(frozen=True)
class ModelEvaluation:
    model_family: str
    alpha: float
    train_rows: int
    test_rows: int
    test_weeks_count: int
    test_start_week: str
    test_end_week: str
    model_mae: float
    baseline_prev_mae: float
    baseline_4w_mae: float
    model_rmse: float
    baseline_prev_rmse: float
    baseline_4w_rmse: float
    zero_targets_count: int
    zero_model_mae: float
    zero_base_prev_mae: float
    zero_base_4w_mae: float
    nonzero_targets_count: int
    nonzero_model_mae: float
    nonzero_base_prev_mae: float
    nonzero_base_4w_mae: float
    test_predictions_df: pd.DataFrame


@dataclass(frozen=True)
class DatedPredictionResult:
    target_week_start: str
    snapshot_cutoff: str
    city_predictions: List[Dict[str, Any]]
    total_predicted_interactions: float


# ------------------------------------------------------------------------------
# Unit 3 Simple Models (Linear Regression, Logistic Regression, K-Means)
# ------------------------------------------------------------------------------

@lru_cache(maxsize=8)
def fit_travel_linear_regression(dataset: str = "Karnataka") -> Dict[str, Any]:
    """Fit OLS Multiple Linear Regression predicting travel minutes from distance_km and mode."""
    if dataset.lower().startswith("karnataka"):
        df = load_karnataka_table("karnataka_travel_matrix.csv").copy()
    else:
        with open_study_database() as smart:
            df = pd.read_sql_query("""
                SELECT m.mode, m.minutes, m.distance_km, m.carbon_kg, m.cost, c.name as city_name
                FROM poi_travel_matrix m
                JOIN activities_poi a ON a.poi_id = m.origin_poi_id
                JOIN cities c ON c.city_id = a.city_id
                WHERE c.country_code = 'IN'
            """, smart)

    df = df.dropna(subset=["distance_km", "minutes", "mode"]).copy()
    df["is_cab"] = (df["mode"] == "cab").astype(int)

    X = df[["distance_km", "is_cab"]]
    y = pd.to_numeric(df["minutes"], errors="coerce")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

    reg = LinearRegression().fit(X_train, y_train)
    y_pred = reg.predict(X_test)

    eval_df = X_test.copy()
    eval_df["mode"] = np.where(eval_df["is_cab"] == 1, "cab", "walk")
    eval_df["actual_minutes"] = y_test.values
    eval_df["predicted_minutes"] = np.round(y_pred, 2)
    eval_df["residual"] = np.round(eval_df["actual_minutes"] - eval_df["predicted_minutes"], 2)

    return {
        "dataset": dataset,
        "n_rows": len(df),
        "r2": round(float(r2_score(y_test, y_pred)), 4),
        "mae": round(float(mean_absolute_error(y_test, y_pred)), 3),
        "rmse": round(float(root_mean_squared_error(y_test, y_pred)), 3),
        "intercept": round(float(reg.intercept_), 3),
        "coef_distance_km": round(float(reg.coef_[0]), 3),
        "coef_is_cab": round(float(reg.coef_[1]), 3),
        "eval_df": eval_df.reset_index(drop=True),
    }


@lru_cache(maxsize=8)
def fit_cultural_logistic_classifier(dataset: str = "Karnataka") -> Dict[str, Any]:
    """Fit Logistic Regression classifying cultural vs non-cultural attractions."""
    if dataset.lower().startswith("karnataka"):
        df = load_karnataka_table("karnataka_attractions_poi.csv").copy()
    else:
        with open_study_database() as smart:
            df = pd.read_sql_query("""
                SELECT a.poi_id, a.name, c.name as city_name, a.poi_category,
                       CAST(a.entry_cost AS REAL) as entry_cost,
                       a.typical_duration_minutes, a.popularity_score, a.value_score
                FROM activities_poi a JOIN cities c USING(city_id)
                WHERE c.country_code = 'IN'
            """, smart)

    feat_cols = ["entry_cost", "typical_duration_minutes", "popularity_score", "value_score"]
    df = df.dropna(subset=feat_cols + ["poi_category"]).copy()
    df["is_cultural"] = df["poi_category"].isin(CULTURAL_CATEGORIES).astype(int)

    X = df[feat_cols].apply(pd.to_numeric, errors="coerce")
    y = df["is_cultural"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=500, random_state=42)),
    ])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]

    clf = pipe.named_steps["clf"]
    coef_df = pd.DataFrame({
        "Feature": feat_cols,
        "Std Coefficient": np.round(clf.coef_[0], 3),
        "Odds Ratio": np.round(np.exp(clf.coef_[0]), 3),
    })

    return {
        "dataset": dataset,
        "n_rows": len(df),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "coef_df": coef_df,
        "test_probs": pd.DataFrame({
            "actual_cultural": y_test.values,
            "pred_cultural": y_pred,
            "prob_cultural": np.round(y_prob, 3),
        }),
    }


@lru_cache(maxsize=12)
def fit_attraction_kmeans_clusters(dataset: str = "Karnataka", n_clusters: int = 3) -> Dict[str, Any]:
    """Fit K-Means Cluster Analysis segmenting attractions by cost, duration, and popularity."""
    if dataset.lower().startswith("karnataka"):
        df = load_karnataka_table("karnataka_attractions_poi.csv").copy()
    else:
        with open_study_database() as smart:
            df = pd.read_sql_query("""
                SELECT a.poi_id, a.name, c.name as city_name, a.poi_category,
                       CAST(a.entry_cost AS REAL) as entry_cost,
                       a.typical_duration_minutes, a.popularity_score, a.value_score
                FROM activities_poi a JOIN cities c USING(city_id)
                WHERE c.country_code = 'IN'
            """, smart)

    feat_cols = ["entry_cost", "typical_duration_minutes", "popularity_score", "value_score"]
    df = df.dropna(subset=feat_cols).copy()
    X = StandardScaler().fit_transform(df[feat_cols].apply(pd.to_numeric, errors="coerce"))
    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=42)
    df["cluster_id"] = km.fit_predict(X)
    df["Cluster"] = df["cluster_id"].map(lambda c: f"Cluster {c + 1}")

    summary_df = (
        df.groupby("Cluster")
        .agg(
            attractions=("poi_id", "count"),
            avg_cost=("entry_cost", "mean"),
            avg_duration_min=("typical_duration_minutes", "mean"),
            avg_popularity=("popularity_score", "mean"),
            avg_value=("value_score", "mean"),
        )
        .round(2)
        .reset_index()
    )
    return {
        "dataset": dataset,
        "n_clusters": n_clusters,
        "clustered_df": df,
        "summary_df": summary_df,
    }


# ------------------------------------------------------------------------------
# Pure SmartTrip Weekly Scheduled Cultural Stops Panel & Poisson GLM
# ------------------------------------------------------------------------------

@lru_cache(maxsize=1)
def build_city_week_panel() -> PanelDataset:
    """Build 45 SmartTrip Indian cities x weekly scheduled cultural stops panel."""
    with open_study_database() as smart:
        city_rows = smart.execute(
            "SELECT city_id, name, state FROM cities WHERE country_code='IN' ORDER BY city_id"
        ).fetchall()
        cities = [{"city_id": r["city_id"], "name": r["name"], "state": r["state"]} for r in city_rows]

        cultural_pred = "('heritage','museum','religious','food')"
        actions = smart.execute(
            _scoped_selected_sql("t.created_at, c.city_id, c.name as city_name")
            + f" AND a.poi_category IN {cultural_pred}"
        ).fetchall()

    week_counter: Counter = Counter()
    for ts, cid, cname in actions:
        d = datetime.fromisoformat(str(ts)).date()
        week_counter[d - timedelta(days=d.weekday())] += 1

    sorted_mondays = sorted(week_counter.keys())
    complete_mondays = sorted_mondays[:-1] if len(sorted_mondays) > 12 else sorted_mondays
    complete_set = set(complete_mondays)

    city_week_counts: Counter = Counter()
    qualifying_count = 0
    for ts, cid, cname in actions:
        d = datetime.fromisoformat(str(ts)).date()
        m = d - timedelta(days=d.weekday())
        if m in complete_set:
            city_week_counts[(cid, m)] += 1
            qualifying_count += 1

    records = []
    for c in cities:
        cid = c["city_id"]
        cname = c["name"]
        for m in complete_mondays:
            records.append({
                "city_id": cid,
                "city_name": cname,
                "state": c["state"],
                "week_start": str(m),
                "interaction_count": city_week_counts.get((cid, m), 0),
            })

    panel_df = pd.DataFrame(records)
    panel_df["week_date"] = pd.to_datetime(panel_df["week_start"])
    panel_df = panel_df.sort_values(["city_id", "week_date"]).reset_index(drop=True)

    panel_df["lag_1"] = panel_df.groupby("city_id")["interaction_count"].shift(1)
    panel_df["lag_2"] = panel_df.groupby("city_id")["interaction_count"].shift(2)
    panel_df["trailing_4w_mean"] = (
        panel_df.groupby("city_id")["interaction_count"]
        .shift(1)
        .rolling(4, min_periods=4)
        .mean()
    )

    eligible_df = panel_df.dropna(subset=["lag_1", "lag_2", "trailing_4w_mean"]).copy().reset_index(drop=True)
    eligible_weeks = sorted(eligible_df["week_start"].unique())
    eval_n = min(10, max(2, len(eligible_weeks) // 4))
    test_weeks = eligible_weeks[-eval_n:]
    train_weeks = eligible_weeks[:-eval_n]

    train_df = eligible_df[eligible_df["week_start"].isin(train_weeks)].copy().reset_index(drop=True)
    test_df = eligible_df[eligible_df["week_start"].isin(test_weeks)].copy().reset_index(drop=True)
    zero_count = int((panel_df["interaction_count"] == 0).sum())

    return PanelDataset(
        panel_df=panel_df,
        eligible_df=eligible_df,
        train_df=train_df,
        test_df=test_df,
        cities=cities,
        complete_weeks=complete_mondays,
        total_cities=len(cities),
        total_weeks=len(complete_mondays),
        total_panel_rows=len(panel_df),
        qualifying_actions=qualifying_count,
        zero_count_rows=zero_count,
        eligible_rows=len(eligible_df),
        train_rows=len(train_df),
        test_rows=len(test_df),
    )


def train_and_evaluate_poisson_model(
    alpha: float = 1.0, save_artifact: bool = True
) -> Tuple[ModelEvaluation, DatedPredictionResult, Pipeline]:
    """Train PoissonRegressor on SmartTrip cultural scheduled stops and evaluate on holdout."""
    dataset = build_city_week_panel()
    features = ["city_id", "lag_1", "lag_2", "trailing_4w_mean"]

    X_train = dataset.train_df[features]
    y_train = dataset.train_df["interaction_count"]
    X_test = dataset.test_df[features]
    y_test = dataset.test_df["interaction_count"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("city", OneHotEncoder(drop="first", handle_unknown="ignore"), ["city_id"]),
            ("num", "passthrough", ["lag_1", "lag_2", "trailing_4w_mean"]),
        ]
    )
    pipeline = Pipeline([
        ("prep", preprocessor),
        ("reg", PoissonRegressor(alpha=alpha, max_iter=300)),
    ])
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    eval_df = dataset.test_df.copy()
    eval_df["y_pred"] = y_pred
    eval_df["base_prev"] = eval_df["lag_1"]
    eval_df["base_4w"] = eval_df["trailing_4w_mean"]
    eval_df["model_abs_err"] = (eval_df["interaction_count"] - eval_df["y_pred"]).abs()
    eval_df["base_prev_abs_err"] = (eval_df["interaction_count"] - eval_df["base_prev"]).abs()
    eval_df["base_4w_abs_err"] = (eval_df["interaction_count"] - eval_df["base_4w"]).abs()

    m_mae = float(mean_absolute_error(y_test, y_pred))
    bp_mae = float(mean_absolute_error(y_test, eval_df["base_prev"]))
    b4_mae = float(mean_absolute_error(y_test, eval_df["base_4w"]))

    m_rmse = float(root_mean_squared_error(y_test, y_pred))
    bp_rmse = float(root_mean_squared_error(y_test, eval_df["base_prev"]))
    b4_rmse = float(root_mean_squared_error(y_test, eval_df["base_4w"]))

    zero_mask = y_test == 0
    zero_cnt = int(zero_mask.sum())
    z_m_mae = float(mean_absolute_error(y_test[zero_mask], y_pred[zero_mask])) if zero_cnt else 0.0
    z_bp_mae = float(mean_absolute_error(y_test[zero_mask], eval_df.loc[zero_mask, "base_prev"])) if zero_cnt else 0.0
    z_b4_mae = float(mean_absolute_error(y_test[zero_mask], eval_df.loc[zero_mask, "base_4w"])) if zero_cnt else 0.0

    nonzero_mask = ~zero_mask
    nonzero_cnt = int(nonzero_mask.sum())
    nz_m_mae = float(mean_absolute_error(y_test[nonzero_mask], y_pred[nonzero_mask])) if nonzero_cnt else 0.0
    nz_bp_mae = float(mean_absolute_error(y_test[nonzero_mask], eval_df.loc[nonzero_mask, "base_prev"])) if nonzero_cnt else 0.0
    nz_b4_mae = float(mean_absolute_error(y_test[nonzero_mask], eval_df.loc[nonzero_mask, "base_4w"])) if nonzero_cnt else 0.0

    test_weeks = sorted(eval_df["week_start"].unique())
    evaluation = ModelEvaluation(
        model_family="PoissonRegressor",
        alpha=alpha,
        train_rows=len(dataset.train_df),
        test_rows=len(dataset.test_df),
        test_weeks_count=len(test_weeks),
        test_start_week=test_weeks[0],
        test_end_week=test_weeks[-1],
        model_mae=round(m_mae, 4),
        baseline_prev_mae=round(bp_mae, 4),
        baseline_4w_mae=round(b4_mae, 4),
        model_rmse=round(m_rmse, 4),
        baseline_prev_rmse=round(bp_rmse, 4),
        baseline_4w_rmse=round(b4_rmse, 4),
        zero_targets_count=zero_cnt,
        zero_model_mae=round(z_m_mae, 4),
        zero_base_prev_mae=round(z_bp_mae, 4),
        zero_base_4w_mae=round(z_b4_mae, 4),
        nonzero_targets_count=nonzero_cnt,
        nonzero_model_mae=round(nz_m_mae, 4),
        nonzero_base_prev_mae=round(nz_bp_mae, 4),
        nonzero_base_4w_mae=round(nz_b4_mae, 4),
        test_predictions_df=eval_df,
    )

    last_4_weeks = dataset.complete_weeks[-4:]
    w_last = str(dataset.complete_weeks[-1])
    w_prev = str(dataset.complete_weeks[-2])
    next_week_start = str(dataset.complete_weeks[-1] + timedelta(days=7))
    last_4_str = [str(w) for w in last_4_weeks]

    future_rows = []
    for c in dataset.cities:
        cid = c["city_id"]
        c_df = dataset.panel_df[dataset.panel_df["city_id"] == cid]
        l1 = float(c_df[c_df["week_start"] == w_last]["interaction_count"].values[0])
        l2 = float(c_df[c_df["week_start"] == w_prev]["interaction_count"].values[0])
        t4m = float(c_df[c_df["week_start"].isin(last_4_str)]["interaction_count"].values.mean())
        future_rows.append({
            "city_id": cid,
            "city_name": c["name"],
            "state": c["state"],
            "lag_1": l1,
            "lag_2": l2,
            "trailing_4w_mean": round(t4m, 2),
        })

    future_df = pd.DataFrame(future_rows)
    pred_values = pipeline.predict(future_df[features])
    future_df["predicted_interactions"] = np.round(pred_values, 3)
    future_df["ci_lower_95"] = [max(0.0, min(float(np.round(p, 3)), float(poisson.ppf(0.025, max(1e-5, p))))) for p in pred_values]
    future_df["ci_upper_95"] = [max(float(np.round(p, 3)), float(poisson.ppf(0.975, max(1e-5, p)))) for p in pred_values]
    future_df = future_df.sort_values("predicted_interactions", ascending=False).reset_index(drop=True)

    dated_result = DatedPredictionResult(
        target_week_start=next_week_start,
        snapshot_cutoff=w_last,
        city_predictions=future_df.to_dict(orient="records"),
        total_predicted_interactions=round(float(future_df["predicted_interactions"].sum()), 2),
    )

    if save_artifact:
        save_model_artifact(evaluation, dated_result, pipeline, dataset)

    return evaluation, dated_result, pipeline


def save_model_artifact(
    eval_result: ModelEvaluation,
    dated_result: DatedPredictionResult,
    model: Pipeline,
    dataset: PanelDataset,
) -> None:
    """Save model provenance, metrics, and dated predictions to JSON artifact."""
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    reg: PoissonRegressor = model.named_steps["reg"]

    artifact = {
        "metadata": {
            "model_family": "sklearn.linear_model.PoissonRegressor",
            "alpha": eval_result.alpha,
            "trained_at": datetime.now().isoformat(),
            "target": "weekly_cultural_scheduled_stops_per_city",
            "grain": "city_week",
            "source": "SmartTrip (1).zip",
            "study_cities": dataset.total_cities,
            "complete_weeks": dataset.total_weeks,
            "panel_total_rows": dataset.total_panel_rows,
            "zero_count_city_weeks": dataset.zero_count_rows,
            "qualifying_actions_in_panel": dataset.qualifying_actions,
            "eligible_panel_rows": dataset.eligible_rows,
            "train_rows": eval_result.train_rows,
            "test_rows": eval_result.test_rows,
            "test_weeks_count": eval_result.test_weeks_count,
            "test_start_week": eval_result.test_start_week,
            "test_end_week": eval_result.test_end_week,
            "features": ["city_id", "lag_1", "lag_2", "trailing_4w_mean"],
        },
        "model_parameters": {
            "intercept": float(reg.intercept_),
            "coef_count": len(reg.coef_),
            "lag_1_coef": float(reg.coef_[-3]),
            "lag_2_coef": float(reg.coef_[-2]),
            "trailing_4w_mean_coef": float(reg.coef_[-1]),
        },
        "metrics": {
            "model_mae": eval_result.model_mae,
            "baseline_prev_mae": eval_result.baseline_prev_mae,
            "baseline_4w_mae": eval_result.baseline_4w_mae,
            "model_rmse": eval_result.model_rmse,
            "baseline_prev_rmse": eval_result.baseline_prev_rmse,
            "baseline_4w_rmse": eval_result.baseline_4w_rmse,
            "zero_targets_count": eval_result.zero_targets_count,
            "zero_model_mae": eval_result.zero_model_mae,
            "zero_base_prev_mae": eval_result.zero_base_prev_mae,
            "zero_base_4w_mae": eval_result.zero_base_4w_mae,
            "nonzero_targets_count": eval_result.nonzero_targets_count,
            "nonzero_model_mae": eval_result.nonzero_model_mae,
            "nonzero_base_prev_mae": eval_result.nonzero_base_prev_mae,
            "nonzero_base_4w_mae": eval_result.nonzero_base_4w_mae,
        },
        "dated_prediction": {
            "target_week_start": dated_result.target_week_start,
            "snapshot_cutoff": dated_result.snapshot_cutoff,
            "total_predicted_interactions": dated_result.total_predicted_interactions,
            "city_predictions": dated_result.city_predictions,
        },
    }
    ARTIFACT_PATH.write_text(json.dumps(artifact, indent=2), encoding="utf-8")


def load_model_artifact() -> Optional[Dict[str, Any]]:
    """Load model artifact from models/poisson_model_artifact.json if valid."""
    if not ARTIFACT_PATH.exists():
        return None
    try:
        data = json.loads(ARTIFACT_PATH.read_text(encoding="utf-8"))
        if "dated_prediction" not in data or data.get("metadata", {}).get("source") != "SmartTrip (1).zip":
            return None
        return data
    except Exception:
        return None
