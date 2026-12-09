"""CultureRoute Statistical Analytics & Time Series Engine (Units 1–4).

Operates strictly on SmartTrip (PS-01.db, 18 tables / 32,627 rows) and
karnataka_data/ (13 files / 1,770 rows) without WanderMatch dependencies.

Provides:
1. Cultural Share Analysis (Separate Denominators):
   - SmartTrip Listings share: 211 / 675 = 31.3%
   - SmartTrip Selected Stops share: 961 / 3,191 = 30.1%
   - Karnataka Listings share: 19 / 60 = 31.7%
   - Karnataka Selected Stops share: computed directly from karnataka_itinerary_stops.csv
2. Unit 3 Descriptive Statistics & Shape Diagnostics:
   - Mean, Median, Mode, Variance, Std Dev, Q1, Q3, IQR, 1.5*IQR bounds,
     Skewness, and Fisher Excess Kurtosis (Leptokurtic / Mesokurtic / Platykurtic).
3. Unit 3 Correlation, Multivariate & Simpson's Paradox Analysis:
   - Pearson correlation matrix + p-values (`scipy.stats.pearsonr`).
   - Pooled vs stratified regression slopes demonstrating Simpson's Paradox.
4. Unit 3 Time-Series Analysis & Forecasting:
   - Continuous weekly cultural scheduled stops (`trips.created_at`) in SmartTrip
     and weekly Karnataka engagement (`karnataka_user_interactions.csv`).
   - Classical moving-average Trend + Seasonal + Residual decomposition.
   - Out-of-sample evaluation (Previous-Week vs 4-Week Moving Average).
5. Unit 2 Missing Footfall Imputation & Lognormal MLE:
   - 225 Indian events, 46 preserved NULL values, 143 train / 36 holdout split.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import lru_cache
import math
import statistics
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from cultureroute.study_data import (
    CULTURAL_CATEGORIES,
    _scoped_selected_sql,
    load_karnataka_table,
    open_study_database,
)

CULTURAL_SET = set(CULTURAL_CATEGORIES)


@dataclass(frozen=True)
class CulturalShareMetric:
    population: str
    numerator: int
    denominator: int
    share_ratio: float
    share_percent: float
    share_display: str
    definition: str


@dataclass(frozen=True)
class PriceDescriptives:
    sample_size: int
    free_count: int
    free_percent: float
    paid_count: int
    paid_percent: float
    mean_price: float
    median_price: float
    std_price: float
    q1_price: float
    q3_price: float
    iqr_price: float
    min_price: float
    max_price: float


@dataclass(frozen=True)
class ForecastWeek:
    week_start: str
    actual: int
    model1_pred: Optional[float]
    model2_pred: Optional[float]
    model1_error: Optional[float]
    model2_error: Optional[float]
    is_evaluation_window: bool


@dataclass(frozen=True)
class ForecastReport:
    total_complete_weeks: int
    evaluated_weeks_count: int
    model1_name: str
    model1_mae: float
    model2_name: str
    model2_mae: float
    weekly_series: List[ForecastWeek]
    next_week_start: Optional[str] = None
    next_week_model1: Optional[float] = None
    next_week_model2: Optional[float] = None


@dataclass(frozen=True)
class FootfallImputationReport:
    total_events: int
    missing_count: int
    known_count: int
    train_count: int
    holdout_count: int
    mean_train_val: float
    median_train_val: float
    mle_mu: float
    mle_sigma: float
    mle_median_val: float
    mean_holdout_mae: float
    median_holdout_mae: float
    mle_holdout_mae: float
    recommended_imputer: str
    events_imputed: List[Dict[str, Any]]


@lru_cache(maxsize=16)
def compute_cultural_shares() -> Dict[str, CulturalShareMetric]:
    """Compute audited cultural representation across SmartTrip and Karnataka populations."""
    with open_study_database() as smart:
        poi_total = int(
            smart.execute(
                "SELECT count(*) FROM activities_poi a JOIN cities c USING(city_id) WHERE c.country_code='IN'"
            ).fetchone()[0]
        )
        cultural_poi = int(
            smart.execute(
                "SELECT count(*) FROM activities_poi a JOIN cities c USING(city_id) "
                "WHERE c.country_code='IN' AND a.poi_category IN ('heritage','museum','religious','food')"
            ).fetchone()[0]
        )

        stops_total = int(smart.execute(_scoped_selected_sql()).fetchone()[0])
        cultural_stops = int(
            smart.execute(
                _scoped_selected_sql() + " AND a.poi_category IN ('heritage','museum','religious','food')"
            ).fetchone()[0]
        )

    ka_pois = load_karnataka_table("karnataka_attractions_poi.csv")
    ka_poi_total = len(ka_pois)
    ka_cultural_poi = int(ka_pois["poi_category"].isin(CULTURAL_SET).sum())

    ka_stops = load_karnataka_table("karnataka_itinerary_stops.csv")
    ka_stops_valid = ka_stops[
        (ka_stops["trip_status"] != "cancelled")
        & (ka_stops["itinerary_active"] == 1)
        & (ka_stops["status"] == "confirmed")
    ]
    ka_stops_total = len(ka_stops_valid)
    ka_cultural_stops = int(ka_stops_valid["poi_category"].isin(CULTURAL_SET).sum())

    def _make_metric(pop: str, num: int, den: int, desc: str) -> CulturalShareMetric:
        ratio = num / den if den else 0.0
        pct = round(ratio * 100.0, 1)
        return CulturalShareMetric(
            population=pop,
            numerator=num,
            denominator=den,
            share_ratio=ratio,
            share_percent=pct,
            share_display=f"{pct:.1f}%",
            definition=desc,
        )

    return {
        "listings": _make_metric(
            "SmartTrip Catalog Listings (India)",
            cultural_poi,
            poi_total,
            "Proportion of 675 SmartTrip Indian attractions classified as heritage, museum, religious, or food.",
        ),
        "planned_stops": _make_metric(
            "SmartTrip Scheduled Stops (India)",
            cultural_stops,
            stops_total,
            "Proportion of 3,191 confirmed itinerary stops on non-cancelled Indian trips visiting cultural attractions.",
        ),
        "karnataka_listings": _make_metric(
            "Karnataka Catalog Listings",
            ka_cultural_poi,
            ka_poi_total,
            "Proportion of 60 Karnataka attractions across Bengaluru, Gokarna, Hampi, and Mysuru in cultural categories.",
        ),
        "karnataka_stops": _make_metric(
            "Karnataka Scheduled Stops",
            ka_cultural_stops,
            ka_stops_total,
            "Proportion of confirmed itinerary stops inside Karnataka trips visiting cultural attractions.",
        ),
    }


@lru_cache(maxsize=16)
def compute_price_descriptives(scope: str = "SmartTrip") -> Tuple[PriceDescriptives, pd.DataFrame]:
    """Compute parametric and non-parametric summary statistics on attraction entry prices."""
    if scope.lower().startswith("karnataka"):
        raw_df = load_karnataka_table("karnataka_attractions_poi.csv")
        df = pd.DataFrame({
            "poi_id": raw_df["poi_id"],
            "name": raw_df["name"],
            "poi_category": raw_df["poi_category"],
            "city_name": raw_df["city_name"],
            "price": pd.to_numeric(raw_df["entry_cost"], errors="coerce"),
        }).sort_values("price").reset_index(drop=True)
    else:
        with open_study_database() as smart:
            rows = smart.execute("""
                SELECT a.poi_id, a.name, a.poi_category, c.name as city_name, CAST(a.entry_cost AS REAL) as price
                FROM activities_poi a
                JOIN cities c USING(city_id)
                WHERE c.country_code = 'IN'
                ORDER BY price ASC
            """).fetchall()
        df = pd.DataFrame([dict(r) for r in rows])

    prices = df["price"].dropna().tolist()
    n = len(prices)
    free_count = sum(1 for p in prices if p == 0.0)
    paid_count = n - free_count
    mean_val = statistics.mean(prices) if n else 0.0
    median_val = statistics.median(prices) if n else 0.0
    std_val = statistics.stdev(prices) if n > 1 else 0.0

    q1 = float(np.percentile(prices, 25)) if n else 0.0
    q3 = float(np.percentile(prices, 75)) if n else 0.0
    iqr = q3 - q1

    summary = PriceDescriptives(
        sample_size=n,
        free_count=free_count,
        free_percent=round((free_count / n) * 100, 1) if n else 0.0,
        paid_count=paid_count,
        paid_percent=round((paid_count / n) * 100, 1) if n else 0.0,
        mean_price=round(mean_val, 2),
        median_price=round(median_val, 2),
        std_price=round(std_val, 2),
        q1_price=round(q1, 2),
        q3_price=round(q3, 2),
        iqr_price=round(iqr, 2),
        min_price=round(min(prices), 2) if n else 0.0,
        max_price=round(max(prices), 2) if n else 0.0,
    )
    return summary, df


@lru_cache(maxsize=16)
def compute_descriptive_shape_stats(dataset: str = "Karnataka") -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute Unit 3 descriptive, dispersion, skewness, excess kurtosis, and outlier stats."""
    if dataset.lower().startswith("karnataka"):
        df = load_karnataka_table("karnataka_attractions_poi.csv").copy()
    else:
        with open_study_database() as smart:
            df = pd.read_sql_query("""
                SELECT a.poi_id, a.name, c.name as city_name, a.poi_category, a.accessibility,
                       CAST(a.entry_cost AS REAL) as entry_cost,
                       a.typical_duration_minutes, a.popularity_score, a.value_score, a.carbon_kg
                FROM activities_poi a JOIN cities c USING(city_id)
                WHERE c.country_code = 'IN'
            """, smart)

    numeric_cols = [
        c for c in ["entry_cost", "typical_duration_minutes", "popularity_score", "value_score", "carbon_kg"]
        if c in df.columns
    ]
    rows: List[Dict[str, Any]] = []
    for col in numeric_cols:
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        if s.empty:
            continue
        arr = s.to_numpy(dtype=float)
        q1, med, q3 = np.percentile(arr, [25, 50, 75])
        iqr = float(q3 - q1)
        iqr_low = float(q1 - 1.5 * iqr)
        iqr_high = float(q3 + 1.5 * iqr)
        iqr_outliers = int(((arr < iqr_low) | (arr > iqr_high)).sum())

        std_val = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
        z_outliers = int((np.abs((arr - np.mean(arr)) / std_val) > 3.0).sum()) if std_val > 0 else 0

        skew_val = float(stats.skew(arr, bias=False)) if len(arr) > 2 and std_val > 0 else 0.0
        kurt_val = float(stats.kurtosis(arr, fisher=True, bias=False)) if len(arr) > 3 and std_val > 0 else 0.0
        if kurt_val > 0.5:
            k_label = "Leptokurtic (heavy tails)"
        elif kurt_val < -0.5:
            k_label = "Platykurtic (light tails)"
        else:
            k_label = "Mesokurtic (near normal)"

        mode_series = s.mode()
        mode_val = float(mode_series.iloc[0]) if not mode_series.empty else float(med)

        rows.append({
            "Column": col,
            "Count": int(len(arr)),
            "Mean": round(float(np.mean(arr)), 2),
            "Median": round(float(med), 2),
            "Mode": round(mode_val, 2),
            "Variance": round(float(np.var(arr, ddof=1)) if len(arr) > 1 else 0.0, 2),
            "Std Dev": round(std_val, 2),
            "Q1": round(float(q1), 2),
            "Q3": round(float(q3), 2),
            "IQR": round(iqr, 2),
            "Skewness": round(skew_val, 3),
            "Excess Kurtosis": round(kurt_val, 3),
            "Kurtosis Type": k_label,
            "IQR Outliers (1.5x)": iqr_outliers,
            "Z-Score Outliers (|z|>3)": z_outliers,
        })
    return pd.DataFrame(rows), df


@lru_cache(maxsize=8)
def compute_weekly_forecast_backtest(dataset: str = "SmartTrip") -> ForecastReport:
    """Evaluate weekly cultural demand forecasting models on complete Monday–Sunday weeks."""
    if dataset.lower().startswith("karnataka"):
        inter_df = load_karnataka_table("karnataka_user_interactions.csv")
        cultural_rows = inter_df[inter_df["poi_category"].isin(CULTURAL_SET)]
        timestamps = cultural_rows["occurred_at"].dropna().tolist()
    else:
        with open_study_database() as smart:
            rows = smart.execute(
                _scoped_selected_sql("t.created_at")
                + " AND a.poi_category IN ('heritage','museum','religious','food')"
            ).fetchall()
        timestamps = [r[0] for r in rows]

    weekly: Counter = Counter()
    for ts in timestamps:
        d = datetime.fromisoformat(str(ts)).date()
        weekly[d - timedelta(days=d.weekday())] += 1

    weeks_sorted = sorted(weekly.keys())
    complete_weeks = weeks_sorted[:-1] if len(weeks_sorted) > 1 else weeks_sorted
    values = [weekly[w] for w in complete_weeks]
    n_weeks = len(complete_weeks)
    eval_window = min(12, max(1, n_weeks - 4))

    m1_errors: List[float] = []
    m2_errors: List[float] = []
    series_report: List[ForecastWeek] = []

    for i in range(n_weeks):
        w_date = complete_weeks[i]
        act = values[i]
        m1_pred = float(values[i - 1]) if i >= 1 else None
        m2_pred = float(sum(values[i - 4 : i]) / 4.0) if i >= 4 else None
        is_eval = i >= (n_weeks - eval_window)

        m1_err = abs(act - m1_pred) if (is_eval and m1_pred is not None) else None
        m2_err = abs(act - m2_pred) if (is_eval and m2_pred is not None) else None
        if m1_err is not None:
            m1_errors.append(m1_err)
        if m2_err is not None:
            m2_errors.append(m2_err)

        series_report.append(
            ForecastWeek(
                week_start=str(w_date),
                actual=act,
                model1_pred=round(m1_pred, 1) if m1_pred is not None else None,
                model2_pred=round(m2_pred, 2) if m2_pred is not None else None,
                model1_error=round(m1_err, 2) if m1_err is not None else None,
                model2_error=round(m2_err, 2) if m2_err is not None else None,
                is_evaluation_window=is_eval,
            )
        )

    mae1 = round(sum(m1_errors) / len(m1_errors), 2) if m1_errors else 0.0
    mae2 = round(sum(m2_errors) / len(m2_errors), 2) if m2_errors else 0.0
    next_w_start = str(complete_weeks[-1] + timedelta(days=7)) if n_weeks > 0 else None
    next_m1 = float(values[-1]) if n_weeks > 0 else None
    next_m2 = round(float(sum(values[-4:]) / 4.0), 2) if n_weeks >= 4 else None

    return ForecastReport(
        total_complete_weeks=n_weeks,
        evaluated_weeks_count=len(m1_errors),
        model1_name="Previous-Week Count",
        model1_mae=mae1,
        model2_name="Trailing 4-Week Mean",
        model2_mae=mae2,
        weekly_series=series_report,
        next_week_start=next_w_start,
        next_week_model1=next_m1,
        next_week_model2=next_m2,
    )


@lru_cache(maxsize=8)
def compute_tsa_decomposition(dataset: str = "SmartTrip") -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Compute Unit 3 classical additive Time Series Decomposition (Trend + Seasonal + Residual)."""
    fc = compute_weekly_forecast_backtest(dataset)
    ts_df = pd.DataFrame([
        {"week_start": w.week_start, "observed": float(w.actual)}
        for w in fc.weekly_series
    ])
    if ts_df.empty:
        return ts_df, {"n_weeks": 0, "slope_per_week": 0.0, "rolling_std_cv": 0.0}

    ts_df["week_idx"] = np.arange(len(ts_df), dtype=float)
    # Centered 4-week moving average trend (edge-filled with linear regression trend)
    slope, intercept = np.polyfit(ts_df["week_idx"], ts_df["observed"], 1) if len(ts_df) > 1 else (0.0, float(ts_df["observed"].mean()))
    ts_df["linear_trend"] = (intercept + slope * ts_df["week_idx"]).round(2)
    ma = ts_df["observed"].rolling(window=4, center=True, min_periods=1).mean()
    ts_df["trend"] = ma.round(2)

    # 4-week seasonal cycle average
    detrended = ts_df["observed"] - ts_df["trend"]
    ts_df["cycle_pos"] = (ts_df["week_idx"].astype(int) % 4)
    seasonal_map = detrended.groupby(ts_df["cycle_pos"]).mean().to_dict()
    ts_df["seasonal"] = ts_df["cycle_pos"].map(seasonal_map).round(2)
    ts_df["residual"] = (ts_df["observed"] - ts_df["trend"] - ts_df["seasonal"]).round(2)
    ts_df["rolling_4w_std"] = ts_df["observed"].rolling(window=4, min_periods=2).std().bfill().round(2)

    mean_obs = float(ts_df["observed"].mean()) or 1.0
    cv_std = float(ts_df["rolling_4w_std"].mean() / mean_obs)
    summary = {
        "n_weeks": len(ts_df),
        "slope_per_week": round(float(slope), 3),
        "mean_observed": round(float(ts_df["observed"].mean()), 2),
        "rolling_std_cv": round(cv_std, 3),
    }
    return ts_df, summary


@lru_cache(maxsize=8)
def compute_correlation_and_simpson(dataset: str = "Karnataka") -> Dict[str, Any]:
    """Compute Pearson correlation matrix + p-values and Simpson's Paradox travel mode demo."""
    if dataset.lower().startswith("karnataka"):
        pois_df = load_karnataka_table("karnataka_attractions_poi.csv").copy()
        mat_df = load_karnataka_table("karnataka_travel_matrix.csv").copy()
    else:
        with open_study_database() as smart:
            pois_df = pd.read_sql_query("""
                SELECT a.poi_id, a.name, c.name as city_name, a.poi_category, a.accessibility,
                       CAST(a.entry_cost AS REAL) as entry_cost,
                       a.typical_duration_minutes, a.popularity_score, a.value_score, a.carbon_kg
                FROM activities_poi a JOIN cities c USING(city_id)
                WHERE c.country_code = 'IN'
            """, smart)
            mat_df = pd.read_sql_query("""
                SELECT m.mode, m.minutes, m.distance_km, m.carbon_kg, m.cost
                FROM poi_travel_matrix m
                JOIN activities_poi a ON a.poi_id = m.origin_poi_id
                JOIN cities c ON c.city_id = a.city_id
                WHERE c.country_code = 'IN'
            """, smart)

    num_cols = ["entry_cost", "typical_duration_minutes", "popularity_score", "value_score", "carbon_kg"]
    corr_df = pois_df[num_cols].apply(pd.to_numeric, errors="coerce").corr().round(3)

    # Pairwise Pearson r and p-value for key pairs
    pairs = [
        ("entry_cost", "popularity_score"),
        ("entry_cost", "value_score"),
        ("typical_duration_minutes", "value_score"),
        ("popularity_score", "value_score"),
    ]
    pearson_rows = []
    for x_col, y_col in pairs:
        valid = pois_df[[x_col, y_col]].apply(pd.to_numeric, errors="coerce").dropna()
        if len(valid) > 2:
            r_val, p_val = stats.pearsonr(valid[x_col], valid[y_col])
            pearson_rows.append({
                "Variable X": x_col,
                "Variable Y": y_col,
                "Pearson r": round(float(r_val), 3),
                "p-value": round(float(p_val), 4),
                "Relationship": "Significant (p < 0.05)" if p_val < 0.05 else "Weak / Not significant",
            })

    # Simpson's Paradox check: pooled minutes vs distance vs stratified by travel mode (walk vs cab)
    mat_df = mat_df.dropna(subset=["distance_km", "minutes"]).copy()
    pooled_r, _ = stats.pearsonr(mat_df["distance_km"], mat_df["minutes"]) if len(mat_df) > 2 else (0.0, 1.0)
    pooled_slope = float(np.polyfit(mat_df["distance_km"], mat_df["minutes"], 1)[0]) if len(mat_df) > 1 else 0.0
    mode_slopes = {}
    for mode_name, grp in mat_df.groupby("mode"):
        if len(grp) > 2 and grp["distance_km"].std() > 0:
            sl = float(np.polyfit(grp["distance_km"], grp["minutes"], 1)[0])
            r_m, _ = stats.pearsonr(grp["distance_km"], grp["minutes"])
            mode_slopes[str(mode_name)] = {"slope_min_per_km": round(sl, 2), "r": round(float(r_m), 3), "n": int(len(grp))}

    return {
        "pois_df": pois_df,
        "matrix_df": mat_df,
        "corr_matrix": corr_df,
        "pearson_pairs": pd.DataFrame(pearson_rows),
        "pooled_slope": round(pooled_slope, 2),
        "pooled_r": round(float(pooled_r), 3),
        "mode_slopes": mode_slopes,
    }


@lru_cache(maxsize=16)
def compute_footfall_imputation_study() -> FootfallImputationReport:
    """Evaluate missing expected-footfall imputation on SmartTrip Indian events (225 total, 46 NULL)."""
    with open_study_database() as smart:
        rows = smart.execute("""
            SELECT e.event_id, e.name, c.name as city_name, e.expected_footfall
            FROM events_festivals e
            JOIN cities c USING(city_id)
            WHERE c.country_code = 'IN'
            ORDER BY e.event_id ASC
        """).fetchall()

    total_events = len(rows)
    known_events = []
    missing_events = []

    for r in rows:
        d = dict(r)
        if d["expected_footfall"] is not None:
            d["expected_footfall"] = float(d["expected_footfall"])
            known_events.append(d)
        else:
            missing_events.append(d)

    n_known = len(known_events)
    n_train = int(n_known * 0.8)
    train_set = known_events[:n_train]
    holdout_set = known_events[n_train:]

    train_vals = [e["expected_footfall"] for e in train_set]
    holdout_vals = [e["expected_footfall"] for e in holdout_set]

    mean_fit = statistics.mean(train_vals)
    mae_mean = sum(abs(v - mean_fit) for v in holdout_vals) / len(holdout_vals)

    median_fit = statistics.median(train_vals)
    mae_median = sum(abs(v - median_fit) for v in holdout_vals) / len(holdout_vals)

    log_vals = [math.log(max(1.0, v)) for v in train_vals]
    mle_mu = statistics.mean(log_vals)
    mle_var = sum((x - mle_mu) ** 2 for x in log_vals) / len(log_vals)
    mle_sigma = math.sqrt(mle_var)
    mle_median = math.exp(mle_mu)
    mae_mle = sum(abs(v - mle_median) for v in holdout_vals) / len(holdout_vals)

    best_imputer = "Median"
    best_val = median_fit
    if mae_mle < mae_median and mae_mle < mae_mean:
        best_imputer = "Lognormal MLE (Median exp(mu))"
        best_val = mle_median

    imputed_records = []
    for r in rows:
        orig = r["expected_footfall"]
        is_missing = orig is None
        imputed_val = round(best_val, 0) if is_missing else float(orig)
        imputed_records.append({
            "event_id": r["event_id"],
            "name": r["name"],
            "city": r["city_name"],
            "original_expected_footfall": orig,
            "is_originally_missing": is_missing,
            "imputed_expected_footfall": imputed_val,
            "imputation_method": best_imputer if is_missing else "OBSERVED_ORIGINAL",
        })

    return FootfallImputationReport(
        total_events=total_events,
        missing_count=len(missing_events),
        known_count=n_known,
        train_count=n_train,
        holdout_count=len(holdout_set),
        mean_train_val=round(mean_fit, 1),
        median_train_val=round(median_fit, 1),
        mle_mu=round(mle_mu, 3),
        mle_sigma=round(mle_sigma, 3),
        mle_median_val=round(mle_median, 1),
        mean_holdout_mae=round(mae_mean, 1),
        median_holdout_mae=round(mae_median, 1),
        mle_holdout_mae=round(mae_mle, 1),
        recommended_imputer=best_imputer,
        events_imputed=imputed_records,
    )
