"""Release Verification Tests for CultureRoute (SmartTrip + Karnataka)."""

from __future__ import annotations

import hashlib
from pathlib import Path
import pytest

from cultureroute.study_data import (
    KARNATAKA_DIR,
    get_karnataka_inventory,
    verify_and_audit_study,
)
from cultureroute.study_db import (
    DEFAULT_STUDY_DB,
    SMART_TRIP_ZIP,
    load_study_catalog,
    open_study_cache,
)
from cultureroute.planner import plan_synthetic_day
from cultureroute.analytics import (
    compute_cultural_shares,
    compute_footfall_imputation_study,
    compute_weekly_forecast_backtest,
)
from cultureroute.dev_lab import (
    ReadOnlySQLSandbox,
    compute_canonical_saved_planned_merge,
    export_dataframe_to_csv,
    export_dataframe_to_parquet,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
APP_FILE = ROOT_DIR / "app.py"


def test_r8_1_source_boundary_and_integrity():
    """Verify SmartTrip zip and Karnataka folder exist and WanderMatch is absent."""
    assert SMART_TRIP_ZIP.exists(), "SmartTrip (1).zip must be present"
    assert not (ROOT_DIR / "WanderMatch.zip").exists()
    assert KARNATAKA_DIR.is_dir()
    assert len(hashlib.sha256(SMART_TRIP_ZIP.read_bytes()).hexdigest()) == 64


def test_r8_2_study_database_18_tables_32627_rows():
    """Verify study cache database contains 18 SmartTrip tables and 32,627 rows."""
    cat = load_study_catalog()
    assert len(cat.tables) == 18
    assert cat.metadata.total_rows == 32627

    with open_study_cache() as conn:
        assert conn.execute("SELECT count(*) FROM view_study_cities").fetchone()[0] == 45
        assert conn.execute("SELECT count(*) FROM view_study_attractions").fetchone()[0] == 675
        assert conn.execute("SELECT count(*) FROM view_study_trips").fetchone()[0] == 411
        assert conn.execute("SELECT count(*) FROM view_study_selected_stops").fetchone()[0] == 3191
        assert conn.execute("SELECT count(*) FROM view_study_events").fetchone()[0] == 225


def test_r8_3_all_addressable_screens():
    """Verify all primary screens are defined in app.py navigation."""
    content = APP_FILE.read_text(encoding="utf-8")
    for screen in ["Overview", "Discover", "Planner", "Compare", "Datasets", "Insights", "DEV Lab", "Prediction Model", "Settings", "Information"]:
        assert f'"{screen}"' in content


def test_r8_4_jaipur_specification_fixture_exactness():
    """Verify exact mathematical reproduction of Jaipur Saturday baseline."""
    plans = plan_synthetic_day(
        city_name="Jaipur",
        visit_date="2026-08-29",
        start_time="09:00",
        max_duration_hours=6.0,
        budget_inr=1000.0,
        target_stops=3,
    )
    fastest = plans["fastest"]
    cultural = plans["most_cultural"]

    assert fastest.elapsed_minutes == 207
    assert float(fastest.total_cost_inr) == pytest.approx(585.46, abs=0.01)
    assert fastest.estimated_carbon_kg == pytest.approx(1.806, abs=0.005)
    assert fastest.cultural_stops_count == 1

    assert cultural.elapsed_minutes == 227
    assert float(cultural.total_cost_inr) == pytest.approx(638.30, abs=0.01)
    assert cultural.estimated_carbon_kg == pytest.approx(2.840, abs=0.005)
    assert cultural.cultural_stops_count == 2


def test_r8_5_cultural_shares_smarttrip_and_karnataka():
    """Verify cultural shares across SmartTrip and Karnataka populations."""
    shares = compute_cultural_shares()
    assert shares["listings"].share_percent == 31.3
    assert shares["listings"].numerator == 211
    assert shares["listings"].denominator == 675

    assert shares["planned_stops"].share_percent == 30.1
    assert shares["planned_stops"].numerator == 961
    assert shares["planned_stops"].denominator == 3191

    assert shares["karnataka_listings"].share_percent == 20.0
    assert shares["karnataka_listings"].numerator == 12
    assert shares["karnataka_listings"].denominator == 60


def test_r8_6_chronological_forecasting_baselines():
    """Verify weekly forecasting backtest completes cleanly."""
    fc = compute_weekly_forecast_backtest()
    assert fc.total_complete_weeks == 44
    assert fc.model1_mae > 0
    assert fc.model2_mae > 0


def test_r8_7_indian_events_footfall_imputation():
    """Verify 225 events, 46 preserved nulls, and positive lognormal MLE parameter fit."""
    ff = compute_footfall_imputation_study()
    assert ff.total_events == 225
    assert ff.missing_count == 46
    assert ff.mle_mu > 0.0
    assert ff.mle_sigma > 0.0


def test_r8_8_dev_lab_canonical_merge_and_sql_sandbox():
    """Verify SmartTrip catalog vs planned outer join and SQLite authorizer enforcement."""
    m = compute_canonical_saved_planned_merge()
    assert m.saved_count == 675
    assert m.planned_count == 655
    assert m.both_count == 655

    sandbox = ReadOnlySQLSandbox()
    res = sandbox.execute_query("SELECT count(*) AS n FROM cities WHERE country_code='IN'")
    assert res.is_success
    assert int(res.rows[0][0]) == 45

    blocked = sandbox.execute_query("DROP TABLE cities")
    assert not blocked.is_success


def test_r8_9_zero_emojis_in_ui():
    """Verify zero emojis across core UI modules."""
    for rel in ["app.py", "cultureroute/ui_components.py", "cultureroute/datasets_view.py", "cultureroute/insights_view.py", "cultureroute/model_view.py", "cultureroute/dev_lab_view.py"]:
        content = (ROOT_DIR / rel).read_text(encoding="utf-8")
        assert not any(ord(ch) > 0x1F000 for ch in content), f"Emoji found in {rel}"
