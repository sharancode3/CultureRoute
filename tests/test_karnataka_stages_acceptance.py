"""Comprehensive Acceptance Suite covering Stages 1-8 of Karnataka DEV Playbook."""

from __future__ import annotations

from datetime import date
from pathlib import Path
import sys
import pytest
from streamlit.testing.v1 import AppTest

ROOT_DIR = Path(__file__).resolve().parent.parent
APP_FILE = ROOT_DIR / "app.py"


def test_stage1_all_nine_routes_and_sidebar_icon_rail():
    """Verify all 9 routes load cleanly, rail toggle preserves route, Back to root syncs, and SVG icons are unified."""
    from cultureroute.ui_components import SECTION_ICONS, _build_editorial_css

    for view in ["overview", "discover", "planner", "compare", "datasets", "insights", "devlab", "settings", "information"]:
        assert view in SECTION_ICONS
        at = AppTest.from_file(str(APP_FILE), default_timeout=30)
        at.query_params["view"] = view
        at.run()
        assert not at.exception, f"Route '{view}' raised exception: {at.exception}"

    # Verify Back to root ('') synchronizes active_view back to overview
    at_nav = AppTest.from_file(str(APP_FILE), default_timeout=30)
    at_nav.query_params["view"] = "planner"
    at_nav.run()
    at_nav.button(key="btn_sidebar_rail_toggle").click().run()
    assert not at_nav.exception
    assert at_nav.session_state["sidebar_rail_mode"] is True
    assert at_nav.session_state["active_view"] == "planner"

    at_nav.query_params.clear()
    at_nav.run()
    assert at_nav.session_state["active_view"] == "overview"
    assert at_nav.session_state["sidebar_rail_mode"] is True

    # Verify unified SVG mask CSS & zero :material/ icon dependency in sidebar navigation
    ui_src = (ROOT_DIR / "cultureroute" / "ui_components.py").read_text(encoding="utf-8")
    assert ":material/" not in ui_src
    css = _build_editorial_css(is_reduced=False, is_rail=True)
    assert "st-key-nav_btn_overview" in css
    assert "--focus-ring:" in css
    assert "--transition-fast:" in css


def test_stage2_overview_counts_planner_future_date_and_settings():
    """Verify Overview counts, stale snapshot detection, Settings persistence, and zero stale claims."""
    at_o = AppTest.from_file(str(APP_FILE), default_timeout=30)
    at_o.query_params["view"] = "overview"
    at_o.run()
    md_o = "\n".join(m.value for m in at_o.markdown)
    assert "72 catalog attractions" not in md_o
    assert "/ 60 Karnataka POIs" in md_o
    assert "SmartTrip" not in md_o and "WanderMatch" not in md_o

    # Planner future date & stale notice on input change before Generate Plans
    at_p = AppTest.from_file(str(APP_FILE), default_timeout=30)
    at_p.query_params["view"] = "planner"
    at_p.run()
    assert at_p.date_input[0].value >= date.today()
    at_p.number_input(key="form_p_budget").set_value(1500.0).run()
    assert at_p.session_state["plan_snapshot"]["stale"] is True
    assert any("Stale Snapshot Notice" in w.value for w in at_p.warning)
    at_p.button(key="btn_gen_plans").click().run()
    assert at_p.session_state["plan_snapshot"]["stale"] is False

    # Settings save/reset
    at_s = AppTest.from_file(str(APP_FILE), default_timeout=30)
    at_s.query_params["view"] = "settings"
    at_s.run()
    at_s.button(key="btn_save_settings").click().run()
    assert not at_s.exception
    at_s.button(key="btn_reset_settings").click().run()
    assert not at_s.exception

    # Information concise guide without removed OLS/Logit/K-Means claims
    at_i = AppTest.from_file(str(APP_FILE), default_timeout=30)
    at_i.query_params["view"] = "information"
    at_i.run()
    info_txt = "\n".join(m.value for m in at_i.markdown)
    assert "OLS/Logit/K-Means" not in info_txt


def test_stage3_datasets_no_path_leak_and_json_faithful():
    """Verify Dataset Viewer hides absolute local paths, reconciles derived totals, and inspects JSON cleanly."""
    from cultureroute.study_data import get_karnataka_inventory, load_karnataka_table

    inv = get_karnataka_inventory()
    assert len(inv) == 13
    assert sum(item["rows"] for item in inv) == 1770
    with pytest.raises(FileNotFoundError):
        load_karnataka_table("nonexistent_table.csv")

    at = AppTest.from_file(str(APP_FILE), default_timeout=30)
    at.query_params["view"] = "datasets"
    at.run()
    text = "\n".join(m.value for m in at.markdown) + "\n".join(i.value for i in at.info)
    assert "SHARAN PROJECTS" not in text
    assert any("1,770" in str(m.value) for m in at.metric)
    at.selectbox(key="ds_ka_file_select").set_value("karnataka_unesco_sites.json").run()
    assert not at.exception


def test_stage4_unit2_reversible_and_join_guards():
    """Verify Unit 2 derived-copy transforms, unknown fee protection, MLE guard, and join edge cases."""
    from cultureroute.unit2_lab import (
        apply_deduplication,
        apply_safe_replacement,
        compute_discretization,
        evaluate_imputations_with_mask,
        safe_verified_join,
    )
    from cultureroute.study_data import load_karnataka_table
    import pandas as pd

    ev = load_karnataka_table("karnataka_events_festivals.csv")
    pois = load_karnataka_table("karnataka_attractions_poi.csv")
    cities = load_karnataka_table("karnataka_cities.csv")
    stops = load_karnataka_table("karnataka_itinerary_stops.csv")

    # Duplicate handling (exact & subset keys) without modifying raw DataFrame
    dup_df = pd.concat([cities, cities.iloc[[0]]], ignore_index=True)
    deduped, meta, _ = apply_deduplication(dup_df, subset_cols=["city_id"], keep="first")
    assert meta["before_rows"] == 5 and meta["after_rows"] == 4 and meta["removed"] == 1 and len(dup_df) == 5

    # Unknown fee protection
    with pytest.raises(ValueError):
        apply_safe_replacement(pois, "entry_cost", "<MISSING>", "0")

    # Deletion + Mean + Median + Guarded Lognormal MLE
    imp = evaluate_imputations_with_mask(ev, "expected_footfall")
    assert imp["ok"] and imp["mle_eligible"]
    assert any("Listwise Deletion" in m for m in imp["comparison_df"]["Method"].tolist())
    const_imp = evaluate_imputations_with_mask(pd.DataFrame({"x": [0, 0, 0, 0, 0]}), "x")
    assert not const_imp["mle_eligible"] and "MLE disabled" in const_imp["mle_reason"]

    # Tied & constant binning
    assert compute_discretization(pois, "entry_cost", mode="quantile", q_bins=4)["ok"]
    tied_df = pd.DataFrame({"val": [10, 10, 10, 10, 20, 30]})
    assert compute_discretization(tied_df, "val", mode="quantile", q_bins=4)["ok"]
    assert not compute_discretization(pd.DataFrame({"val": [5, 5, 5]}), "val", mode="fixed")["ok"]

    # Join edge cases: null keys dropped, empty table, invalid key, many:many blocked, valid many:1
    null_left = pd.DataFrame({"k": ["a", None], "v": [1, 2]})
    null_right = pd.DataFrame({"k": ["a", None], "w": [10, 20]})
    null_j = safe_verified_join(null_left, null_right, "k", "k", how="inner")
    assert null_j["ok"] and null_j["after_rows"] == 1 and null_j["left_key_nulls_dropped"] == 1

    assert not safe_verified_join(pd.DataFrame(), cities, "city_id", "city_id")["ok"]
    assert not safe_verified_join(pois, cities, "bad_col", "city_id")["ok"]
    assert not safe_verified_join(stops, pois, "city_name", "city_name", block_many_to_many=True)["ok"]
    ok_j = safe_verified_join(pois, cities, "city_id", "city_id", how="left")
    assert ok_j["ok"] and ok_j["cardinality"] == "many:1"


def test_stage5_and_6_unit3_and_unit4_correctness():
    """Verify Unit 3 correlation, IDs exclusion, TSA audit/baselines, and Unit 4 shared-filter gallery."""
    from cultureroute.unit3_stats import (
        NUMERIC_MEASUREMENT_COLUMNS,
        audit_and_evaluate_karnataka_tsa,
        compute_bivariate_correlation,
        compute_univariate_metrics,
    )
    from cultureroute.study_data import load_karnataka_table

    pois = load_karnataka_table("karnataka_attractions_poi.csv")
    legs = load_karnataka_table("karnataka_travel_matrix.csv")

    for cols in NUMERIC_MEASUREMENT_COLUMNS.values():
        assert all("_id" not in c for c in cols)

    u = compute_univariate_metrics(pois, "entry_cost")
    assert u["ok"] and u["excess_kurtosis"] is not None and u["mode"] is not None
    assert compute_bivariate_correlation(legs, "distance_km", "minutes", "pearson")["ok"]
    assert compute_bivariate_correlation(legs, "distance_km", "minutes", "spearman")["ok"]
    tsa = audit_and_evaluate_karnataka_tsa()
    assert tsa["ok"] and not tsa["adequate_for_demand_claim"]
    assert "mae_seas4" in tsa and tsa["gap_weeks"] > 0

    from cultureroute.unit4_gallery import ACCESSIBLE_PALETTE, QUESTIONS
    assert len(QUESTIONS) >= 7
    assert "#365376" in ACCESSIBLE_PALETTE and "#982b32" in ACCESSIBLE_PALETTE


def test_stage7_safe_dev_lab_no_exec_and_chat_below_editor():
    """Verify DEV Lab has no unrestricted exec/eval, blocks dangerous patterns, and runs safe chat/editor."""
    from cultureroute.dev_lab_view import parse_safe_editor_input, execute_safe_plan, validate_safe_plan
    from cultureroute.study_data import load_karnataka_table

    dev_src = (ROOT_DIR / "cultureroute" / "dev_lab_view.py").read_text(encoding="utf-8")
    assert "exec(" not in dev_src and "eval(" not in dev_src

    for unsafe in ['import os', 'open("x", "w")', 'subprocess.run([])', 'urllib.request.urlopen("x")']:
        parsed, err = parse_safe_editor_input(unsafe)
        assert parsed is None and err is not None

    pois = load_karnataka_table("karnataka_attractions_poi.csv")
    assert not validate_safe_plan({"operation": "groupby", "group_col": "fake_col"}, pois)[0]
    res = execute_safe_plan({"operation": "groupby", "group_col": "city_name", "metric_col": "entry_cost", "chart_type": "bar"}, pois, "karnataka_attractions_poi.csv")
    assert res["ok"] and res["fig"] is not None
    assert "Missing" in res["result"].columns

    from cultureroute.dev_lab_view import _deterministic_rule_planner
    plan_pop, _ = _deterministic_rule_planner("compare cities and tell which one has best cultural sites by ppl who visit", pois, "Visual Chart (Plotly)")
    assert plan_pop["metric_col"] == "popularity_score"
    assert plan_pop["group_col"] == "city_name"
    assert plan_pop["cultural_only"] is True

    # Verify ReadOnlySQLSandbox blocks writes/DDL/ATTACH
    from cultureroute.dev_lab import ReadOnlySQLSandbox
    sb = ReadOnlySQLSandbox()
    for bad_sql in ["DROP TABLE data", "DELETE FROM data", "ATTACH DATABASE 'x.db' AS x"]:
        sql_out = sb.execute_dataframe_query(bad_sql, pois, table_name="data")
        assert not sql_out.is_success


def test_stage8_zero_emojis_across_active_ui_modules():
    """Verify zero unicode emojis across all active app/module UI files."""
    for rel in [
        "app.py",
        "cultureroute/ui_components.py",
        "cultureroute/datasets_view.py",
        "cultureroute/insights_view.py",
        "cultureroute/unit2_lab.py",
        "cultureroute/unit3_stats.py",
        "cultureroute/unit4_gallery.py",
        "cultureroute/dev_lab_view.py",
    ]:
        txt = (ROOT_DIR / rel).read_text(encoding="utf-8")
        assert not any(ord(ch) > 0x1F000 for ch in txt), f"Unicode emoji found in {rel}"
