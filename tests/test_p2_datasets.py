"""Dataset Overview & Dual-Source Catalog Tests (SmartTrip + Karnataka)."""

from __future__ import annotations

from pathlib import Path
import pytest

from cultureroute.study_db import DEFAULT_STUDY_DB, SMART_TRIP_ZIP, load_study_catalog, open_study_cache
from cultureroute.study_data import (
    KARNATAKA_DIR,
    get_karnataka_inventory,
    load_karnataka_table,
    verify_and_audit_study,
)
from cultureroute.dev_lab import get_table_profile

ROOT_DIR = Path(__file__).resolve().parent.parent
APP_FILE = ROOT_DIR / "app.py"


def test_p2_smarttrip_and_karnataka_boundary():
    """Verify SmartTrip archive and Karnataka directory exist independently."""
    assert SMART_TRIP_ZIP.exists(), "SmartTrip (1).zip must be present"
    assert not (ROOT_DIR / "WanderMatch.zip").exists(), "WanderMatch.zip must remain removed"
    assert KARNATAKA_DIR.is_dir(), "karnataka_data/ directory must be present"
    assert DEFAULT_STUDY_DB.exists(), "study_cache.db must be built"


def test_p2_reconciliation_exact_counts():
    """Verify exact audited table and row counts across SmartTrip and Karnataka."""
    report = verify_and_audit_study()
    assert report.smart_tables_count == 18
    assert report.smart_rows_count == 32627
    assert report.distinct_tables_count == 18
    assert report.distinct_rows_count == 32627
    assert report.karnataka_files_count == 13
    assert report.karnataka_rows_count == 1770
    assert report.india_cities_count == 45
    assert report.india_attractions_count == 675


def test_p2_table_categorization_and_catalog():
    """Verify all 18 SmartTrip tables and 13 Karnataka files are cataloged cleanly."""
    catalog = load_study_catalog()
    assert len(catalog.tables) == 18
    assert catalog.metadata.total_rows == 32627

    ka_inv = get_karnataka_inventory()
    assert len(ka_inv) == 13
    assert sum(item["rows"] for item in ka_inv) == 1770


def test_p2_safe_profiles_for_key_tables():
    """Verify safe profile generation for SmartTrip and Karnataka tables."""
    poi_profile = get_table_profile("activities_poi", sample_limit=10)
    assert poi_profile is not None
    assert poi_profile.row_count == 900
    assert "poi_id" in poi_profile.columns
    assert "city_id" in poi_profile.columns
    assert "poi_category" in poi_profile.columns

    ka_pois = load_karnataka_table("karnataka_attractions_poi.csv")
    assert len(ka_pois) == 60
    assert "city_name" in ka_pois.columns
    assert set(ka_pois["city_name"].unique()) == {"Bengaluru", "Gokarna", "Hampi", "Mysuru"}


def test_p2_zero_emojis_in_datasets_view():
    """Verify zero emojis exist in datasets_view.py."""
    content = (ROOT_DIR / "cultureroute" / "datasets_view.py").read_text(encoding="utf-8")
    assert not any(ord(ch) > 0x1F000 for ch in content)
