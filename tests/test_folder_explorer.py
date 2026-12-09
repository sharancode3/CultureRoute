"""Tests for karnataka_data/ and the Folder & File Explorer inside Datasets."""

from __future__ import annotations

from pathlib import Path
from streamlit.testing.v1 import AppTest

from cultureroute.folder_explorer import (
    ROOT_DIR,
    aggregate_dataframe,
    discover_workspace_data_folders,
    filter_dataframe,
    list_supported_files,
    load_file_as_dataframe,
    resolve_safe_folder,
)

APP_FILE = ROOT_DIR / "app.py"
KARNATAKA_DIR = ROOT_DIR / "karnataka_data"


def test_karnataka_folder_populated():
    """Verify karnataka_data/ exists with expected Karnataka datasets and row counts."""
    assert KARNATAKA_DIR.is_dir()
    files = {p.name: p for p in list_supported_files(KARNATAKA_DIR)}
    assert "karnataka_cities.csv" in files
    assert "karnataka_attractions_poi.csv" in files
    assert "karnataka_travel_matrix.csv" in files
    assert "karnataka_events_festivals.csv" in files
    assert "karnataka_user_interactions.csv" in files
    assert "karnataka_real_heritage_places.csv" in files
    assert "karnataka_real_settlements.csv" in files
    assert "karnataka_unesco_sites.json" in files

    assert len(load_file_as_dataframe(files["karnataka_cities.csv"])) == 4
    assert len(load_file_as_dataframe(files["karnataka_attractions_poi.csv"])) == 60
    assert len(load_file_as_dataframe(files["karnataka_travel_matrix.csv"])) == 424
    assert len(load_file_as_dataframe(files["karnataka_events_festivals.csv"])) == 20
    assert len(load_file_as_dataframe(files["karnataka_user_interactions.csv"])) == 653
    assert len(load_file_as_dataframe(files["karnataka_real_heritage_places.csv"])) == 3
    assert len(load_file_as_dataframe(files["karnataka_real_settlements.csv"])) == 52
    assert len(load_file_as_dataframe(files["karnataka_unesco_sites.json"])) == 5


def test_folder_discovery_and_path_traversal_guard():
    """Verify workspace folder discovery and blocking of out-of-workspace paths."""
    folders = discover_workspace_data_folders()
    assert "karnataka_data" in folders
    assert folders[0] == "karnataka_data"
    assert "data_csv" not in folders
    assert "data" in folders

    assert resolve_safe_folder("karnataka_data") == KARNATAKA_DIR.resolve()
    assert resolve_safe_folder("../") is None
    assert resolve_safe_folder("C:/Windows") is None
    assert resolve_safe_folder("nonexistent_folder_xyz") is None


def test_filter_and_aggregate_karnataka_pois():
    """Verify filtering and groupby aggregation on Karnataka attractions."""
    df = load_file_as_dataframe(KARNATAKA_DIR / "karnataka_attractions_poi.csv")

    hampi_df = filter_dataframe(
        df,
        categorical_filters={"city_name": ["Hampi"]},
        selected_columns=["name", "city_name", "poi_category", "entry_cost", "popularity_score"],
    )
    assert len(hampi_df) == 15
    assert set(hampi_df["city_name"]) == {"Hampi"}
    assert list(hampi_df.columns) == ["name", "city_name", "poi_category", "entry_cost", "popularity_score"]

    agg = aggregate_dataframe(df, group_col="city_name", metric_col="popularity_score", agg_func="mean")
    assert len(agg) == 4
    assert set(agg["city_name"]) == {"Bengaluru", "Gokarna", "Hampi", "Mysuru"}


def test_apptest_folder_explorer_renders_cleanly():
    """Verify Datasets Folder & File Explorer renders and filters Karnataka data cleanly."""
    at = AppTest.from_file(str(APP_FILE), default_timeout=30)
    at.query_params["view"] = "datasets"
    at.query_params["source"] = "folder"
    at.run()
    assert not at.exception

    # Default Karnataka inspector loads karnataka_attractions_poi.csv and folder explorer defaults to karnataka_data
    assert at.selectbox[0].value == "karnataka_attractions_poi.csv"
    assert any(sb.value == "karnataka_data" for sb in at.selectbox)
    assert any("1,770" in m.value for m in at.metric)

    # Filter inside custom folder explorer by Mysuru and verify zero exceptions
    if at.text_input:
        at.text_input[0].set_value("Mysuru").run()
        assert not at.exception
