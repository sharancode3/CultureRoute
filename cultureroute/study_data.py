"""Loader, validator, and prepared-view helpers for SmartTrip and Karnataka datasets.

Loads SmartTrip (PS-01.db) read-only from SmartTrip (1).zip (cached locally under data/.cache_smart.db)
plus the dedicated Karnataka dataset folder (karnataka_data/), confirms all audited checkpoints,
and exposes clean helper accessors for UI, analytics, and planner screens.
"""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import lru_cache
import json
from pathlib import Path
import sqlite3
from typing import Any, Dict, Generator, List, Optional, Tuple
import zipfile

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
SMART_TRIP_ZIP = ROOT_DIR / "SmartTrip (1).zip"
SMART_DB_ENTRY = "SmartTrip/data/PS-01.db"
KARNATAKA_DIR = ROOT_DIR / "karnataka_data"

CULTURAL_CATEGORIES = ("heritage", "museum", "religious", "food")

CACHE_DIR = ROOT_DIR / "data"
CACHE_SMART_DB = CACHE_DIR / ".cache_smart.db"


@dataclass(frozen=True)
class AuditReport:
    smart_tables_count: int
    smart_rows_count: int
    distinct_tables_count: int
    distinct_rows_count: int
    india_cities_count: int
    india_attractions_count: int
    study_trips_count: int
    selected_stops_count: int
    cultural_attractions_count: int
    cultural_selected_stops_count: int
    distinct_catalog_pois: int
    distinct_planned_pois: int
    planned_only_in_catalog: int
    catalog_only_unplanned_pois: int
    india_events_count: int
    events_missing_footfall: int
    complete_weeks_count: int
    forecast_last_week_mae: float
    forecast_four_week_mae: float
    # Karnataka summary metrics
    karnataka_files_count: int
    karnataka_rows_count: int
    karnataka_cities_count: int
    karnataka_attractions_count: int
    karnataka_cultural_count: int


def _scoped_selected_sql(expression: str = "count(*)") -> str:
    return f"""
        SELECT {expression}
        FROM itinerary_items ii
        JOIN itineraries i ON i.itinerary_id = ii.itinerary_id
        JOIN trips t ON t.trip_id = i.trip_id
        JOIN cities c ON c.city_id = t.destination_city_id
        JOIN activities_poi a ON a.poi_id = ii.entity_id
        WHERE c.country_code = 'IN'
          AND t.status <> 'cancelled'
          AND i.is_active = 1
          AND ii.status = 'confirmed'
          AND ii.item_type = 'poi'
          AND ii.entity_type = 'poi'
          AND a.city_id = t.destination_city_id
    """


def _ensure_extracted_cache() -> Path:
    """Ensure SmartTrip SQLite archive is extracted once to persistent disk cache."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    smart_needs_extract = not CACHE_SMART_DB.exists()
    if not smart_needs_extract:
        smart_needs_extract = CACHE_SMART_DB.stat().st_mtime < SMART_TRIP_ZIP.stat().st_mtime
    if smart_needs_extract:
        with zipfile.ZipFile(SMART_TRIP_ZIP) as z1:
            CACHE_SMART_DB.write_bytes(z1.read(SMART_DB_ENTRY))
    return CACHE_SMART_DB


@contextmanager
def open_study_database(smart_db_path: Optional[Path] = None) -> Generator[sqlite3.Connection, None, None]:
    """Open the SmartTrip SQLite database read-only."""
    if smart_db_path:
        smart_path = smart_db_path
    else:
        if not SMART_TRIP_ZIP.exists():
            raise FileNotFoundError(f"Missing SmartTrip archive at {SMART_TRIP_ZIP}")
        smart_path = _ensure_extracted_cache()

    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(f"{smart_path.as_uri()}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        yield conn
    finally:
        if conn:
            try:
                conn.close()
            except Exception:
                pass


@contextmanager
def open_study_databases(
    smart_db_path: Optional[Path] = None,
    _unused_secondary: Optional[Path] = None,
) -> Generator[Tuple[sqlite3.Connection, sqlite3.Connection], None, None]:
    """Compatibility wrapper yielding `(smart_conn, smart_conn)` for planner and legacy callers."""
    with open_study_database(smart_db_path) as smart_conn:
        yield smart_conn, smart_conn


@lru_cache(maxsize=1)
def get_karnataka_inventory() -> List[Dict[str, Any]]:
    """Return metadata and row counts for every CSV/JSON file in karnataka_data/."""
    if not KARNATAKA_DIR.exists():
        return []
    items: List[Dict[str, Any]] = []
    for p in sorted(KARNATAKA_DIR.iterdir(), key=lambda x: x.name.lower()):
        if p.suffix.lower() not in {".csv", ".json"}:
            continue
        df = load_karnataka_table(p.name)
        items.append({
            "file_name": p.name,
            "display_name": p.stem.removeprefix("karnataka_").replace("_", " ").title(),
            "format": p.suffix.lstrip(".").upper(),
            "rows": int(len(df)),
            "columns": int(len(df.columns)),
            "size_kb": round(p.stat().st_size / 1024.0, 2),
            "path": str(p.relative_to(ROOT_DIR)).replace("\\", "/"),
            "missing_cells": int(df.isna().sum().sum()),
        })
    return items


@lru_cache(maxsize=32)
def load_karnataka_table(file_name: str) -> pd.DataFrame:
    """Load a CSV or JSON file from karnataka_data/ into a cached DataFrame."""
    safe_name = Path(file_name).name
    target = KARNATAKA_DIR / safe_name
    if not target.exists():
        raise FileNotFoundError(f"Karnataka dataset file not found: {target}")
    if target.suffix.lower() == ".json":
        loaded = json.loads(target.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            for key in ("records", "data", "items", "rows"):
                if isinstance(loaded.get(key), list):
                    loaded = loaded[key]
                    break
        return pd.json_normalize(loaded) if isinstance(loaded, list) else pd.DataFrame([loaded])
    return pd.read_csv(target)


@lru_cache(maxsize=1)
def verify_and_audit_study() -> AuditReport:
    """Run full verification across SmartTrip (18 tables, 32,627 rows) and Karnataka extract."""
    with open_study_database() as smart:
        smart_tables = {
            r[0]
            for r in smart.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            )
        }
        if len(smart_tables) != 18:
            raise AssertionError(f"Expected 18 SmartTrip tables, got {len(smart_tables)}")

        total_smart_rows = sum(
            int(smart.execute(f'SELECT count(*) FROM "{n}"').fetchone()[0]) for n in smart_tables
        )
        if total_smart_rows != 32627:
            raise AssertionError(f"Expected 32,627 SmartTrip rows, got {total_smart_rows}")

        city_count = int(smart.execute("SELECT count(*) FROM cities WHERE country_code='IN'").fetchone()[0])
        poi_count = int(
            smart.execute(
                "SELECT count(*) FROM activities_poi a JOIN cities c USING(city_id) WHERE c.country_code='IN'"
            ).fetchone()[0]
        )
        trip_count = int(
            smart.execute(
                "SELECT count(*) FROM trips t JOIN cities c ON c.city_id=t.destination_city_id "
                "WHERE c.country_code='IN' AND t.status<>'cancelled'"
            ).fetchone()[0]
        )
        selected_count = int(smart.execute(_scoped_selected_sql()).fetchone()[0])

        cultural_pred = "('heritage','museum','religious','food')"
        cultural_poi = int(
            smart.execute(
                f"SELECT count(*) FROM activities_poi a JOIN cities c USING(city_id) "
                f"WHERE c.country_code='IN' AND a.poi_category IN {cultural_pred}"
            ).fetchone()[0]
        )
        cultural_selected = int(
            smart.execute(_scoped_selected_sql() + f" AND a.poi_category IN {cultural_pred}").fetchone()[0]
        )

        if (city_count, poi_count, trip_count, selected_count) != (45, 675, 411, 3191):
            raise AssertionError(
                f"SmartTrip study counts mismatch: {(city_count, poi_count, trip_count, selected_count)}"
            )
        if (cultural_poi, cultural_selected) != (211, 961):
            raise AssertionError(f"SmartTrip cultural share mismatch: {(cultural_poi, cultural_selected)}")

        catalog_pois = {
            r[0]
            for r in smart.execute(
                "SELECT a.poi_id FROM activities_poi a JOIN cities c USING(city_id) WHERE c.country_code='IN'"
            )
        }
        planned_pois = {
            r[0] for r in smart.execute(_scoped_selected_sql("DISTINCT ii.entity_id"))
        }

        events_row = smart.execute(
            "SELECT count(*), sum(e.expected_footfall IS NULL) "
            "FROM events_festivals e JOIN cities c USING(city_id) WHERE c.country_code='IN'"
        ).fetchone()
        events_count = int(events_row[0])
        events_missing = int(events_row[1])

        # Weekly time series of confirmed cultural itinerary stops by trip.created_at Monday
        ts_rows = smart.execute(
            _scoped_selected_sql("t.created_at") + f" AND a.poi_category IN {cultural_pred}"
        ).fetchall()
        weekly: Counter = Counter()
        for (ts,) in ts_rows:
            d = datetime.fromisoformat(ts).date()
            weekly[d - timedelta(days=d.weekday())] += 1
        weeks_sorted = sorted(weekly.keys())
        complete_weeks = weeks_sorted[:-1] if len(weeks_sorted) > 12 else weeks_sorted
        values = [weekly[w] for w in complete_weeks]
        eval_n = min(12, max(1, len(values) - 4))
        last_week_mae = (
            sum(abs(values[i] - values[i - 1]) for i in range(len(values) - eval_n, len(values))) / eval_n
        )
        four_week_mae = (
            sum(abs(values[i] - sum(values[i - 4 : i]) / 4.0) for i in range(len(values) - eval_n, len(values)))
            / eval_n
        )

    ka_inv = get_karnataka_inventory()
    ka_files = len(ka_inv)
    ka_rows = sum(item["rows"] for item in ka_inv)
    try:
        ka_cities = len(load_karnataka_table("karnataka_cities.csv"))
        ka_pois_df = load_karnataka_table("karnataka_attractions_poi.csv")
        ka_pois = len(ka_pois_df)
        ka_cult = int(ka_pois_df["poi_category"].isin(CULTURAL_CATEGORIES).sum())
    except Exception:
        ka_cities, ka_pois, ka_cult = 0, 0, 0

    return AuditReport(
        smart_tables_count=len(smart_tables),
        smart_rows_count=total_smart_rows,
        distinct_tables_count=len(smart_tables),
        distinct_rows_count=total_smart_rows,
        india_cities_count=city_count,
        india_attractions_count=poi_count,
        study_trips_count=trip_count,
        selected_stops_count=selected_count,
        cultural_attractions_count=cultural_poi,
        cultural_selected_stops_count=cultural_selected,
        distinct_catalog_pois=len(catalog_pois),
        distinct_planned_pois=len(planned_pois),
        planned_only_in_catalog=len(catalog_pois & planned_pois),
        catalog_only_unplanned_pois=len(catalog_pois - planned_pois),
        india_events_count=events_count,
        events_missing_footfall=events_missing,
        complete_weeks_count=len(complete_weeks),
        forecast_last_week_mae=round(last_week_mae, 2),
        forecast_four_week_mae=round(four_week_mae, 2),
        karnataka_files_count=ka_files,
        karnataka_rows_count=ka_rows,
        karnataka_cities_count=ka_cities,
        karnataka_attractions_count=ka_pois,
        karnataka_cultural_count=ka_cult,
    )


@lru_cache(maxsize=1)
def _cached_study_cities_tuple() -> tuple:
    from cultureroute.study_db import DEFAULT_STUDY_DB, open_study_cache

    if DEFAULT_STUDY_DB.exists():
        with open_study_cache() as conn:
            rows = conn.execute("""
                SELECT city_id, name, state, lat, lng, timezone, population, primary_language
                FROM cities
                WHERE country_code = 'IN'
                ORDER BY name ASC
            """).fetchall()
            return tuple(dict(r) for r in rows)
    with open_study_database() as smart:
        rows = smart.execute("""
            SELECT city_id, name, state, lat, lng, timezone, population, primary_language
            FROM cities
            WHERE country_code = 'IN'
            ORDER BY name ASC
        """).fetchall()
        return tuple(dict(r) for r in rows)


def get_study_cities() -> List[Dict]:
    """Retrieve the 45 Indian study cities with metadata."""
    return [dict(c) for c in _cached_study_cities_tuple()]


@lru_cache(maxsize=128)
def _cached_city_attractions_tuple(city_id: str) -> tuple:
    from cultureroute.study_db import DEFAULT_STUDY_DB, open_study_cache

    if DEFAULT_STUDY_DB.exists():
        with open_study_cache() as conn:
            matrix_origins = {
                r[0]
                for r in conn.execute(
                    "SELECT DISTINCT origin_poi_id FROM poi_travel_matrix WHERE origin_poi_id IN "
                    "(SELECT poi_id FROM activities_poi WHERE city_id = ?)",
                    (city_id,),
                ).fetchall()
            }
            rows = conn.execute(
                """
                SELECT poi_id, city_id, name, poi_category, lat, lng, typical_duration_minutes,
                       entry_cost, currency, opens_at, closes_at, accessibility, description
                FROM activities_poi
                WHERE city_id = ?
                ORDER BY name ASC
                """,
                (city_id,),
            ).fetchall()
            results = []
            for r in rows:
                d = dict(r)
                d["in_travel_matrix"] = d["poi_id"] in matrix_origins
                results.append(d)
            return tuple(results)

    with open_study_database() as smart:
        matrix_origins = {
            r[0]
            for r in smart.execute(
                "SELECT DISTINCT origin_poi_id FROM poi_travel_matrix WHERE origin_poi_id IN "
                "(SELECT poi_id FROM activities_poi WHERE city_id = ?)",
                (city_id,),
            ).fetchall()
        }
        rows = smart.execute(
            """
            SELECT poi_id, city_id, name, poi_category, lat, lng, typical_duration_minutes,
                   entry_cost, currency, opens_at, closes_at, accessibility, description
            FROM activities_poi
            WHERE city_id = ?
            ORDER BY name ASC
            """,
            (city_id,),
        ).fetchall()
        results = []
        for r in rows:
            d = dict(r)
            d["in_travel_matrix"] = d["poi_id"] in matrix_origins
            results.append(d)
        return tuple(results)


def get_city_attractions(city_id: str) -> List[Dict]:
    """Retrieve the 15 attractions for a study city, marking travel-matrix coverage."""
    return [dict(a) for a in _cached_city_attractions_tuple(city_id)]
