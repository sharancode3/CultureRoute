"""CultureRoute Study Database Builder, Catalog, and Metric Contracts.

Compiles the approved SmartTrip synthetic research archive (SmartTrip (1).zip -> PS-01.db)
into an atomic, reproducible, read-only SQLite study database (data/study_cache.db), and
documents the separate dedicated Karnataka folder extract (karnataka_data/).

Guarantees:
- Exactly 18 canonical SmartTrip tables and 32,627 total rows (WanderMatch removed).
- Strict preservation of raw nulls, currency, and source IDs.
- Documented SQL views for the 45 Indian study cities, 675 attractions, 411 active trips,
  3,191 confirmed stops, 225 Indian events, and 60 Karnataka attractions.
- Shared result contracts and safe public projections masking sensitive user fields.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
from functools import lru_cache
import json
from pathlib import Path
import sqlite3
import tempfile
from typing import Any, Dict, Generator, List, Optional, Set
import zipfile

ROOT_DIR = Path(__file__).resolve().parent.parent
SMART_TRIP_ZIP = ROOT_DIR / "SmartTrip (1).zip"
SMART_DB_ENTRY = "SmartTrip/data/PS-01.db"
KARNATAKA_DIR = ROOT_DIR / "karnataka_data"
DEFAULT_STUDY_DB = ROOT_DIR / "data" / "study_cache.db"

SCHEMA_VERSION = "3.0.0"
CULTURAL_CATEGORIES = ("heritage", "museum", "religious", "food")

# Sensitive columns masked from public DEV Lab / Datasets projections
SENSITIVE_COLUMNS: Set[str] = {
    "password_hash",
    "password",
    "email",
    "phone_number",
    "phone",
    "national_id",
    "passport_number",
    "credit_card_last4",
    "payment_method_token",
}


@dataclass(frozen=True)
class TableCatalogEntry:
    table_name: str
    origin_pack: str  # "SmartTrip"
    grain: str
    row_count: int
    columns: List[str]
    column_types: Dict[str, str]
    primary_key: List[str]
    foreign_keys: List[Dict[str, str]]
    null_counts: Dict[str, int]
    safe_columns: List[str]


@dataclass(frozen=True)
class StudyDatabaseMetadata:
    schema_version: str
    build_timestamp: str
    smart_sha256: str
    total_tables: int
    total_rows: int
    smart_tables: List[str]


@dataclass(frozen=True)
class StudyDatabaseCatalog:
    metadata: StudyDatabaseMetadata
    tables: Dict[str, TableCatalogEntry]


@dataclass(frozen=True)
class MetricContract:
    name: str
    definition: str
    population: str
    filters: str
    grain: str
    units: str
    value: Any
    formatted_value: str
    null_policy: str
    cutoff: str
    source_references: List[str]
    numerator: Optional[float] = None
    denominator: Optional[float] = None


@dataclass(frozen=True)
class PlotDatasetContract:
    name: str
    title: str
    question: str
    grain: str
    filters: str
    units: str
    data: List[Dict[str, Any]]
    source_references: List[str]


@dataclass(frozen=True)
class TableExportContract:
    name: str
    columns: List[str]
    rows: List[List[Any]]
    row_count: int
    format_type: str = "csv"
    formula_safe: bool = True


def get_pack_digests() -> str:
    """Compute and return the SHA-256 digest for the SmartTrip zip archive."""
    if not SMART_TRIP_ZIP.exists():
        raise FileNotFoundError(f"SmartTrip archive missing: {SMART_TRIP_ZIP}")
    return hashlib.sha256(SMART_TRIP_ZIP.read_bytes()).hexdigest()


def _determine_grain(table_name: str) -> str:
    """Document the natural key and domain grain for each canonical SmartTrip table."""
    grains = {
        "activities_poi": "1 row per point of interest / attraction (key: poi_id)",
        "airlines": "1 row per airline carrier (key: airline_id)",
        "airports": "1 row per airport terminal (key: airport_id)",
        "categories": "1 row per domain category tag (key: category_id)",
        "cities": "1 row per city (key: city_id)",
        "countries": "1 row per country reference record (key: country_id)",
        "currencies": "1 row per ISO 4217 currency (key: currency_id)",
        "events_festivals": "1 row per festival or seasonal event (key: event_id)",
        "flight_fares": "1 row per flight fare tier (key: fare_id)",
        "flights": "1 row per scheduled flight leg (key: flight_id)",
        "hotels": "1 row per hotel / accommodation property (key: hotel_id)",
        "itineraries": "1 row per trip itinerary version (key: itinerary_id)",
        "itinerary_items": "1 row per scheduled itinerary stop (key: item_id)",
        "languages": "1 row per language reference entry (key: language_id)",
        "place_kb": "1 row per textual city/POI knowledge snippet (key: chunk_id)",
        "poi_travel_matrix": "1 row per directed leg and mode between POIs (key: matrix_id)",
        "trips": "1 row per user trip plan (key: trip_id)",
        "users": "1 row per registered traveler profile (key: user_id)",
    }
    return grains.get(table_name, f"1 row per entity in {table_name}")


def build_study_database(target_path: Optional[Path] = None, force: bool = False) -> StudyDatabaseCatalog:
    """Build the single atomic SQLite study database from SmartTrip (1).zip."""
    db_path = target_path or DEFAULT_STUDY_DB
    db_path.parent.mkdir(parents=True, exist_ok=True)
    smart_hash = get_pack_digests()

    if db_path.exists() and not force:
        try:
            existing = load_study_catalog(db_path)
            if (
                existing.metadata.schema_version == SCHEMA_VERSION
                and existing.metadata.smart_sha256 == smart_hash
                and existing.metadata.total_tables == 18
                and existing.metadata.total_rows == 32627
            ):
                return existing
        except Exception:
            pass

    temp_paths: List[Path] = []
    tmp_out = db_path.with_suffix(".tmp")
    if tmp_out.exists():
        tmp_out.unlink()

    try:
        with zipfile.ZipFile(SMART_TRIP_ZIP) as z1:
            with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as t1:
                t1.write(z1.read(SMART_DB_ENTRY))
                temp_paths.append(Path(t1.name))

        smart_conn = sqlite3.connect(f"{temp_paths[0].as_uri()}?mode=ro", uri=True)
        smart_conn.row_factory = sqlite3.Row

        smart_tables = sorted([
            r[0]
            for r in smart_conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        ])

        if len(smart_tables) != 18:
            raise ValueError(f"Expected 18 tables in SmartTrip PS-01.db, found {len(smart_tables)}")

        dest_conn = sqlite3.connect(tmp_out)
        dest_conn.execute("PRAGMA synchronous = OFF")
        dest_conn.execute("PRAGMA journal_mode = MEMORY")

        catalog_entries: Dict[str, TableCatalogEntry] = {}
        total_rows_copied = 0

        for tbl in smart_tables:
            ddl_row = smart_conn.execute(
                "SELECT sql FROM sqlite_master WHERE type='table' AND name = ?",
                (tbl,),
            ).fetchone()
            dest_conn.execute(ddl_row[0])

            cols_info = smart_conn.execute(f'PRAGMA table_info("{tbl}")').fetchall()
            col_names = [r["name"] for r in cols_info]
            col_types = {r["name"]: r["type"] for r in cols_info}
            pks = [r["name"] for r in cols_info if r["pk"] > 0]

            fk_info = smart_conn.execute(f'PRAGMA foreign_key_list("{tbl}")').fetchall()
            foreign_keys = [
                {"table": r["table"], "from": r["from"], "to": r["to"]}
                for r in fk_info
            ]

            rows = smart_conn.execute(f'SELECT * FROM "{tbl}"').fetchall()
            if rows:
                placeholders = ",".join(["?"] * len(col_names))
                dest_conn.executemany(
                    f'INSERT INTO "{tbl}" VALUES ({placeholders})',
                    [tuple(r) for r in rows],
                )

            row_count = len(rows)
            total_rows_copied += row_count

            null_counts: Dict[str, int] = {}
            for col in col_names:
                n_count = smart_conn.execute(
                    f'SELECT count(*) FROM "{tbl}" WHERE "{col}" IS NULL'
                ).fetchone()[0]
                null_counts[col] = int(n_count)

            safe_cols = [c for c in col_names if c.lower() not in SENSITIVE_COLUMNS]

            catalog_entries[tbl] = TableCatalogEntry(
                table_name=tbl,
                origin_pack="SmartTrip",
                grain=_determine_grain(tbl),
                row_count=row_count,
                columns=col_names,
                column_types=col_types,
                primary_key=pks,
                foreign_keys=foreign_keys,
                null_counts=null_counts,
                safe_columns=safe_cols,
            )

        if total_rows_copied != 32627:
            raise ValueError(f"SmartTrip total row reconciliation failed: expected 32,627, got {total_rows_copied}")

        # Documented SQL study views
        dest_conn.execute("""
            CREATE VIEW view_study_cities AS
            SELECT * FROM cities WHERE country_code = 'IN'
        """)

        dest_conn.execute("""
            CREATE VIEW view_study_attractions AS
            SELECT a.* FROM activities_poi a
            JOIN cities c USING(city_id)
            WHERE c.country_code = 'IN'
        """)

        dest_conn.execute("""
            CREATE VIEW view_study_trips AS
            SELECT t.* FROM trips t
            JOIN cities c ON c.city_id = t.destination_city_id
            WHERE c.country_code = 'IN' AND t.status <> 'cancelled'
        """)

        dest_conn.execute("""
            CREATE VIEW view_study_selected_stops AS
            SELECT ii.*, i.trip_id, t.destination_city_id, a.poi_category, a.name as poi_name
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
        """)

        dest_conn.execute("""
            CREATE VIEW view_study_events AS
            SELECT e.* FROM events_festivals e
            JOIN cities c USING(city_id)
            WHERE c.country_code = 'IN'
        """)

        dest_conn.execute("""
            CREATE VIEW view_karnataka_attractions AS
            SELECT a.*, c.name as city_name FROM activities_poi a
            JOIN cities c USING(city_id)
            WHERE c.state = 'Karnataka'
        """)

        meta = StudyDatabaseMetadata(
            schema_version=SCHEMA_VERSION,
            build_timestamp=datetime.now(timezone.utc).isoformat(),
            smart_sha256=smart_hash,
            total_tables=len(smart_tables),
            total_rows=total_rows_copied,
            smart_tables=smart_tables,
        )

        dest_conn.execute("""
            CREATE TABLE _study_metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
        """)
        dest_conn.execute(
            "INSERT INTO _study_metadata (key, value) VALUES ('catalog_json', ?)",
            (
                json.dumps({
                    "metadata": asdict(meta),
                    "tables": {k: asdict(v) for k, v in catalog_entries.items()},
                }),
            ),
        )

        dest_conn.commit()
        dest_conn.close()
        smart_conn.close()

        if db_path.exists():
            db_path.unlink()
        tmp_out.rename(db_path)

        load_study_catalog.cache_clear()
        return StudyDatabaseCatalog(metadata=meta, tables=catalog_entries)

    finally:
        if tmp_out.exists():
            tmp_out.unlink()
        for p in temp_paths:
            p.unlink(missing_ok=True)


@lru_cache(maxsize=16)
def load_study_catalog(db_path: Optional[Path] = None) -> StudyDatabaseCatalog:
    """Read schema catalog and metadata from the compiled study SQLite database."""
    path = db_path or DEFAULT_STUDY_DB
    if not path.exists():
        return build_study_database(path)

    conn = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
    try:
        row = conn.execute("SELECT value FROM _study_metadata WHERE key = 'catalog_json'").fetchone()
        if not row:
            conn.close()
            return build_study_database(path, force=True)
        data = json.loads(row[0])
        meta_dict = data["metadata"]
        if meta_dict.get("schema_version") != SCHEMA_VERSION:
            conn.close()
            return build_study_database(path, force=True)
        meta = StudyDatabaseMetadata(**meta_dict)
        tables = {k: TableCatalogEntry(**v) for k, v in data["tables"].items()}
        return StudyDatabaseCatalog(metadata=meta, tables=tables)
    except Exception:
        conn.close()
        return build_study_database(path, force=True)
    finally:
        try:
            conn.close()
        except Exception:
            pass


@contextmanager
def open_study_cache(db_path: Optional[Path] = None) -> Generator[sqlite3.Connection, None, None]:
    """Provide a read-only connection to the canonical SmartTrip study SQLite database."""
    path = db_path or DEFAULT_STUDY_DB
    if not path.exists():
        build_study_database(path)
    else:
        load_study_catalog(path)

    conn = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CultureRoute Study Database Builder (SmartTrip)")
    parser.add_argument("--build", action="store_true", help="Build or rebuild study_cache.db")
    parser.add_argument("--force", action="store_true", help="Force rebuild even if cache exists")
    parser.add_argument("--output", type=Path, default=DEFAULT_STUDY_DB, help="Target database path")
    args = parser.parse_args()

    print(f"Building CultureRoute SmartTrip database at {args.output}...")
    cat = build_study_database(args.output, force=args.force)
    print(f"Build complete: {cat.metadata.total_tables} tables, {cat.metadata.total_rows:,} rows.")
    print(f"Tables: {', '.join(cat.metadata.smart_tables)}")
