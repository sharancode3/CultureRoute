"""Build the dedicated karnataka_data/ folder from audited project data sources."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
STUDY_DB = ROOT_DIR / "data" / "study_cache.db"
REAL_DB = ROOT_DIR / "data" / "real_catalog.db"
UNESCO_JSON = ROOT_DIR / "data" / "wikidata_unesco_india.json"
OUT_DIR = ROOT_DIR / "karnataka_data"

KARNATAKA_UNESCO_LABELS = {
    "Hampi",
    "Pattadakal Group of Monuments",
    "Sacred Ensembles of the Hoysalas",
    "Western Ghats",
}


def build_karnataka_datasets() -> dict[str, int]:
    """Extract all Karnataka-scoped datasets into karnataka_data/ and return row counts."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}

    if not STUDY_DB.exists():
        raise FileNotFoundError(f"Missing study database: {STUDY_DB}")

    with sqlite3.connect(STUDY_DB) as conn:
        # 1. Cities in Karnataka
        cities_df = pd.read_sql_query(
            "SELECT * FROM cities WHERE state = 'Karnataka' ORDER BY name",
            conn,
        )
        cities_df.to_csv(OUT_DIR / "karnataka_cities.csv", index=False)
        counts["karnataka_cities.csv"] = len(cities_df)

        # 2. Attractions (POIs) in Karnataka with city_name joined
        pois_df = pd.read_sql_query(
            """
            SELECT a.*, c.name AS city_name, c.state, c.region
            FROM activities_poi a
            JOIN cities c ON c.city_id = a.city_id
            WHERE c.state = 'Karnataka'
            ORDER BY c.name, a.name
            """,
            conn,
        )
        pois_df.to_csv(OUT_DIR / "karnataka_attractions_poi.csv", index=False)
        counts["karnataka_attractions_poi.csv"] = len(pois_df)

        # 3. Directed POI travel matrix for Karnataka attractions
        matrix_df = pd.read_sql_query(
            """
            SELECT m.*, c.name AS city_name,
                   orig.name AS origin_poi_name, dest.name AS dest_poi_name
            FROM poi_travel_matrix m
            JOIN activities_poi orig ON orig.poi_id = m.origin_poi_id
            JOIN activities_poi dest ON dest.poi_id = m.dest_poi_id
            JOIN cities c ON c.city_id = orig.city_id
            WHERE c.state = 'Karnataka'
            ORDER BY c.name, orig.name, dest.name, m.mode
            """,
            conn,
        )
        matrix_df.to_csv(OUT_DIR / "karnataka_travel_matrix.csv", index=False)
        counts["karnataka_travel_matrix.csv"] = len(matrix_df)

        # 4. Events and festivals in Karnataka (preserving original nulls)
        events_df = pd.read_sql_query(
            """
            SELECT e.*, c.name AS city_name
            FROM events_festivals e
            JOIN cities c ON c.city_id = e.city_id
            WHERE c.state = 'Karnataka'
            ORDER BY e.start_date, e.name
            """,
            conn,
        )
        events_df.to_csv(OUT_DIR / "karnataka_events_festivals.csv", index=False)
        counts["karnataka_events_festivals.csv"] = len(events_df)

        existing_tables = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }

        # 5. User interactions matched to Karnataka POIs (preserve existing if not in SmartTrip DB)
        if "user_interactions" in existing_tables:
            inter_df = pd.read_sql_query(
                """
                SELECT ui.*, c.name AS city_name, a.name AS poi_name, a.poi_category
                FROM user_interactions ui
                JOIN activities_poi a ON ui.entity_type = 'poi' AND ui.entity_id = a.poi_id
                JOIN cities c ON c.city_id = a.city_id
                WHERE c.state = 'Karnataka'
                ORDER BY ui.occurred_at
                """,
                conn,
            )
            inter_df.to_csv(OUT_DIR / "karnataka_user_interactions.csv", index=False)
            counts["karnataka_user_interactions.csv"] = len(inter_df)
        elif (OUT_DIR / "karnataka_user_interactions.csv").exists():
            counts["karnataka_user_interactions.csv"] = len(pd.read_csv(OUT_DIR / "karnataka_user_interactions.csv"))

        # 6. Trips targeting Karnataka cities
        trips_df = pd.read_sql_query(
            """
            SELECT t.*, c.name AS destination_city_name
            FROM trips t
            JOIN cities c ON c.city_id = t.destination_city_id
            WHERE c.state = 'Karnataka'
            ORDER BY t.start_date, t.trip_id
            """,
            conn,
        )
        trips_df.to_csv(OUT_DIR / "karnataka_trips.csv", index=False)
        counts["karnataka_trips.csv"] = len(trips_df)

        # 7. Confirmed itinerary stops in Karnataka
        stops_df = pd.read_sql_query(
            """
            SELECT ii.*, c.name AS city_name, a.name AS poi_name, a.poi_category,
                   t.trip_id, t.status AS trip_status, i.is_active AS itinerary_active
            FROM itinerary_items ii
            JOIN itineraries i ON i.itinerary_id = ii.itinerary_id
            JOIN trips t ON t.trip_id = i.trip_id
            JOIN cities c ON c.city_id = t.destination_city_id
            JOIN activities_poi a ON a.poi_id = ii.entity_id
            WHERE c.state = 'Karnataka'
              AND ii.item_type = 'poi'
              AND ii.entity_type = 'poi'
            ORDER BY c.name, t.trip_id, ii.day_index, ii.sort_order
            """,
            conn,
        )
        stops_df.to_csv(OUT_DIR / "karnataka_itinerary_stops.csv", index=False)
        counts["karnataka_itinerary_stops.csv"] = len(stops_df)

        # 8. Hotels in Karnataka
        hotels_df = pd.read_sql_query(
            """
            SELECT h.*, c.name AS city_name
            FROM hotels h
            JOIN cities c ON c.city_id = h.city_id
            WHERE c.state = 'Karnataka'
            ORDER BY c.name, h.name
            """,
            conn,
        )
        hotels_df.to_csv(OUT_DIR / "karnataka_hotels.csv", index=False)
        counts["karnataka_hotels.csv"] = len(hotels_df)

        # 9. Tour guides in Karnataka (preserve existing if not in SmartTrip DB)
        if "tour_guides" in existing_tables:
            guides_df = pd.read_sql_query(
                """
                SELECT g.*, c.name AS city_name
                FROM tour_guides g
                JOIN cities c ON c.city_id = g.city_id
                WHERE c.state = 'Karnataka'
                ORDER BY c.name, g.rating DESC
                """,
                conn,
            )
            guides_df.to_csv(OUT_DIR / "karnataka_tour_guides.csv", index=False)
            counts["karnataka_tour_guides.csv"] = len(guides_df)
        elif (OUT_DIR / "karnataka_tour_guides.csv").exists():
            counts["karnataka_tour_guides.csv"] = len(pd.read_csv(OUT_DIR / "karnataka_tour_guides.csv"))

        # 10. Airports in Karnataka
        airports_df = pd.read_sql_query(
            """
            SELECT ap.*, c.name AS city_name
            FROM airports ap
            JOIN cities c ON c.city_id = ap.city_id
            WHERE c.state = 'Karnataka'
            ORDER BY c.name, ap.iata
            """,
            conn,
        )
        airports_df.to_csv(OUT_DIR / "karnataka_airports.csv", index=False)
        counts["karnataka_airports.csv"] = len(airports_df)

    # 11 & 12. Real-place catalog Karnataka slices
    if REAL_DB.exists():
        with sqlite3.connect(REAL_DB) as rconn:
            real_places = pd.read_sql_query(
                "SELECT * FROM places WHERE state = 'Karnataka' ORDER BY name",
                rconn,
            )
            real_places.to_csv(OUT_DIR / "karnataka_real_heritage_places.csv", index=False)
            counts["karnataka_real_heritage_places.csv"] = len(real_places)

            real_settlements = pd.read_sql_query(
                "SELECT * FROM settlements WHERE state = 'Karnataka' ORDER BY name",
                rconn,
            )
            real_settlements.to_csv(OUT_DIR / "karnataka_real_settlements.csv", index=False)
            counts["karnataka_real_settlements.csv"] = len(real_settlements)

    # 13. Wikidata UNESCO sites in Karnataka
    if UNESCO_JSON.exists():
        raw_unesco = json.loads(UNESCO_JSON.read_text(encoding="utf-8"))
        ka_unesco = []
        for entry in raw_unesco:
            label = entry.get("itemLabel", {}).get("value", "")
            if label in KARNATAKA_UNESCO_LABELS:
                coord_val = entry.get("coord", {}).get("value", "")
                lon, lat = None, None
                if coord_val.startswith("Point(") and coord_val.endswith(")"):
                    parts = coord_val[6:-1].split()
                    if len(parts) == 2:
                        lon, lat = float(parts[0]), float(parts[1])
                ka_unesco.append({
                    "wikidata_uri": entry.get("item", {}).get("value"),
                    "name": label,
                    "longitude": lon,
                    "latitude": lat,
                    "state": "Karnataka",
                })
        # Deduplicate by name + coordinates
        seen = set()
        deduped_unesco = []
        for row in ka_unesco:
            key = (row["name"], row["longitude"], row["latitude"])
            if key not in seen:
                seen.add(key)
                deduped_unesco.append(row)
        (OUT_DIR / "karnataka_unesco_sites.json").write_text(
            json.dumps(deduped_unesco, indent=2),
            encoding="utf-8",
        )
        counts["karnataka_unesco_sites.json"] = len(deduped_unesco)

    return counts


if __name__ == "__main__":
    summary = build_karnataka_datasets()
    print(f"Built karnataka_data/ with {len(summary)} files:")
    for fname, cnt in summary.items():
        print(f"  - {fname}: {cnt} rows")
