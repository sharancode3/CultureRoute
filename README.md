# CultureRoute — Karnataka Cultural Tourism & DEV Syllabus Workbench

**CultureRoute** is a data-driven cultural day-trip discovery, planning, and comparison application paired with an interactive **Data Exploration & Visualization (DEV Units 1–5)** workbench built exclusively on the 13-file **Karnataka** dataset (`karnataka_data/`).

> **Verified Active Scope (`main`):** **4 indexed Karnataka cities** (`Bengaluru`, `Gokarna`, `Hampi`, `Mysuru`) · **60 listed attractions** (`15` per city) · **424 directed travel legs** · **13 read-only source files** (`12` CSV + `1` JSON) · **1,770 total rows across distinct table grains**.

---

## Architecture Overview

```mermaid
flowchart LR
    RAW["karnataka_data/<br/>(12 CSV + 1 JSON, Read-Only)"] --> APP["Part 1: Traveler Workflows<br/>Discover -> Planner -> Compare"]
    RAW --> U1["Unit 1: Datasets & EDA<br/>(datasets_view.py)"]
    RAW --> U2["Unit 2: Derived-Copy Lab<br/>(unit2_lab.py)"]
    RAW --> U3["Unit 3: Stats & TSA Audit<br/>(unit3_stats.py)"]
    RAW --> U4["Unit 4: Wilke Gallery<br/>(unit4_gallery.py)"]
    RAW --> U5["Unit 5: Safe DSL + Read-Only SQL<br/>(dev_lab_view.py)"]
    OLLAMA["Local Ollama (localhost:11434)<br/>or Deterministic Fallback"] --> U5
```

---

## Application Routes (9-Screen Sitemap)

| Group | Route | Query Slug | Purpose |
| :--- | :--- | :--- | :--- |
| **Application** | **Overview** | `?view=overview` | Project summary, live derived Karnataka metrics, category shares, and entry points |
| **Application** | **Discover** | `?view=discover` | City-scoped attraction catalog (`60` POIs), `Unknown`-safe filters, spatial views, and UNESCO/heritage anchors |
| **Application** | **Planner** | `?view=planner` | Deterministic **Plan A (Fastest)** vs. **Plan B (Most Cultural)** builder with frozen snapshot & stale-edit alerts |
| **Application** | **Compare** | `?view=compare` | Side-by-side trade-off summary (minutes, INR cost, CO2 carbon, cultural stops) & CSV export |
| **DEV Syllabus** | **Datasets (Unit 1)** | `?view=datasets` | Source inventory, normalized JSON preview, semantic field dictionary, Tukey `1.5*IQR` anomalies, Wilson vs. Beta(1,1) intervals |
| **DEV Syllabus** | **DEV Analytics (U2–U4)** | `?view=insights` | Interactive Units 2, 3, and 4 syllabus modules with equations, charts, and data disclosures |
| **DEV Syllabus** | **DEV Lab (U5 + AI)** | `?view=devlab` | Safe allowlisted JSON DSL + Pandas preview, bounded `SELECT`-only SQLite sandbox, and inline local assistant |
| **System** | **Settings** | `?view=settings` | Session-local preferences (default city, icon-rail sidebar, table density, chart style, reduced motion, reset) |
| **System** | **Information** | `?view=information` | Concise scope, 13-file inventory, and syllabus map with direct route navigation |

---

## `karnataka_data/` Source Inventory (Read-Only)

Raw source files in `karnataka_data/` are never modified on disk; all transformations operate strictly on isolated in-memory derived copies (`df.copy()`).

| File Name | Format | Rows | Columns | Table Grain |
| :--- | :---: | ---: | ---: | :--- |
| `karnataka_user_interactions.csv` | CSV | 653 | 16 | 1 row per simulated attraction interaction event |
| `karnataka_itinerary_stops.csv` | CSV | 477 | 26 | 1 row per scheduled itinerary stop |
| `karnataka_travel_matrix.csv` | CSV | 424 | 14 | 1 row per directed origin -> destination leg (`cab` / `walk`) |
| `karnataka_attractions_poi.csv` | CSV | 60 | 26 | 1 row per curated attraction (`15` per indexed city) |
| `karnataka_real_settlements.csv` | CSV | 52 | 14 | 1 row per OpenStreetMap / gazetteer settlement node |
| `karnataka_trips.csv` | CSV | 39 | 18 | 1 row per synthetic study trip record |
| `karnataka_events_festivals.csv` | CSV | 20 | 18 | 1 row per regional event (`3` missing `expected_footfall`, `10` missing `currency`) |
| `karnataka_hotels.csv` | CSV | 20 | 21 | 1 row per sample accommodation listing |
| `karnataka_tour_guides.csv` | CSV | 8 | 17 | 1 row per sample guide profile |
| `karnataka_airports.csv` | CSV | 5 | 11 | 1 row per regional Karnataka airport entry |
| `karnataka_unesco_sites.json` | JSON | 5 | 5 | 1 object per Karnataka UNESCO World Heritage entry |
| `karnataka_cities.csv` | CSV | 4 | 16 | 1 row per indexed Karnataka city (`Bengaluru`, `Gokarna`, `Hampi`, `Mysuru`) |
| `karnataka_real_heritage_places.csv` | CSV | 3 | 21 | 1 row per OpenStreetMap heritage anchor (`UNKNOWN` statuses preserved) |
| **Total (Distinct Grains)** | **12 CSV + 1 JSON** | **1,770** | — | **Never equate total multi-grain rows with the 60-attraction catalog** |

---

## DEV Syllabus Coverage (Units 1–5)

| Unit | Core Topics Demonstrated | Module |
| :--- | :--- | :--- |
| **Unit 1** | Exploratory vs. confirmatory analysis, Nominal/Ordinal/Interval/Ratio semantic scales, semi-structured JSON normalization, Tukey `1.5*IQR` anomalies, Classical Wilson vs. Bayesian Beta(1,1) intervals | [datasets_view.py](cultureroute/datasets_view.py) |
| **Unit 2** | Reversible `df.copy()` deduplication, safe replacement (refusing unknown fee -> `0`), exact cell-level `Before -> After` diff, seeded masked `Listwise Deletion` / `Mean` / `Median` / guarded `Lognormal MLE`, `pd.cut` & `pd.qcut`, cardinality-checked joins blocking `many:many` | [unit2_lab.py](cultureroute/unit2_lab.py) |
| **Unit 3** | Descriptive statistics (mean, median, mode, variance, std, IQR, skewness, excess kurtosis), `observed=False` GroupBy/Crosstab with totals, Pearson/Spearman correlation (`Correlation != Causation`), labeled Simpson's teaching fixture, timestamp-audited TSA (`Asia/Kolkata`, `W-MON`, naive / seasonal-4w / 4w-MA baselines) | [unit3_stats.py](cultureroute/unit3_stats.py) |
| **Unit 4** | Wilke question-first chart chooser + override, non-red/green `ACCESSIBLE_PALETTE`, synchronized City filter & `Log10` guard, Histogram + KDE, Box + Violin, ECDF + Normal Q-Q, Quantile Dot Plot + 95% Wilson CI | [unit4_gallery.py](cultureroute/unit4_gallery.py) |
| **Unit 5** | Allowlisted JSON Operation DSL (`preview`, `describe`, `missing`, `groupby`, `multiindex`, `regex`, `filter_sort`, `pivot`, `vectorize`), Pandas code preview, bounded `SELECT`-only SQLite sandbox, local assistant chat directly below editor | [dev_lab_view.py](cultureroute/dev_lab_view.py) |

---

## Execution Safety & Local AI Architecture

- **No Unrestricted `exec()` / `eval()`:** [dev_lab_view.py](cultureroute/dev_lab_view.py) blocks arbitrary Python imports, file I/O, subprocesses, and network calls (`FORBIDDEN_PATTERNS`). All editor and assistant requests are validated against `ALLOWED_OPS`, `ALLOWED_CHARTS`, `df.columns`, and bounded row limits (`1–200`) before executing trusted Pandas/Plotly handlers.
- **Bounded Read-Only SQL:** `ReadOnlySQLSandbox` ([dev_lab.py](cultureroute/dev_lab.py)) enforces a SQLite authorizer allowing single `SELECT` queries only (`DROP`, `DELETE`, `INSERT`, `ATTACH` are blocked).
- **Loopback-Only Local LLM (Optional):** When `ollama serve` is running on `http://localhost:11434` (`qwen2.5-coder:3b`, `gemma3:4b`, or `qwen3:4b-instruct-2507-q4_K_M`), DEV Lab sends only schema metadata and `KARNATAKA_SEMANTIC_CONTEXT` (never raw source files or external API calls) to generate a validated JSON plan. When Ollama is offline, DEV Lab transparently uses a clearly labeled **Deterministic Rule Engine** fallback.

---

## Quickstart & Commands

```powershell
# 1. Activate environment and install dependencies
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Launch CultureRoute locally
python -m streamlit run app.py --server.address localhost --server.port 8501

# 3. Optional: Enable local Ollama assistant (loopback only)
ollama serve
```

### Verification Tests

```powershell
# Run the Karnataka Stage 1-8 acceptance suite (zero warnings)
.\.venv\Scripts\python.exe -m pytest tests\test_karnataka_stages_acceptance.py -q --tb=short

# Run active Karnataka + explorer + dataset + release suites
.\.venv\Scripts\python.exe -m pytest tests\test_karnataka_stages_acceptance.py tests\test_folder_explorer.py tests\test_p2_datasets.py tests\test_r8_release_verification.py -q --tb=short
```

---

## Project Structure

```text
CultureRoute/
├── app.py                              # Main 9-route Streamlit entrypoint & Planner/Compare/Settings/Information
├── requirements.txt                    # Python dependencies
├── karnataka_data/                     # Read-only active dataset (12 CSV + 1 JSON, 1,770 multi-grain rows)
├── cultureroute/
│   ├── ui_components.py                # Consolidated CSS tokens, SVG icon rail, mobile drawer a11y, editorial cards
│   ├── study_data.py                   # Read-only karnataka_data/ inventory & loaders
│   ├── datasets_view.py                # Unit 1 dataset viewer, JSON normalization, semantic dictionary & EDA
│   ├── unit2_lab.py                    # Unit 2 reversible transformation, imputation/MLE, binning & join lab
│   ├── unit3_stats.py                  # Unit 3 univariate/bivariate stats, grouping/pivot & TSA audit
│   ├── unit4_gallery.py                # Unit 4 Wilke question-first visualization gallery
│   ├── insights_view.py                # DEV Analytics (Units 2-4) container
│   ├── dev_lab_view.py                 # Unit 5 safe DSL/SQL workbench & local assistant chat below editor
│   ├── dev_lab.py                      # ReadOnlySQLSandbox & derived CSV/Parquet exporters
│   ├── planner.py / routing.py         # Deterministic day-trip planner & directed matrix leg helpers
│   └── folder_explorer.py              # Custom file/upload inspector
├── docs/
│   ├── UI_UX.md                        # Active UI/UX specification + historical notes
│   ├── uiux_design_reference.md        # Editorial prototype token reference
│   ├── implementation/                 # Sequential Karnataka DEV repair playbook
│   ├── reviews/                        # Browser audit documentation
│   └── syllabus/                       # Authoritative DEV Units 1-5 reference PDFs
└── tests/
    ├── test_karnataka_stages_acceptance.py  # Active Stage 1-8 Karnataka acceptance suite
    └── ...                             # Supporting and legacy test modules
```

---

## Scope, Limitations & Archive Note

- **Scope:** The 4 indexed cities and 60 listed attractions reflect curated/synthetic project tables for educational demonstration and do **not** represent statewide Karnataka coverage or observed real-world tourism demand.
- **Unknown Preservation:** Missing entry fees, opening hours, and step-free accessibility fields remain explicitly labeled `Unknown` rather than being imputed as `0` or `"free"`.
- **Legacy Files:** Older 45-city / SmartTrip / WanderMatch historical references in archived docs (`docs/PHASE8_REPAIR.md`, lower sections of `docs/UI_UX.md`, and legacy tests) are preserved for traceability and are not used by the active Karnataka build.
