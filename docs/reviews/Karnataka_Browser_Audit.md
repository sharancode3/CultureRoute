# CultureRoute Karnataka Build — Browser Audit

**Audit date:** 9 December 2026  
**Application checked:** `http://localhost:8501/?view=overview`  
**Repository:** `CultureRoute`, working branch `Karnataka`  
**Scope:** Browser walkthrough of each visible application area and targeted review of navigation, data, analytics, and DEV Lab implementation. This is an audit and repair plan; application code was not changed.

## 1. Current product snapshot

The running app is the Karnataka-specific build, not the earlier SmartTrip/WanderMatch, 45-city version described by inherited documents.

The current app identifies:

- **4 cities:** Bengaluru, Gokarna, Hampi, and Mysuru.
- **13 source files:** 12 CSV files and 1 JSON file under `karnataka_data/`.
- **1,770 total source rows** across files with different grains.
- **60 attraction/POI records** in the attraction catalog.

These are not interchangeable denominators. The 1,770 rows include different tables such as places, directed travel legs, itinerary stops, trips, interactions, events, and heritage entries. Every screen must show the count and denominator for the specific table and question displayed. Four cities is the current indexed scope; it does not establish coverage of all Karnataka.

The application exposes eight current navigation destinations: Overview, Discover, Planner, Compare, Datasets (Unit 1), DEV Analytics (Units 1–4), DEV Lab (Unit 5 + local AI), and Information.

The five supplied unit PDFs are in `docs/syllabus/`. Their course concepts, rather than old 45-city product notes, should drive the next implementation.

## 2. Browser walkthrough and confirmed findings

The live app was opened at a 1920 × 912 desktop viewport. All eight current destinations were reached through application navigation. This was a visual route walkthrough, not exhaustive testing of every control and not a mobile-browser test.

| Area | What is present | Confirmed issue or required verification |
| --- | --- | --- |
| **Overview** | Karnataka scope, dataset totals, project explanation, entry points to the app | Category cards show counts such as 72, 53, 48, and 38 even though the current attraction table has 60 rows. Those cannot be current Karnataka counts. Replace with live aggregates or remove them. Too much explanation precedes the data. |
| **Discover** | City/category/fee/accessibility filters; attraction table; map/chart views; UNESCO/heritage view | Hampi showed 15 attractions and route-leg coverage for 10 of those 15. Keep this as a Hampi/table-specific coverage statement, never statewide coverage. Verify missing fee/accessibility/hours display as unknown, not free/inaccessible/closed. Reduce repeated explanation and keep filters/result count together. |
| **Planner** | City/date/start time/hours/budget/stop-count/mode/accessibility/category inputs; two plan outputs and schedules | The default date was 29 August 2026, already past on the audit date. Avoid stale dated results. Make the input snapshot/result staleness explicit; preserve unknowns. Verify route direction, mode, budget, visit time, and feasibility against source rows. |
| **Compare** | Side-by-side fastest/most-cultural plan summary, route/schedule details, city examples | Compare plans from the same frozen input snapshot. Identify recalculation; show when both objectives return the same result. Verify infeasible, stale, and empty states. |
| **Datasets (Unit 1)** | Four summary metrics; source inventory; data-type/scale reference; file/table view | The absolute local source path appears in the UI. Replace with a safe display name and provenance summary. Put table preview, schema, row count, missingness, and types ahead of long copy. Show nested JSON as semi-structured, not as a flat CSV. |
| **DEV Analytics (Units 1–4)** | Four unit tabs for EDA/inference, cleaning, statistics/TSA/modeling, and visualization | Unit boundaries are easy to miss. The page advertises OLS, logistic regression, K-means, Simpson’s paradox, and other methods; some are not named in the supplied outline. Keep required syllabus content prominent and extras optional only when justified. Validate statistics, charts, dates, sample sizes, intervals, and forecasts against source data. |
| **DEV Lab (Unit 5 + AI)** | Python editor/recipes and output console; separate Local AI Assistant tab; Unit 5 walkthrough; bounded read-only SQL code exists in a backend module | AI is in a separate tab, not directly below the editor as requested. When Ollama is offline, a deterministic rule synthesizer runs; label this accurately. The Python runner calls `exec` with normal built-ins and executes model-generated code. This is not an in-memory/read-only sandbox: Python built-ins can access files, processes, and network. Replace this before claiming safety/read-only behavior. |
| **Information** | Page-by-page guide, dataset summary, unit map, app/backend explanation | Useful but text-heavy. Verify all claims against actual routes and files. “Complete” Unit 1–5 coverage and read-only SQL claims need working evidence. There is no separate Settings destination, despite an earlier request. |

### Shell, sidebar, and layout

- Sidebar navigation currently uses Streamlit buttons and Material icon names. Navigation is grouped and the selected item is visible.
- Collapsing the sidebar removes it. The collapsed view leaves only a small expand control, reproducing the reported vanishing-sidebar behavior.
- Navigation updates session state and the `view` query parameter. Keep URL, session, active item, and rendered view synchronized across reruns, refresh, back/forward, and collapse/expand.
- The app uses the warm paper, charcoal, oxblood, and sketch-blue language described in `docs/UI_UX.md`. That document still describes the earlier 45-city/Synthetic Study product and cannot be treated as current scope without reconciliation.
- A Plotly chart sometimes appeared narrow immediately after switching sections and then grew to expected width. Reproduce and eliminate this layout shift rather than relying on delayed resize.
- The desktop walkthrough did not establish mobile, keyboard, reduced-motion, contrast, or overflow behavior. Stage 8 requires these checks at narrow widths.

## 3. Code-level evidence

- `cultureroute/ui_components.py`: `render_sidebar_navigation()` renders native buttons; `_nav_to_view()` sets `active_view` and the query parameter. The collapse problem is consistent with relying on Streamlit’s built-in collapse rather than an application-owned compact rail.
- `cultureroute/datasets_view.py`: reports 13 files and 1,770 rows and prints the raw `KARNATAKA_DIR` path. Scale mappings are partly hand-authored; field scales must be justified by meaning, not dtype alone.
- `cultureroute/insights_view.py`: Karnataka-specific analytics are grouped into Unit 1–4 tabs.
- `cultureroute/dev_lab_view.py`: Ollama is called over `http://localhost:11434`; a deterministic generator is used if unavailable. The model is asked to return Python code and `_execute_python_code()` executes it with normal `__builtins__`.
- `cultureroute/dev_lab.py`: a bounded/read-only SQL implementation exists, but the visible UI and its claims must be verified separately.
- `app.py` and `docs/UI_UX.md`: some statements still reflect older data scope. Reconcile them; do not restore deleted SmartTrip/WanderMatch inputs.

## 4. Syllabus and model decision

The supplied unit material covers EDA and data/measurement types; cleaning, deduplication, replacement, binning and missing-data treatment; descriptive statistics, aggregation, pivot/cross-tabulation, correlation and time-series analysis; visualization design and distributions; and Pandas/data wrangling, I/O, indexing, strings, and merging.

The syllabus does **not** require a trained machine-learning predictor. The latest user instruction explicitly asks for a local model in Unit 5, so the plan allows an **Ollama-only local language-model assistant** to interpret a student’s analysis request and recommend a safe operation/chart. It is not a model trained on the Karnataka data and is not a tourism forecast.

Forecast only if a valid time field, enough periods, and a defensible target exist. Evaluate simple statistical baselines chronologically, reporting units, horizon, sample count and MAE. If the source cannot support it, explain why and use a clearly labeled teaching fixture for the method. Do not add a trained ML model merely to claim the project has one. Correlation is not causation. Bayesian intervals and MLE are statistical methods, not machine-learning models.

Check provenance before describing Karnataka rows as observed traveler behavior. Keep measured, curated, estimated, synthetic, and unknown values distinct. Do not claim actual tourist demand, live prices, statewide coverage, or verified venue status without evidence.

## 5. Worktree and audit limits

At audit time the `Karnataka` branch had substantial pre-existing modified, deleted, and untracked files, including app/data modules, model artifacts, tests, deleted legacy CSVs, and the five untracked syllabus PDFs. Preserve them. No branch switch, reset, clean, stash, or GitHub push is authorized.

No application code or tests were changed or run for this audit. The browser check covered the desktop route flow and visible results; it did not complete mobile, accessibility, or control-by-control verification. The playbook makes those required acceptance checks.

## 6. Recommended execution order

1. Stabilize the app shell, navigation, sidebar collapse, and responsive layout.
2. Reconcile visual design and concise content across all routes; add Settings.
3. Make the dataset viewer a truthful, teacher-presentable Unit 1 experience.
4. Build Unit 2 transformations against derived copies.
5. Build Unit 3 statistics, grouping, pivots, correlation, and defensible time-series baselines.
6. Build Unit 4 chart selection and distribution/association/uncertainty demonstrations.
7. Rework Unit 5 into a safe Pandas workbench with local-model chat directly below the editor.
8. Integrate, reconcile docs/counts, and complete desktop/mobile/accessibility/browser regression.

