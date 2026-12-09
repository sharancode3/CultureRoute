# CultureRoute Karnataka — Sequential Repair and Completion Prompts

**Purpose:** Copy-ready instructions for a coding agent to repair and finish the current Karnataka-only application using the five supplied DEV Unit PDFs and live implementation as evidence.

**Target checkout:** `C:/SHARAN PROJECTS/Dev AAT/CultureRoute`  
**Current browser route:** `http://localhost:8501/?view=overview`  
**Source PDFs:** [Unit 1](../syllabus/DEV_Unit_1.pdf) · [Unit 2](../syllabus/DEV_Unit_2.pdf) · [Unit 3/TSA](../syllabus/DEV_Unit_3_TSA.pdf) · [Unit 4](../syllabus/DEV_Unit_4_Visualization.pdf) · [Unit 5](../syllabus/DEV_Unit_5.pdf)  
**Audit evidence:** [Karnataka Browser Audit](../reviews/Karnataka_Browser_Audit.md)

---

## A. Master prompt — paste this before starting

```text
You are taking over the existing CultureRoute repository at:
C:/SHARAN PROJECTS/Dev AAT/CultureRoute

Finish the eight implementation stages in this playbook sequentially. Do not stop after a stage merely to report progress. Complete Stage 1, verify its acceptance checks, fix failures, and immediately begin Stage 2. Continue through Stage 8. Stop only after Stage 8 passes, or a genuine external blocker prevents meaningful progress. This master instruction authorizes the entire sequence; do not ask the user to approve each stage.

CURRENT PROJECT TRUTH
- The live application on localhost:8501 is the Karnataka-specific build.
- The active source inventory is karnataka_data/: 12 CSV files and 1 JSON file; the UI reports 4 indexed cities, 60 attractions, and 1,770 total rows across all tables.
- Tables have different grains. Never use total rows as attraction count.
- Do not restore SmartTrip/WanderMatch data or old 45-city claims. Check current code and files first. Legacy modules/docs may mention them; treat those as stale unless current app wiring proves otherwise.
- Keep Karnataka traveler workflows separate from DEV learning workflows, while using only the active approved Karnataka source files for dataset-backed analysis.
- The five PDFs in docs/syllabus/ are the authoritative DEV course references. Read them before designing features. Map every visible concept to a screen, source field, operation, and output. A static paragraph does not demonstrate a concept.

USER-APPROVED PRODUCT CHANGE
An earlier handoff prohibited AI/ML. The latest user instruction explicitly asks for a local-model chat assistant in Unit 5. Treat this as a narrow update: allow an Ollama language model running locally only to interpret a request and recommend a safe analysis/visualization plan. Do not add a cloud model, train an ML model on tourism data, or describe the assistant as a forecast model. Include statistical forecasting only when time-series quality and sample length justify it.

PRESERVE THE CURRENT WORK
1. Read repository instructions/docs, then inspect git status, diffs, untracked files, and route wiring.
2. This checkout already contains substantial modified/deleted/untracked work. Assume it is intentional. Do not reset, clean, switch branches, stash, delete, overwrite, or restore user files. Do not remove a legacy file merely because it looks stale.
3. Do not push to GitHub. Do not change remotes, publish, deploy, or create a public release. Do not commit unless the user separately requests it.
4. Edit only necessary files. Track pre-existing changes separately from your own.
5. Inspect docs/UI_UX.md, docs/uiux_design_reference.md, site assets, and the supplied demo recording if present. Compare actual visual details; do not guess. Reconcile stale design notes with the approved reference and this playbook.

STARTUP AND BASELINE
- Work in the checkout above. Read README, AGENTS.md if present, requirements, app entry, route map, loaders, views, and all five PDFs.
- If port 8501 already serves this checkout, reuse it. Do not start a duplicate Streamlit process. If it is not running, follow repository setup and start:
  python -m streamlit run app.py --server.address localhost --server.port 8501
- Confirm the browser shows the current Karnataka build before edits.
- Record baseline behavior for Overview, Discover, Planner, Compare, Datasets, DEV Analytics, DEV Lab, Information, and the new Settings route.
- Reproduce documented source-audit and test commands before claiming they work. Run relevant tests and browser verification during implementation; report failures honestly.
- Derive counts from source files. Keep raw files immutable; transformations use derived copies.

DESIGN AND INTERACTION RULES
- Use the approved CultureRoute reference: warm paper canvas, charcoal text, oxblood accent, sketch blue, restrained note-yellow, editorial display heading, readable sans-serif for tables/forms. Confirm actual fonts/colors from local reference before changing.
- No emojis. Use one coherent set of clean accessible SVG icons with consistent strokes, sizes, and alignment. Decorative SVGs are restrained and never replace labels.
- Remove unwanted dotted/background speckles. No noisy textures, random gradients, emoji icons, or clutter SVGs.
- Fix spacing with shared tokens and responsive layout primitives, not unrelated one-off pixel nudges. Keep headers, grids, tables, and charts stable across Streamlit reruns.
- Desktop expanded sidebar shows labels; collapsed sidebar remains a narrow persistent icon rail with tooltips and active marker. It must not vanish into a lone floating button. Mobile uses an accessible drawer and persistent toggle.
- Keep URL, session state, active navigation, and rendered view synchronized through reruns, refresh, browser history, and collapse/expand.
- Use restrained 120–220 ms opacity/transform transitions for feedback only. No scroll-jacking, auto-advancing content, or forced page repositioning. Honor prefers-reduced-motion.
- Reduce repeated explanatory paragraphs. Show data, tables, charts, and task controls first; put formulas/method in compact disclosures.

DATA AND ANALYSIS RULES
- karnataka_data/ is the only active dataset unless current repository evidence and explicit user direction say otherwise. No scraping, API fetching, random extra dataset, hidden sample rows, or unannounced synthetic data.
- State provenance, file, table grain, source date if known, filters, missingness, denominator, units, and whether values are measured, curated, derived, estimated, synthetic, or unknown.
- Do not show local absolute paths in UI.
- Raw files are read-only. Every transform runs on an isolated derived copy and records before/after counts, nulls, and reproducible operation.
- Apply syllabus concepts only when the source supports them. Mark unsupported concepts honestly. A teaching fixture is allowed only if visibly labeled and never presented as Karnataka evidence.
- Correlation is not causation. IDs are labels, not measurements. Structured rows with free text do not make the entire file unstructured.
- Intervals/imputations state assumptions, sample size and method. Estimates are never shown as observed values.
- Forecast only from a valid ordered series with defensible target and enough history. Compare simple baselines chronologically and report units, horizon, cutoff, sample count, and MAE. No tourism-demand claims without valid provenance.
- The local Ollama assistant interprets a request; it is not a predictive model and must not claim to have learned from the dataset or send data to hosted APIs.

CRITICAL DEV LAB SAFETY
The current dev_lab_view.py runs editor/model-generated Python with unrestricted exec and normal built-ins. Do not call that sandboxed, safe, or read-only. Before retaining runnable code, replace it with either:
(a) a genuinely isolated environment with no filesystem/process/network access and CPU/memory/time/output limits; or
(b) a small allowlisted operation language parsed/interpreted by trusted functions, while showing equivalent Pandas code as an educational preview.
Never run raw model-generated Python via unrestricted exec/eval. Validate allowed operations, columns, joins/cardinality, bins, output sizes, and runtime. Verify bounded read-only SQL and its visible UI claims. Check file access/writes, imports, subprocess, sockets/network, and long-running expressions.

STAGE LOOP — DO NOT STOP BETWEEN STAGES
For each stage:
1. Read its whole prompt and relevant specs.
2. Implement the smallest coherent change that achieves the goal.
3. Run relevant tests and open the live browser route. Check logs, empty/error states, and a successful result.
4. Compare each acceptance item with evidence. Fix and repeat until it passes.
5. Record evidence, then immediately start the next numbered stage. Do not wait for approval or end the run after one stage.
6. If Ollama is unavailable, complete independent work using a clearly labeled deterministic fallback; do not fake a live model response.
7. If credentials, destructive action, external publication, or a truly uninferable decision is required, do not perform it. Finish unaffected work and report the blocker.
8. Stop only after Stage 8 acceptance. Return stages completed, files changed, commands/tests/routes and results, verified source counts, local-model availability, remaining limits, and confirmation nothing was pushed/deployed.

Do not claim “perfect” or “production ready.” Report verified behavior and limits precisely.
```

---

## B. Eight sequential stage prompts

### Stage 1 — Stable application shell, sidebar, and responsive behavior

```text
GOAL
Repair the app shell so navigation, sidebar state, page frame, and responsive behavior remain stable during Streamlit reruns.

START WITH
Inspect cultureroute/ui_components.py, route handling in app.py, CSS, the UI reference, and the running browser. Reproduce collapse → navigate → expand → refresh → browser back/forward. Record route, active item, width, and scroll behavior.

IMPLEMENT
1. Provide two desktop sidebar modes: expanded labels, and a persistent collapsed icon rail with one consistent SVG per route, tooltip/accessibility name, active-route marker, and usable expand control.
2. On mobile, use an accessible drawer with persistent toggle, Escape support, sensible focus handling, and no horizontal overflow.
3. Use one route-state source of truth. URL view parameter, session, active item, and rendered page agree after clicks, reruns, direct links, refresh, and browser history.
4. Keep page width/grid stable. Fix chart sizing after tab switches without delayed hacks that move content after load.
5. Consolidate canvas/ink/accent/line/card/spacing/type/focus/transition tokens, matching the checked reference.
6. No emoji, random icon pack, unwanted dot pattern, noisy SVG, or ornamental clutter.
7. Provide visible keyboard focus and reduced-motion behavior. Motion is optional feedback only.
8. Keep all current destinations working and reserve a Settings route without breaking direct links.

ACCEPTANCE
- Collapsed desktop sidebar remains an icon rail on every screen; never only a floating arrow.
- Route, active item, and page agree after navigation/refresh/back/forward.
- Sidebar state does not unexpectedly reset on ordinary reruns.
- Desktop/tablet/mobile show no overflow, clipping, overlap, or collapsed charts.
- Keyboard navigation and focus work; reduced motion suppresses nonessential animation.
- Capture screenshots at representative widths. Run relevant tests and repeat browser checks until all pass.
```

### Stage 2 — Consistent UI/UX across screens, concise content, and Settings

```text
GOAL
Apply the verified visual language to every route and clarify the traveler workflow and DEV workflow without walls of prose.

SCREENS
Overview, Discover, Planner, Compare, Datasets, DEV Analytics, DEV Lab, Information, and new Settings.

IMPLEMENT
1. Compare current app to the actual supplied recording/site and reconciled design docs. Preserve paper/charcoal/oxblood/sketch-blue identity and approved fonts; do not redesign by guess.
2. Remove stale SmartTrip/WanderMatch and 45-city statements from active Karnataka screens. Update active docs; preserve archive/source files.
3. Fix Overview category cards: derive aggregates from Karnataka data or remove them. Counts above the total of 60 attractions cannot be shown as current Karnataka results.
4. Make hierarchy task-first: traveler path Discover → Planner → Compare; evaluator path Dataset Viewer → Unit 1–4 Analytics → Unit 5 DEV Lab. Use short headings and compact formula/help disclosures.
5. Discover keeps filters/results together and distinguishes zero matches, unknown fee/access/hours, missing route leg, and supported leg. No statewide/full-city implication from partial rows.
6. Planner/Compare use the same frozen input snapshot, stale-result notice after edits, clear direction/mode, visit time, known/unknown cost, and infeasibility. Replace stale default date; label any fixed fixture.
7. Add a simple Settings page for local preferences only: theme if supported, reduced motion, sidebar preference, table density, chart default, reset-to-default. No account or secrets.
8. Keep Information as a concise current scope/source/method guide; link to detailed unit formulas rather than repeat everywhere.
9. Consistent loading/empty/error/success states. Respect reduced motion.
10. Never present estimates, synthetic examples, model output, or curated claims as verified evidence.

ACCEPTANCE
- Nine routes share coherent spacing, type, cards, forms, tables, chart frames, focus, and responsive rules.
- Overview counts reconcile to current tables. No old cross-project totals remain.
- Discover → Planner → Compare works without silently reusing stale results.
- Settings preferences/reset work. Information matches current route behavior.
- Content is data-first; test empty/error states and route transitions in browser.
```

### Stage 3 — Dataset Viewer and Unit 1 EDA

```text
GOAL
Make the Dataset area a teacher-presentable viewer for the 13 Karnataka files and demonstrate Unit 1 using actual source rows.

UNIT 1
EDA steps; discrete/continuous numerical and categorical data; nominal/ordinal/interval/ratio scales; EDA vs confirmatory/classical/Bayesian analysis; software tools for EDA.

IMPLEMENT
1. Recompute inventory from files: 12 CSV, 1 JSON, 4 indexed cities, 60 attractions, total rows by distinct table grain. No duplicated hard-coded totals.
2. Build selector/catalog; per file show safe name, format, grain, count, columns/JSON keys, dtype, provenance, missingness, duplicates, and paginated/filterable sample table.
3. Parse JSON faithfully and show nested shape plus normalized preview when useful. Explain the transformation.
4. Remove absolute local paths; raw sources remain read-only.
5. Create semantic field dictionary: meaning, grain, dtype, discrete/continuous/categorical, scale and rationale, units, identifier/date/geographic cautions. Do not classify by dtype alone.
6. Provide guided EDA: shape/schema → missingness/duplicates → univariate summaries → comparisons → anomalies → concise findings; show actual tables/plots and denominators.
7. Separate exploration from later hypothesis testing; don't label exploration as confirmation.
8. Compare classical and Bayesian interval only for a defensible proportion/count. State frame, method, assumptions, prior, n, and interpretation; no population-representativeness claim.
9. Chart/table views share the same filters and selection. Export derived output with provenance.
10. Handle parse errors, missing file, and zero rows.

ACCEPTANCE
- Counts are derived and reconcile across Overview, Datasets, Information.
- Every source file can be inspected; JSON structure is not misrepresented.
- Unit 1 concepts operate on real rows and fields, not static-only text.
- Raw data stays unchanged and exports are clearly derived.
```

### Stage 4 — Unit 2 transformation and missing-data lab

```text
GOAL
Build a visible, reversible Unit 2 workflow on derived copies of Karnataka tables.

UNIT 2
Deduplication, replacement, discretization/binning, missing data, traditional handling, Maximum Likelihood Estimation.

IMPLEMENT
1. Start from a selected raw table and create a fresh derived copy. Show source/working status and transform history.
2. Dedup: exact and selected-key options, duplicate count, keep rule, before/after rows. Never guess keys silently.
3. Replacement: mapping, affected cell count, missing-value semantics. Never turn unknown fee into zero.
4. Missing audit: per-column null count/percent and affected rows; distinguish unknown/not recorded/not applicable if evidence supports it.
5. Compare deletion, mean, median, and MLE only if variable and assumptions support them. Mark imputations and preserve raw values.
6. For error estimates, mask observed values reproducibly; report seed, mask size, metric, and method. Never claim accuracy against unknown ground truth.
7. Binning: fixed domain bins and quantile bins, edges, count, closure/order, ties/constant-value behavior; show counts and a graph/table.
8. Join/concat only actual compatible tables and valid keys. Show key uniqueness, unmatched rows, expected cardinality, before/after counts, new nulls, preview. Warn/block unexpected many-to-many row multiplication.
9. Show readable operation and equivalent Pandas syntax; provide undo/reset and derived-only export.
10. Ensure controls/results match selected table and filters.

ACCEPTANCE
- Counts, nulls, and trace match actual operations; reset restores exact raw selection.
- MLE disabled with explanation when assumptions/data fail.
- Unknowns remain unknown; estimates stay marked.
- Join behavior/cardinality is correct, with tests for duplicate/null/tied/empty/invalid/many-to-many cases.
```

### Stage 5 — Unit 3 statistics, aggregation, correlation, and TSA

```text
GOAL
Build Unit 3 on current source tables with interpretable statistics and no causal or unsupported predictions.

UNIT 3
Central tendency/dispersion; groupby/aggregation; pivot/cross-tabulation; correlation and analysis types; univariate/bivariate/multivariate; time-series foundations, indexing, visualization, grouping and resampling.

IMPLEMENT
1. Separate views for univariate, bivariate, multivariate, group/pivot, correlation, TSA. Show table, columns, filters, n, units, formula, output.
2. Compute mean/median/mode only where meaningful; range, variance/std, IQR, quantiles. Describe skew/outliers without silent deletion.
3. Groupby/pivot/crosstab show sizes, missing groups, totals, and exact denominator.
4. Correlation: Pearson/Spearman chosen with rationale; pair count/missing policy; plot association; state correlation is not causation. Never use IDs or arbitrary category codes as measurements.
5. Simpson’s paradox only if an actual reversal appears; otherwise use an explicitly labeled teaching fixture, never claim it as a Karnataka finding.
6. TSA first audits timestamps, history length, frequency, gaps, timezone, and target. Show parsed index and aggregate rule. Do not resample indiscriminately.
7. Forecast only with adequate ordered history and a defensible target. Compare last-value, seasonal-naive or moving-average on chronological holdout. Report horizon/cutoff/n/units/MAE. Disable with explanation if too sparse.
8. Remove/demote OLS/logistic/K-means unless spec and data justify them; if retained, label optional enrichment and disclose assumptions/evaluation.
9. Chart/table/how-calculated preserve the same filters.

ACCEPTANCE
- Results reproduce from current rows and filters.
- No identifiers misused, denominator hidden, or causality implied.
- Forecasts pass chronological evaluation or explain why unavailable.
- Unit 3 reads as a distinct learning unit.
```

### Stage 6 — Unit 4 visualization gallery and chart-selection rules

```text
GOAL
Make each chart answer a question and match variable type, scale, sample size, and uncertainty.

UNIT 4
Aesthetics/scales/coordinates; visualization directory; amounts/distributions; histogram/density; multiple distributions; ECDF/Q–Q; quantitative associations; uncertainty; proportions.

IMPLEMENT
1. Create a question-first gallery with a visible reason for the chosen chart.
2. Implement:
   - category counts/proportions: sorted bars with numerator/denominator;
   - numeric distribution: histogram plus density, adjustable bins/bandwidth;
   - several numeric distributions: aligned small multiples/box/violin/ECDF on comparable scales;
   - ECDF and Q–Q only for valid numeric samples, with reference and limits;
   - two quantitative fields: scatter with units and no causal claim;
   - ordered time: chronological line only with valid time;
   - uncertainty: method, level, n and source beside interval view;
   - proportions: 100% stacked/dot view with explicit denominator.
3. Expose x/y, color/group, size only when meaningful, units, scale, order, transforms, clipping and coordinate choice.
4. Accessible palette; never rely only on red/green. Include table and text equivalent.
5. Filters/bin/KDE/grouping share state across chart/table/how-calculated.
6. Avoid misleading axes, chart junk, unsupported maps, lines for unordered categories. Stable Plotly dimensions across reruns.
7. Show raw counts beside proportions/uncertainty. Explain invalid choices instead of rendering broken charts.

ACCEPTANCE
- Every plot has data preview and calculation/selection explanation.
- Deterministic chart guide with student override.
- Units, n, filters, denominator, uncertainty visible.
- Stable responsive dimensions.
- Each syllabus method has working output or explicit data limitation.
```

### Stage 7 — Unit 5 DEV Lab, safe editor, and local chat below editor

```text
GOAL
Make DEV Lab a practical Pandas classroom. Student selects a Karnataka table, writes or asks for analysis, and sees code/output. The chat box must appear immediately below the code editor.

UNIT 5
Arrays/vectorization; Series/DataFrame; descriptive functions; text/CSV/JSON/binary; reading/writing; web/API/database concepts; cleaning; missing values; strings; hierarchical indexing; combining/merging; reshaping/pivot.

LAYOUT
- Dataset/table selector and schema.
- Editor, Run and Reset.
- Immediately below editor: local assistant input, Send/Stop/Clear, model/runtime status.
- Below that: output console with status, time, stdout, resulting table/chart, and calculation details.
- Keep reference lessons compact beside/under the workflow, not as an isolated unreachable path.

IMPLEMENT
1. Select any current file; disclose CSV versus nested JSON, source, rows and columns.
2. Provide bounded runnable lessons for Series/DataFrame, vectorized operations, describe, filters/sort, groupby, MultiIndex, .str/regex, missing values, concat/merge, reshape/pivot, supported format round trips. Use selected source or clearly labeled in-memory fixture.
3. Use Ollama on loopback only. Show reachability, installed model, fallback status/reason. No hosted model/API; never pretend fallback is an LLM.
4. Assistant uses Unit 1–4 rules and a closed catalog of safe operations/charts. It inspects schema, asks when columns/units are ambiguous, returns validated plan, chart choice/rationale, and equivalent Pandas preview, then uses trusted functions or real isolation.
5. Example “compare entry cost across cities”: use an actual numeric field, report n/missingness, choose appropriate group and chart, preserve unknown fees.
6. Keep history tied to selected dataset; changing dataset clearly invalidates or recomputes old results.
7. Validate structured JSON/DSL, fields, operation names, bins, keys/cardinality, query limits, chart encodings and output size. Invalid model response never executes.
8. Keep bounded read-only SQL only if genuinely exposed: allowed views; deny writes/DDL/extension/attach; row/time limits; show query/count. Correct docs if absent.
9. Web/API/scraping and binary-format topics not supported by source are local marked demonstrations. No external fetch in data pipeline.
10. Handle offline, timeout, invalid question, empty result, chart error, reset, reduced motion and keyboard access.

ACCEPTANCE
- Chat input is directly below editor.
- Request yields visible table/chart plus reproducible plan/code preview.
- Runtime/fallback truthful; no source data leaves device.
- Model output cannot read/write files, import modules, run subprocess/network, or hang.
- Result trace connects source → filters → plan → output.
- Unsupported syllabus concepts are marked concept-only.
```

### Stage 8 — End-to-end integration and final acceptance

```text
GOAL
Verify the app from source file to classroom result and fix the defects found. Do not stop at reporting a checklist.

IMPLEMENT/VERIFY
1. Run documented source audit and tests; rerun failures after fixes and report them honestly.
2. Reconcile counts/grains across every screen.
3. Trace a real analysis: select source → inspect Unit 1 types → perform Unit 2 transform if requested → Unit 3 summary → Unit 4 chart → reproduce in safe Unit 5 → export.
4. Exercise traveler flow: Overview → Discover → Planner → Compare; change one input, confirm stale warning, recalculate.
5. Exercise every unit, chart/table switch, filter, missing/empty/error state, malformed input and reset.
6. Exercise sidebar expand/collapse, direct route, refresh, back/forward, Settings change/reset, keyboard-only, Escape, reduced motion.
7. Inspect desktop/tablet/mobile for clipping, scroll, stable charts, focus, contrast, readable tables and loading states.
8. Test Ollama online/offline; if unavailable, verify offline path without pretending the model ran.
9. Verify raw files remain unchanged, exports are derived, provenance/unknowns preserved.
10. Update current README/docs with Karnataka scope, commands, unit map, local model prerequisites, execution safety, data inventory and limitations. Mark older scope docs historical; do not delete them.
11. Check no emoji, dot texture, stale counts, repeated copy, broken SVG, or unsupported claims.
12. Review final diff; preserve pre-existing local changes. No commit, push, publish, or deploy.

ACCEPTANCE
- Eight current routes plus Settings work and look coherent.
- Counts match source evidence.
- Every unit has working data-backed output or a clear limitation.
- Student can follow the path from raw data through transform, analysis, visual, and safe code reproduction.
- Sidebar/responsive/accessibility/loading/error states pass.
- Commands, tests, browser paths and results are recorded precisely.
- No changes were pushed or deployed. Stop only now.
```

---

## C. Loop and handoff rule

1. Paste the Master prompt once.
2. Execute Stage 1 through Stage 8 in order. Do not stop after a stage to request permission.
3. Loop inside each stage: implement → test → inspect in browser → compare with acceptance → fix → repeat.
4. Once a stage passes, record evidence and immediately start the next prompt.
5. If Ollama is unavailable, finish the verified offline experience and continue independent stages.
6. Stop only when Stage 8 passes; report exact files, evidence, limitations, and that nothing was pushed or deployed.

