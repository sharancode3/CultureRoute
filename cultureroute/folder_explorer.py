"""Folder & File Data Explorer for CultureRoute (Karnataka & custom local datasets).

Allows users to select a workspace data folder (such as karnataka_data/ or data/)
or upload a file, filter/query rows and columns, run descriptive stats
and groupby aggregations, visualize results interactively, and export safe CSV/Parquet.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
import pandas as pd
import plotly.express as px
import streamlit as st

from cultureroute.dev_lab import export_dataframe_to_csv, export_dataframe_to_parquet
from cultureroute.ui_components import apply_editorial_chart_theme

ROOT_DIR = Path(__file__).resolve().parent.parent
SUPPORTED_EXTENSIONS = {".csv", ".json", ".geojson", ".parquet"}
PREFERRED_FOLDERS = ["karnataka_data", "data"]
EXCLUDED_DIRS = {".git", "__pycache__", ".pytest_cache", ".venv", "venv", "tests", "site", "scripts", "docs", "cultureroute", "images", "models", "eda_plots"}

EDITORIAL_PALETTE = [
    "#982b32", "#365376", "#b79d5b", "#733339",
    "#4f637b", "#8b7e66", "#2e5d4b", "#6c4675",
]


def discover_workspace_data_folders(root_dir: Path = ROOT_DIR) -> List[str]:
    """Return relative folder names inside root_dir containing supported data files."""
    root_resolved = root_dir.resolve()
    found: List[str] = []

    for pref in PREFERRED_FOLDERS:
        candidate = root_resolved / pref
        if candidate.is_dir() and list_supported_files(candidate):
            found.append(pref)

    for child in sorted(root_resolved.iterdir(), key=lambda p: p.name.lower()):
        if not child.is_dir():
            continue
        if child.name in EXCLUDED_DIRS or child.name.startswith(".") or child.name in found:
            continue
        if list_supported_files(child):
            found.append(child.name)

    return found


def resolve_safe_folder(folder_input: str, root_dir: Path = ROOT_DIR) -> Optional[Path]:
    """Resolve a folder path safely within root_dir, blocking traversal outside workspace."""
    cleaned = str(folder_input or "").strip()
    if not cleaned:
        return None

    root_resolved = root_dir.resolve()
    candidate = Path(cleaned)
    resolved = candidate.resolve() if candidate.is_absolute() else (root_resolved / candidate).resolve()

    if not resolved.is_relative_to(root_resolved):
        return None
    if not resolved.is_dir():
        return None
    return resolved


def list_supported_files(folder_path: Path) -> List[Path]:
    """List supported data files (.csv, .json, .geojson, .parquet) in folder_path."""
    if not folder_path.is_dir():
        return []
    return sorted(
        [p for p in folder_path.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS],
        key=lambda p: p.name.lower(),
    )


def _flatten_json_records(raw_data: Any) -> pd.DataFrame:
    """Convert JSON objects (lists, dicts, or GeoJSON FeatureCollections) into a DataFrame."""
    if isinstance(raw_data, dict):
        if raw_data.get("type") == "FeatureCollection" and isinstance(raw_data.get("features"), list):
            rows = []
            for feat in raw_data["features"]:
                props = dict(feat.get("properties") or {})
                geom = feat.get("geometry") or {}
                props["geometry_type"] = geom.get("type")
                rows.append(props)
            return pd.DataFrame(rows)
        for key in ("records", "data", "results", "items", "datasets"):
            if isinstance(raw_data.get(key), list):
                return pd.json_normalize(raw_data[key])
        return pd.json_normalize(raw_data)

    if isinstance(raw_data, list):
        if not raw_data:
            return pd.DataFrame()
        # Handle Wikidata SPARQL JSON binding shape if present
        if isinstance(raw_data[0], dict) and "itemLabel" in raw_data[0] and isinstance(raw_data[0]["itemLabel"], dict):
            normalized = []
            for row in raw_data:
                flat = {
                    k: (v.get("value") if isinstance(v, dict) and "value" in v else v)
                    for k, v in row.items()
                }
                normalized.append(flat)
            return pd.DataFrame(normalized)
        return pd.json_normalize(raw_data)

    return pd.DataFrame({"value": [raw_data]})


def load_file_as_dataframe(file_path: Path) -> pd.DataFrame:
    """Load a supported local file (.csv, .json, .geojson, .parquet) into a DataFrame."""
    ext = file_path.suffix.lower()
    if ext == ".csv":
        return pd.read_csv(file_path)
    if ext == ".parquet":
        return pd.read_parquet(file_path)
    if ext in (".json", ".geojson"):
        raw = json.loads(file_path.read_text(encoding="utf-8"))
        return _flatten_json_records(raw)
    raise ValueError(f"Unsupported file extension: {ext}")


def load_uploaded_file_as_dataframe(uploaded_file: Any) -> pd.DataFrame:
    """Load an uploaded Streamlit file object into a DataFrame."""
    name = str(getattr(uploaded_file, "name", "")).lower()
    if name.endswith(".csv"):
        return pd.read_csv(uploaded_file)
    if name.endswith(".parquet"):
        return pd.read_parquet(uploaded_file)
    if name.endswith(".json") or name.endswith(".geojson"):
        raw = json.loads(uploaded_file.getvalue().decode("utf-8"))
        return _flatten_json_records(raw)
    raise ValueError(f"Unsupported uploaded file type: {name}")


def filter_dataframe(
    df: pd.DataFrame,
    search_text: str = "",
    categorical_filters: Optional[Dict[str, Sequence[Any]]] = None,
    numeric_filters: Optional[Dict[str, tuple[float, float]]] = None,
    selected_columns: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Filter a DataFrame by keyword, categorical selections, numeric ranges, and columns."""
    out = df.copy()

    if categorical_filters:
        for col, allowed in categorical_filters.items():
            if col in out.columns and allowed:
                out = out[out[col].astype(str).isin([str(v) for v in allowed])]

    if numeric_filters:
        for col, (lo, hi) in numeric_filters.items():
            if col in out.columns:
                num_s = pd.to_numeric(out[col], errors="coerce")
                out = out[num_s.between(lo, hi, inclusive="both")]

    kw = str(search_text or "").strip().lower()
    if kw:
        mask = out.astype(str).apply(lambda s: s.str.lower().str.contains(kw, regex=False, na=False)).any(axis=1)
        out = out[mask]

    if selected_columns:
        valid_cols = [c for c in selected_columns if c in out.columns]
        if valid_cols:
            out = out[valid_cols]

    return out.reset_index(drop=True)


def aggregate_dataframe(df: pd.DataFrame, group_col: str, metric_col: str, agg_func: str) -> pd.DataFrame:
    """Run a clean groupby aggregation on df."""
    if group_col not in df.columns or metric_col not in df.columns:
        return pd.DataFrame()
    valid_funcs = {"count", "mean", "median", "sum", "min", "max"}
    fn = agg_func if agg_func in valid_funcs else "count"

    work = df.copy()
    if fn != "count":
        work[metric_col] = pd.to_numeric(work[metric_col], errors="coerce")
        work = work.dropna(subset=[metric_col])

    if work.empty:
        return pd.DataFrame(columns=[group_col, f"{metric_col}_{fn}"])

    grouped = work.groupby(group_col, dropna=False)[metric_col].agg(fn).reset_index()
    grouped = grouped.rename(columns={metric_col: f"{metric_col}_{fn}"})
    grouped = grouped.sort_values(by=f"{metric_col}_{fn}", ascending=False).reset_index(drop=True)
    return grouped


@st.cache_data(ttl=600)
def _cached_load_local_file(path_str: str, mtime_ns: int) -> pd.DataFrame:
    """Cache local file reads keyed by path and modification timestamp."""
    _ = mtime_ns
    return load_file_as_dataframe(Path(path_str))


def render_folder_explorer(
    preselected_folder: Optional[str] = None,
    preselected_upload: bool = False,
) -> None:
    """Render the Folder & File Explorer UI inside the Datasets screen."""
    st.markdown("""
    <div style="background: #ffffff; border: 1.5px solid #b6afa3; border-left: 5px solid #982b32; padding: 16px 20px; margin: 10px 0 16px;">
        <div style="font-family: Georgia, serif; font-size: 1.12rem; font-weight: bold; color: #292925;">
            Local Folder &amp; File Explorer (Karnataka &amp; Custom Datasets)
        </div>
        <div style="font-size: 0.84rem; color: #5c5852; margin-top: 4px; line-height: 1.5;">
            Choose a workspace folder (e.g. <code>karnataka_data</code>, <code>data_csv</code>, or <code>data</code>) or upload your own file,
            filter rows and columns, inspect descriptive statistics &amp; groupby tables, and plot interactive charts.
        </div>
    </div>
    """, unsafe_allow_html=True)

    folders = discover_workspace_data_folders()
    folder_options = folders + ["Custom workspace subfolder..."]

    if preselected_upload:
        st.session_state["fe_input_source_mode"] = "Upload File (CSV / JSON / Parquet)"
    elif preselected_folder:
        st.session_state["fe_input_source_mode"] = "Browse Workspace Folder"
        if preselected_folder in folders:
            st.session_state["fe_folder_select"] = preselected_folder

    src_mode = st.radio(
        "File Input Source",
        ["Browse Workspace Folder", "Upload File (CSV / JSON / Parquet)"],
        horizontal=True,
        key="fe_input_source_mode",
    )

    raw_df: Optional[pd.DataFrame] = None
    active_source_label = ""
    active_rel_path = ""

    if src_mode == "Browse Workspace Folder":
        fc1, fc2 = st.columns([1.2, 1.8])
        with fc1:
            default_folder_idx = (
                folder_options.index(preselected_folder)
                if preselected_folder and preselected_folder in folder_options
                else 0
            )
            selected_folder_opt = st.selectbox(
                "1. Choose Data Folder",
                folder_options,
                index=default_folder_idx,
                key="fe_folder_select",
            )
            if selected_folder_opt == "Custom workspace subfolder...":
                custom_folder = st.text_input(
                    "Enter workspace subfolder path",
                    value="karnataka_data",
                    key="fe_custom_folder_input",
                )
                resolved_folder = resolve_safe_folder(custom_folder)
                if resolved_folder is None:
                    st.error("Folder not found inside the CultureRoute workspace.")
                    return
            else:
                resolved_folder = resolve_safe_folder(selected_folder_opt)

        if resolved_folder is None:
            st.warning("Select a valid workspace folder.")
            return

        files = list_supported_files(resolved_folder)
        if not files:
            st.warning(f"No supported `.csv`, `.json`, `.geojson`, or `.parquet` files found in `{resolved_folder.name}/`.")
            return

        with fc2:
            file_labels = [f"{p.name} ({p.stat().st_size / 1024:.1f} KB)" for p in files]
            default_file_idx = next(
                (i for i, p in enumerate(files) if "attractions" in p.name.lower()),
                0,
            )
            picked_idx = st.selectbox(
                "2. Choose File to Analyze",
                range(len(files)),
                index=default_file_idx,
                format_func=lambda i: file_labels[i],
                key="fe_file_select",
            )
            chosen_file = files[picked_idx]

        raw_df = _cached_load_local_file(str(chosen_file), chosen_file.stat().st_mtime_ns)
        active_source_label = f"{resolved_folder.relative_to(ROOT_DIR)}/{chosen_file.name}"
        active_rel_path = active_source_label.replace("\\", "/")
    else:
        uploaded = st.file_uploader(
            "Upload CSV, JSON, GeoJSON, or Parquet file",
            type=["csv", "json", "geojson", "parquet"],
            key="fe_file_uploader",
        )
        if uploaded is None:
            st.info("Upload a dataset file above to inspect, filter, aggregate, and visualize it.")
            return
        raw_df = load_uploaded_file_as_dataframe(uploaded)
        active_source_label = uploaded.name
        active_rel_path = uploaded.name

    if raw_df is None or raw_df.empty:
        st.warning(f"`{active_source_label}` loaded with 0 rows.")
        return

    # --------------------------------------------------------------------------
    # FILTER & RETRIEVE CONTROLS
    # --------------------------------------------------------------------------
    st.markdown(f"### Query & Filter: `{active_source_label}`")

    all_cols = list(raw_df.columns)
    cat_candidates = [
        c for c in all_cols
        if (raw_df[c].dtype == object or str(raw_df[c].dtype) == "string" or str(raw_df[c].dtype) == "str")
        and 1 < raw_df[c].nunique(dropna=True) <= 50
    ]
    num_candidates = [
        c for c in all_cols
        if pd.api.types.is_numeric_dtype(raw_df[c]) and raw_df[c].notna().any()
    ]

    q1, q2, q3 = st.columns([1.4, 1.3, 1.3])
    with q1:
        search_kw = st.text_input("Search Keyword (any column)", placeholder="e.g. Hampi, heritage, Mysuru...", key="fe_search_kw")

    cat_filters: Dict[str, Sequence[Any]] = {}
    with q2:
        if cat_candidates:
            def_cat_col = next((c for c in ["city_name", "poi_category", "mode", "interaction_type", "state"] if c in cat_candidates), cat_candidates[0])
            filter_cat_col = st.selectbox(
                "Filter Category Column",
                ["(None)"] + cat_candidates,
                index=(["(None)"] + cat_candidates).index(def_cat_col),
                key="fe_cat_col",
            )
            if filter_cat_col != "(None)":
                unique_vals = sorted([str(v) for v in raw_df[filter_cat_col].dropna().unique()])
                picked_vals = st.multiselect(
                    f"Values in `{filter_cat_col}`",
                    unique_vals,
                    default=[],
                    key="fe_cat_vals",
                )
                if picked_vals:
                    cat_filters[filter_cat_col] = picked_vals
        else:
            st.caption("No low-cardinality text columns available for category filtering.")

    num_filters: Dict[str, tuple[float, float]] = {}
    with q3:
        if num_candidates:
            def_num_col = next((c for c in ["entry_cost", "popularity_score", "minutes", "carbon_kg", "expected_footfall"] if c in num_candidates), num_candidates[0])
            filter_num_col = st.selectbox(
                "Numeric Range Column",
                ["(None)"] + num_candidates,
                index=0,
                key="fe_num_col",
            )
            if filter_num_col != "(None)":
                col_min = float(raw_df[filter_num_col].min())
                col_max = float(raw_df[filter_num_col].max())
                if col_min < col_max:
                    rng = st.slider(
                        f"Range for `{filter_num_col}`",
                        min_value=col_min,
                        max_value=col_max,
                        value=(col_min, col_max),
                        key="fe_num_slider",
                    )
                    num_filters[filter_num_col] = rng
        else:
            st.caption("No numeric columns available for range filtering.")

    col_c1, col_c2, col_c3 = st.columns([2.0, 1.2, 0.8])
    with col_c1:
        selected_cols = st.multiselect(
            "Select Columns to Retrieve (leave empty for all)",
            all_cols,
            default=[],
            key="fe_selected_cols",
        )
    with col_c2:
        sort_col = st.selectbox("Sort Results By", ["(Original Order)"] + all_cols, index=0, key="fe_sort_col")
    with col_c3:
        sort_asc = st.checkbox("Ascending", value=True, key="fe_sort_asc")

    filtered_df = filter_dataframe(
        raw_df,
        search_text=search_kw,
        categorical_filters=cat_filters,
        numeric_filters=num_filters,
        selected_columns=selected_cols or None,
    )
    if sort_col != "(Original Order)" and sort_col in filtered_df.columns:
        filtered_df = filtered_df.sort_values(by=sort_col, ascending=sort_asc, na_position="last").reset_index(drop=True)

    # Top KPI strip
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total File Rows", f"{len(raw_df):,}")
    k2.metric("Retrieved Rows", f"{len(filtered_df):,}", f"{(len(filtered_df) / len(raw_df) * 100):.1f}% of file")
    k3.metric("Columns Shown", f"{len(filtered_df.columns)} / {len(raw_df.columns)}")
    k4.metric("Missing Cells (Filtered)", f"{int(filtered_df.isna().sum().sum()):,}")

    # --------------------------------------------------------------------------
    # RESULTS TABS
    # --------------------------------------------------------------------------
    t_res, t_stats, t_viz, t_code = st.tabs([
        f"1. Retrieved Results ({len(filtered_df):,} rows)",
        "2. Descriptive Stats & GroupBy",
        "3. Interactive Charts",
        "4. Reproducible pandas Code",
    ])

    with t_res:
        st.dataframe(filtered_df, use_container_width=True, height=400, hide_index=True)

        dl1, dl2 = st.columns(2)
        base_stem = Path(active_rel_path).stem or "filtered_data"
        with dl1:
            csv_str = export_dataframe_to_csv(filtered_df)
            st.download_button(
                f"Download Retrieved Results (CSV, {len(filtered_df):,} rows)",
                data=csv_str,
                file_name=f"{base_stem}_retrieved.csv",
                mime="text/csv",
                key="fe_dl_csv",
            )
        with dl2:
            pq_bytes = export_dataframe_to_parquet(filtered_df)
            st.download_button(
                f"Download Retrieved Results (Parquet, {len(filtered_df):,} rows)",
                data=pq_bytes,
                file_name=f"{base_stem}_retrieved.parquet",
                mime="application/octet-stream",
                key="fe_dl_parquet",
            )

    with t_stats:
        s1, s2 = st.columns(2)
        with s1:
            st.markdown("**Numeric Summary (`df.describe()`):**")
            num_df = filtered_df.select_dtypes(include="number")
            if not num_df.empty:
                st.dataframe(num_df.describe().T.round(3), use_container_width=True)
            else:
                st.info("No numeric columns in the current selection.")

        with s2:
            st.markdown("**Column Nulls & Uniqueness Profile:**")
            prof_rows = [
                {
                    "Column": col,
                    "Dtype": str(filtered_df[col].dtype),
                    "Non-Null": int(filtered_df[col].notna().sum()),
                    "Nulls": int(filtered_df[col].isna().sum()),
                    "Unique": int(filtered_df[col].nunique(dropna=True)),
                }
                for col in filtered_df.columns
            ]
            st.dataframe(pd.DataFrame(prof_rows), use_container_width=True, hide_index=True)

        st.markdown("---")
        st.markdown("**Split-Apply-Combine (`groupby`) Aggregation:**")
        gb_candidates = list(filtered_df.columns)
        if len(gb_candidates) >= 1 and not filtered_df.empty:
            gc1, gc2, gc3 = st.columns(3)
            with gc1:
                def_grp = next((c for c in ["city_name", "poi_category", "mode", "interaction_type"] if c in gb_candidates), gb_candidates[0])
                gb_col = st.selectbox("Group By", gb_candidates, index=gb_candidates.index(def_grp), key="fe_gb_col")
            with gc2:
                metric_opts = [c for c in filtered_df.columns if pd.api.types.is_numeric_dtype(filtered_df[c])] or gb_candidates
                gb_metric = st.selectbox("Metric Column", metric_opts, index=0, key="fe_gb_metric")
            with gc3:
                gb_func = st.selectbox("Aggregation", ["count", "mean", "median", "sum", "min", "max"], index=0, key="fe_gb_func")

            agg_df = aggregate_dataframe(filtered_df, gb_col, gb_metric, gb_func)
            st.dataframe(agg_df, use_container_width=True, hide_index=True)

    with t_viz:
        if filtered_df.empty:
            st.info("No rows match the current filter to visualize.")
        else:
            viz_cols = list(filtered_df.columns)
            viz_num_cols = [c for c in viz_cols if pd.api.types.is_numeric_dtype(filtered_df[c])]
            vc1, vc2, vc3, vc4 = st.columns(4)
            with vc1:
                chart_type = st.selectbox(
                    "Chart Type",
                    ["Bar Chart (Counts / Mean)", "Scatter Plot", "Histogram", "Box Plot", "Pie / Donut Chart"],
                    index=0,
                    key="fe_chart_type",
                )
            with vc2:
                def_x = next((c for c in ["city_name", "poi_category", "mode", "interaction_type", "popularity_score"] if c in viz_cols), viz_cols[0])
                x_col = st.selectbox("X-Axis / Category", viz_cols, index=viz_cols.index(def_x), key="fe_x_col")
            with vc3:
                y_opts = ["(Row Count)"] + viz_num_cols
                def_y = next((c for c in ["value_score", "entry_cost", "carbon_kg", "minutes"] if c in viz_num_cols), "(Row Count)")
                y_col = st.selectbox("Y-Axis (Numeric)", y_opts, index=y_opts.index(def_y), key="fe_y_col")
            with vc4:
                color_opts = ["(None)"] + [c for c in viz_cols if filtered_df[c].nunique(dropna=True) <= 20]
                def_clr = next((c for c in ["poi_category", "city_name", "mode"] if c in color_opts), "(None)")
                color_col = st.selectbox("Color / Group", color_opts, index=color_opts.index(def_clr), key="fe_color_col")

            clr_arg = None if color_col == "(None)" else color_col
            fig = None

            if chart_type == "Bar Chart (Counts / Mean)":
                if y_col == "(Row Count)":
                    bar_df = filtered_df.groupby(x_col, dropna=False).size().reset_index(name="row_count").sort_values("row_count", ascending=False).head(25)
                    fig = px.bar(bar_df, x=x_col, y="row_count", text="row_count", title=f"Row Count by {x_col}", color_discrete_sequence=EDITORIAL_PALETTE)
                else:
                    group_cols = [x_col] + ([clr_arg] if clr_arg and clr_arg != x_col else [])
                    bar_df = filtered_df.groupby(group_cols, dropna=False)[y_col].mean().reset_index().sort_values(y_col, ascending=False).head(30)
                    fig = px.bar(bar_df, x=x_col, y=y_col, color=clr_arg, barmode="group", title=f"Mean {y_col} by {x_col}", color_discrete_sequence=EDITORIAL_PALETTE)
            elif chart_type == "Scatter Plot":
                if y_col == "(Row Count)":
                    st.info("Select a numeric Y-Axis column for a Scatter Plot.")
                else:
                    fig = px.scatter(filtered_df, x=x_col, y=y_col, color=clr_arg, title=f"{y_col} vs {x_col}", color_discrete_sequence=EDITORIAL_PALETTE)
            elif chart_type == "Histogram":
                fig = px.histogram(filtered_df, x=x_col, color=clr_arg, nbins=25, title=f"Distribution of {x_col}", color_discrete_sequence=EDITORIAL_PALETTE)
            elif chart_type == "Box Plot":
                if y_col == "(Row Count)":
                    st.info("Select a numeric Y-Axis column for a Box Plot.")
                else:
                    fig = px.box(filtered_df, x=x_col, y=y_col, color=clr_arg, title=f"{y_col} Distribution by {x_col}", color_discrete_sequence=EDITORIAL_PALETTE)
            elif chart_type == "Pie / Donut Chart":
                pie_df = filtered_df.groupby(x_col, dropna=False).size().reset_index(name="count").sort_values("count", ascending=False).head(15)
                fig = px.pie(pie_df, names=x_col, values="count", hole=0.45, title=f"Share by {x_col}", color_discrete_sequence=EDITORIAL_PALETTE)

            if fig is not None:
                fig.update_layout(height=400, paper_bgcolor="#f7f3e9", plot_bgcolor="#ffffff")
                apply_editorial_chart_theme(fig)
                st.plotly_chart(fig, use_container_width=True)

    with t_code:
        ext = Path(active_rel_path).suffix.lower()
        if ext == ".csv":
            load_line = f'df = pd.read_csv("{active_rel_path}")'
        elif ext == ".parquet":
            load_line = f'df = pd.read_parquet("{active_rel_path}")'
        else:
            load_line = f'df = pd.read_json("{active_rel_path}")'

        code_lines = [
            "import pandas as pd",
            "",
            load_line,
            "filtered = df.copy()",
        ]
        for col, vals in cat_filters.items():
            code_lines.append(f'filtered = filtered[filtered["{col}"].astype(str).isin({list(vals)!r})]')
        for col, (lo, hi) in num_filters.items():
            code_lines.append(f'filtered = filtered[filtered["{col}"].between({lo}, {hi})]')
        if search_kw.strip():
            code_lines.append(f'kw = {search_kw.strip().lower()!r}')
            code_lines.append('filtered = filtered[filtered.astype(str).apply(lambda s: s.str.lower().str.contains(kw, regex=False)).any(axis=1)]')
        if selected_cols:
            code_lines.append(f"filtered = filtered[{list(selected_cols)!r}]")
        if sort_col != "(Original Order)":
            code_lines.append(f'filtered = filtered.sort_values(by="{sort_col}", ascending={sort_asc})')
        code_lines.append("print(filtered.shape)")
        code_lines.append("filtered.head()")

        st.code("\n".join(code_lines), language="python")
