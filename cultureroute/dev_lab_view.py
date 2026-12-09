"""Stage 7: Unit 5 Safe DEV Lab, Allowlisted Workbench & Local Chat Below Editor.

SECURITY MODEL:
- NEVER runs raw Python or model-generated text via unrestricted `exec`/`eval`.
- Parses and validates a closed allowlisted operation DSL (JSON or line commands)
  and executes exclusively through trusted pandas/plotly handlers, displaying the
  equivalent Pandas code as an educational preview.
- Read-only SQLite sandbox enforces SQLite authorizer (SELECT-only, single statement,
  row/timeout caps).
- Local Ollama chat sits directly below the code editor, sends only schema metadata to
  `http://localhost:11434`, validates structured JSON action plans against `df.columns`,
  and falls back honestly to a clearly labeled deterministic rule engine when offline.
"""

from __future__ import annotations

import json
import re
import time
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from cultureroute.dev_lab import (
    ReadOnlySQLSandbox,
    export_dataframe_to_csv,
    export_dataframe_to_parquet,
)
from cultureroute.study_data import get_karnataka_inventory, load_karnataka_table
from cultureroute.ui_components import apply_editorial_chart_theme, render_section_banner


LOCAL_MODEL_CANDIDATES = [
    "qwen2.5-coder:3b",
    "gemma3:4b",
    "qwen3:4b-instruct-2507-q4_K_M",
]

ALLOWED_OPS = {"preview", "describe", "missing", "groupby", "multiindex", "regex", "filter_sort", "pivot", "vectorize"}
ALLOWED_CHARTS = {"none", "bar", "histogram", "scatter", "box"}
CULTURAL_CATEGORIES = ["heritage", "museum", "religious", "food"]

KARNATAKA_SEMANTIC_CONTEXT = """
Active Dataset: karnataka_data/ (4 indexed Karnataka cities: Bengaluru, Gokarna, Hampi, Mysuru; 13 files, 1,770 rows across distinct grains).
Key Column Meanings:
- poi_category: 'heritage', 'museum', 'religious', 'food' = CULTURAL sites; 'entertainment', 'nature', 'beach' = NON-CULTURAL.
- popularity_score (0-100) / expected_footfall / saves / views: visitor popularity & footfall metrics (use when user asks about visitors, people who visit, popular, best, footfall).
- entry_cost / cost / nightly_rate: INR prices/fees (missing = Unknown, never assume 0).
- typical_duration_minutes / minutes: visit or travel time in minutes.
- distance_km: route leg distance in km.
- carbon_kg: estimated CO2 emissions in kg.
- poi_id / city_id / trip_id / event_id: identifiers only — NEVER average or correlate IDs.
""".strip()
FORBIDDEN_PATTERNS = re.compile(
    r"\b(import|__import__|exec|eval|compile|open|subprocess|os\.|sys\.|shutil|socket|urllib|requests|http\.|pathlib|globals|locals)\b",
    re.IGNORECASE,
)


def _check_ollama_status() -> Tuple[bool, List[str]]:
    """Probe loopback Ollama daemon safely without hanging the UI."""
    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=1.5) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        models = [m.get("name", "") for m in payload.get("models", []) if m.get("name")]
        return True, models if models else LOCAL_MODEL_CANDIDATES
    except Exception:
        return False, LOCAL_MODEL_CANDIDATES


def validate_safe_plan(plan: Dict[str, Any], df: pd.DataFrame) -> Tuple[bool, str]:
    """Validate structured operation plan strictly against closed allowlists and df schema."""
    if not isinstance(plan, dict):
        return False, "Plan must be a JSON object."

    op = str(plan.get("operation", "preview")).lower().strip()
    if op not in ALLOWED_OPS:
        return False, f"Operation '{op}' is not in the allowlist {sorted(ALLOWED_OPS)}."

    chart = str(plan.get("chart_type", "none")).lower().strip()
    if chart not in ALLOWED_CHARTS:
        return False, f"Chart type '{chart}' is not in {sorted(ALLOWED_CHARTS)}."

    cols = set(df.columns)
    for key in ("group_col", "metric_col", "filter_col", "sort_col", "regex_col", "pivot_col"):
        val = plan.get(key)
        if val is not None and str(val).strip() != "":
            if str(val) not in cols:
                return False, f"Column '{val}' (`{key}`) does not exist in selected table."

    limit = int(plan.get("limit", 25))
    if not (1 <= limit <= 200):
        return False, "Row limit must be between 1 and 200."

    regex_pat = plan.get("regex_pattern")
    if regex_pat is not None:
        if len(str(regex_pat)) > 64:
            return False, "Regex pattern exceeds 64-character safety bound."
        try:
            re.compile(str(regex_pat))
        except re.error as err:
            return False, f"Invalid regex pattern: {err}"

    return True, "Validated"


def execute_safe_plan(plan: Dict[str, Any], df: pd.DataFrame, file_name: str) -> Dict[str, Any]:
    """Execute a validated allowlisted plan cleanly on df.copy() and emit Pandas preview."""
    t0 = time.perf_counter()
    ok, msg = validate_safe_plan(plan, df)
    if not ok:
        return {"ok": False, "error": msg, "ms": 0.0, "pandas_code": "", "stdout": "", "result": None, "fig": None, "trace": ""}

    work = df.copy()
    op = str(plan.get("operation", "preview")).lower().strip()
    group_col = plan.get("group_col") or next((c for c in ["city_name", "poi_category", "mode", "status"] if c in work.columns), work.columns[0])
    num_cols = [c for c in work.columns if pd.api.types.is_numeric_dtype(work[c])]
    metric_col = plan.get("metric_col") or (num_cols[0] if num_cols else work.columns[0])
    filter_col = plan.get("filter_col")
    filter_val = plan.get("filter_val")
    chart_type = str(plan.get("chart_type", "none")).lower().strip()
    limit = min(int(plan.get("limit", 25)), 200)

    filter_trace = "None"
    code_lines = [f"df_work = load_karnataka_table({file_name!r}).copy()"]

    if filter_col and filter_val is not None and str(filter_val).strip() != "":
        fval_str = str(filter_val).strip()
        work = work[work[filter_col].astype(str).str.lower() == fval_str.lower()]
        filter_trace = f"{filter_col} == '{fval_str}'"
        code_lines.append(f"df_work = df_work[df_work[{filter_col!r}].astype(str).str.lower() == {fval_str.lower()!r}]")

    if bool(plan.get("cultural_only")) and "poi_category" in work.columns:
        work = work[work["poi_category"].isin(CULTURAL_CATEGORIES)]
        filter_trace = (filter_trace + " & " if filter_trace != "None" else "") + "poi_category in cultural"
        code_lines.append(f"df_work = df_work[df_work['poi_category'].isin({CULTURAL_CATEGORIES!r})]")

    stdout_lines: List[str] = [f"Source: {file_name} | Raw: {len(df):,} rows | After Filter: {len(work):,} rows"]
    fig = None
    result_df = pd.DataFrame()

    if work.empty:
        return {
            "ok": True,
            "error": None,
            "ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "stdout": "\n".join(stdout_lines + ["0 rows remain after filter."]),
            "result": work,
            "fig": None,
            "pandas_code": "\n".join(code_lines + ["result = df_work"]),
            "trace": f"Source ({file_name}) -> Filter ({filter_trace}) -> Empty (0 rows)",
        }

    if op == "preview":
        result_df = work.head(limit)
        code_lines.append(f"result = df_work.head({limit})")
    elif op == "describe":
        if num_cols:
            result_df = work[num_cols].describe().T.reset_index().rename(columns={"index": "Column"}).round(2)
            code_lines.append(f"result = df_work[{num_cols!r}].describe().T.reset_index()")
        else:
            result_df = work.astype(str).describe().T.reset_index().rename(columns={"index": "Column"})
            code_lines.append("result = df_work.astype(str).describe().T.reset_index()")
    elif op == "missing":
        result_df = pd.DataFrame({
            "Column": work.columns,
            "Dtype": work.dtypes.astype(str).values,
            "Missing Count": work.isna().sum().values,
            "Missing (%)": (work.isna().mean().values * 100.0).round(1),
            "Unique": [int(work[c].nunique(dropna=True)) for c in work.columns],
        })
        code_lines.append("result = pd.DataFrame({'Missing Count': df_work.isna().sum(), 'Missing %': df_work.isna().mean()*100})")
    elif op == "groupby":
        if metric_col in work.columns and pd.api.types.is_numeric_dtype(work[metric_col]):
            result_df = (
                work.assign(_grp=work[group_col].fillna("Unknown"))
                .groupby("_grp", as_index=False)[metric_col]
                .agg(
                    Count="count",
                    Missing=lambda s: int(s.isna().sum()),
                    Mean="mean",
                    Median="median",
                    Std="std",
                )
                .rename(columns={"_grp": group_col})
                .round(2)
                .sort_values("Count", ascending=False)
            )
            code_lines.append(
                f"result = df_work.groupby({group_col!r}, dropna=False)[{metric_col!r}].agg(Count='count', Missing=lambda s: s.isna().sum(), Mean='mean', Median='median', Std='std').reset_index()"
            )
        else:
            result_df = work[group_col].fillna("Unknown").value_counts().reset_index()
            result_df.columns = [group_col, "Count"]
            code_lines.append(f"result = df_work[{group_col!r}].value_counts().reset_index()")
        stdout_lines.append(f"Grouped `{metric_col}` by `{group_col}` ({len(result_df)} groups; unknown/missing preserved).")
    elif op == "vectorize":
        if metric_col in work.columns and pd.api.types.is_numeric_dtype(work[metric_col]):
            s_num = pd.to_numeric(work[metric_col], errors="coerce")
            vec_cols = list(dict.fromkeys(c for c in [group_col, metric_col] if c in work.columns))
            res_v = work[vec_cols].copy()
            res_v[f"{metric_col}_zscore"] = ((s_num - s_num.mean()) / (s_num.std(ddof=1) or 1.0)).round(3)
            res_v[f"{metric_col}_pct_of_max"] = (s_num / (s_num.max() or 1.0) * 100.0).round(1)
            result_df = res_v.head(limit)
            stdout_lines.append(f"Vectorized z-score & % of max on `{metric_col}` (missing values preserved as NaN).")
            code_lines.append(
                f"s = pd.to_numeric(df_work[{metric_col!r}], errors='coerce')\n"
                f"df_work['{metric_col}_zscore'] = (s - s.mean()) / s.std(ddof=1)"
            )
        else:
            result_df = work.head(limit)
            stdout_lines.append("No numeric metric column selected for vectorized arithmetic.")
    elif op == "multiindex":
        sec_col = plan.get("pivot_col") or next((c for c in ["poi_category", "mode", "status"] if c in work.columns and c != group_col), group_col)
        idx_cols = [group_col] if sec_col == group_col else [group_col, sec_col]
        if metric_col in work.columns and pd.api.types.is_numeric_dtype(work[metric_col]):
            mi = work.groupby(idx_cols, dropna=False)[metric_col].agg(["count", "mean", "median"]).round(2)
        else:
            mi = work.groupby(idx_cols, dropna=False).size().to_frame("count")
        stdout_lines.append(f"MultiIndex names: {mi.index.names} | Levels count: {mi.index.nlevels}")
        result_df = mi.reset_index().head(limit)
        code_lines.append(f"mi = df_work.groupby({idx_cols!r}).mean()\nresult = mi.reset_index().head({limit})")
    elif op == "regex":
        r_col = plan.get("regex_col") or next((c for c in ["name", "poi_category", "tags", group_col] if c in work.columns), work.columns[0])
        pat = str(plan.get("regex_pattern") or r"(?:heritage|fort|temple|palace|museum)")
        matched_mask = work[r_col].astype(str).str.contains(pat, case=False, regex=True, na=False)
        tokens = work[r_col].astype(str).str.findall(pat, flags=re.IGNORECASE)
        regex_cols = list(dict.fromkeys(c for c in [r_col, group_col, metric_col] if c in work.columns))
        res_view = work.loc[matched_mask, regex_cols].copy()
        res_view["Matched Token"] = tokens[matched_mask].apply(lambda x: ", ".join(str(t) for t in x[:3]) if isinstance(x, list) else "")
        result_df = res_view.head(limit)
        stdout_lines.append(f"Regex `{pat}` on `{r_col}` matched {int(matched_mask.sum())} / {len(work)} rows.")
        code_lines.append(f"mask = df_work[{r_col!r}].astype(str).str.contains(r{pat!r}, case=False, regex=True, na=False)\nresult = df_work[mask].head({limit})")
    elif op == "filter_sort":
        s_col = plan.get("sort_col") or metric_col
        result_df = work.sort_values(s_col, ascending=False, na_position="last").head(limit)
        code_lines.append(f"result = df_work.sort_values({s_col!r}, ascending=False).head({limit})")
    elif op == "pivot":
        p_col = plan.get("pivot_col") or next((c for c in ["poi_category", "mode", "status"] if c in work.columns and c != group_col), group_col)
        if p_col == group_col:
            result_df = work[group_col].value_counts().reset_index()
        else:
            result_df = pd.crosstab(work[group_col].fillna("Unknown"), work[p_col].fillna("Unknown"), margins=True).reset_index()
        code_lines.append(f"result = pd.crosstab(df_work[{group_col!r}], df_work[{p_col!r}], margins=True).reset_index()")

    # Optional Safe Visualization
    if chart_type == "bar":
        if "Mean" in result_df.columns and group_col in result_df.columns:
            fig = px.bar(result_df, x=group_col, y="Mean", text="Count", color_discrete_sequence=["#982b32"], title=f"{file_name}: Mean {metric_col} by {group_col}")
        elif group_col in work.columns:
            vc = work[group_col].fillna("Unknown").value_counts().reset_index()
            vc.columns = [group_col, "Count"]
            fig = px.bar(vc, x=group_col, y="Count", text="Count", color_discrete_sequence=["#365376"], title=f"{file_name}: Count by {group_col}")
        code_lines.append("# Visual: Plotly Bar Chart from aggregated result")
    elif chart_type == "histogram" and metric_col in work.columns and pd.api.types.is_numeric_dtype(work[metric_col]):
        s_plot = pd.to_numeric(work[metric_col], errors="coerce").dropna()
        fig = px.histogram(work.dropna(subset=[metric_col]), x=metric_col, color=group_col if group_col in work.columns else None, color_discrete_sequence=["#365376", "#982b32", "#b79d5b", "#7d6f58"], title=f"{file_name}: Histogram of {metric_col} (n={len(s_plot)})")
        code_lines.append(f"fig = px.histogram(df_work, x={metric_col!r}, color={group_col!r})")
    elif chart_type == "box" and metric_col in work.columns and pd.api.types.is_numeric_dtype(work[metric_col]):
        fig = px.box(work.dropna(subset=[metric_col]), x=group_col if group_col in work.columns else None, y=metric_col, color_discrete_sequence=["#982b32"], title=f"{file_name}: Box Plot of {metric_col} by {group_col}")
        code_lines.append(f"fig = px.box(df_work, x={group_col!r}, y={metric_col!r})")
    elif chart_type == "scatter" and len(num_cols) >= 2:
        y_sc = num_cols[1] if num_cols[0] == metric_col else num_cols[0]
        fig = px.scatter(work.dropna(subset=[metric_col, y_sc]), x=metric_col, y=y_sc, color=group_col if group_col in work.columns else None, color_discrete_sequence=["#365376", "#982b32", "#b79d5b", "#7d6f58"], title=f"{file_name}: {metric_col} vs {y_sc}")
        code_lines.append(f"fig = px.scatter(df_work, x={metric_col!r}, y={y_sc!r})")

    return {
        "ok": True,
        "error": None,
        "ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "stdout": "\n".join(stdout_lines),
        "result": result_df.head(200),
        "fig": fig,
        "pandas_code": "\n".join(code_lines),
        "trace": f"Source ({file_name}) -> Filter ({filter_trace}) -> Operation (`{op}`) -> Output ({len(result_df)} rows)",
    }


def parse_safe_editor_input(raw_text: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Parse strictly safe JSON plan or simple Pandas-style shortcuts without ever running exec/eval."""
    cleaned = str(raw_text or "").strip()
    if FORBIDDEN_PATTERNS.search(cleaned):
        return None, (
            "Blocked unsafe expression: filesystem I/O, imports, subprocesses, sockets, `exec`, and `eval` "
            "are disabled in the safe workbench. Use the JSON operation plan, simple `df.*` shortcuts, or Read-Only SQL."
        )
    # Safe 1-line Pandas shortcut parser (no exec/eval)
    m_head = re.fullmatch(r"df\.head\(\s*(\d*)\s*\)", cleaned)
    if m_head:
        lim = int(m_head.group(1) or 25)
        return {"operation": "preview", "chart_type": "none", "limit": max(1, min(lim, 200))}, None
    if re.fullmatch(r"df\.describe\(\s*\)", cleaned):
        return {"operation": "describe", "chart_type": "none", "limit": 25}, None
    if re.fullmatch(r"df\.(?:isna|isnull)\(\)\.sum\(\s*\)", cleaned):
        return {"operation": "missing", "chart_type": "none", "limit": 25}, None
    m_gb = re.fullmatch(
        r"df\.groupby\(\s*['\"]([A-Za-z0-9_]+)['\"]\s*\)\[\s*['\"]([A-Za-z0-9_]+)['\"]\s*\]\.(?:mean|median|count)\(\s*\)",
        cleaned,
    )
    if m_gb:
        return {"operation": "groupby", "group_col": m_gb.group(1), "metric_col": m_gb.group(2), "chart_type": "bar", "limit": 25}, None

    try:
        parsed = json.loads(cleaned)
        if not isinstance(parsed, dict):
            return None, "Editor expects a JSON operation dictionary (e.g. `{\"operation\": \"groupby\", ...}`) or a safe shortcut like `df.head(10)`, `df.describe()`, `df.isna().sum()`."
        return parsed, None
    except json.JSONDecodeError as exc:
        return None, f"Invalid JSON or shortcut syntax: {exc}. Try `df.head(10)`, `df.describe()`, `df.isna().sum()`, or a JSON plan."


def _deterministic_rule_planner(question: str, df: pd.DataFrame, out_pref: str) -> Tuple[Dict[str, Any], str]:
    """Fallback deterministic rule engine mapping questions to validated safe plans using Karnataka domain context."""
    ql = question.lower()
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not c.lower().endswith("_id")]
    cat_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]

    # Domain keyword -> metric column mapping
    metric_col = None
    for col in num_cols:
        if col.lower() in ql or col.replace("_", " ") in ql:
            metric_col = col
            break

    if metric_col is None:
        keyword_metric_priority = [
            (("visit", "visitor", "ppl", "people", "popular", "crowd", "footfall", "best", "top"), ["expected_footfall", "popularity_score", "rating", "value_score"]),
            (("cost", "fee", "price", "ticket", "budget", "inr", "fare", "rate"), ["entry_cost", "cost", "nightly_rate"]),
            (("time", "duration", "minute", "hour", "long"), ["typical_duration_minutes", "minutes", "duration_minutes"]),
            (("dist", "km", "far"), ["distance_km"]),
            (("carbon", "co2", "emission"), ["carbon_kg"]),
        ]
        for kws, candidates in keyword_metric_priority:
            if any(k in ql for k in kws):
                metric_col = next((c for c in candidates if c in num_cols), None)
                if metric_col:
                    break

    if metric_col is None:
        metric_col = next((c for c in ["entry_cost", "popularity_score", "minutes", "distance_km", "expected_footfall", "cost"] if c in num_cols), num_cols[0] if num_cols else None)

    group_col = next((c for c in ["city_name", "poi_category", "mode", "status"] if c in cat_cols), cat_cols[0] if cat_cols else None)
    for col in cat_cols:
        if col.lower() in ql or col.replace("_", " ") in ql:
            group_col = col
            break
    if any(w in ql for w in ("city", "cities")) and "city_name" in df.columns:
        group_col = "city_name"
    elif any(w in ql for w in ("category", "categories", "type")) and "poi_category" in df.columns:
        group_col = "poi_category"

    cultural_only = bool(any(w in ql for w in ("cultural", "heritage", "temple", "museum")) and "poi_category" in df.columns)

    filter_col, filter_val = None, None
    if "city_name" in df.columns:
        for city in ["Hampi", "Mysuru", "Bengaluru", "Gokarna"]:
            if city.lower() in ql:
                filter_col, filter_val = "city_name", city
                break

    if out_pref == "Visual Chart (Plotly)":
        chart_type = "histogram" if "dist" in ql or "hist" in ql else ("scatter" if "scatter" in ql else "bar")
    elif out_pref == "Structured Table (DataFrame)":
        chart_type = "none"
    elif out_pref == "Text / Statistical Summary":
        chart_type = "none"
    else:
        if any(w in ql for w in ("plot", "chart", "visual", "compare", "bar", "hist", "scatter", "box", "which", "best")):
            chart_type = "histogram" if "hist" in ql or "dist" in ql else ("scatter" if "scatter" in ql else "bar")
        else:
            chart_type = "none"

    if any(w in ql for w in ("missing", "null", "schema")):
        op = "missing"
    elif any(w in ql for w in ("describe", "summary", "stats", "mean", "median")) and chart_type == "none":
        op = "describe"
    elif any(w in ql for w in ("regex", "pattern", "search")):
        op = "regex"
    elif any(w in ql for w in ("multiindex", "hierarchy")):
        op = "multiindex"
    elif any(w in ql for w in ("pivot", "crosstab")):
        op = "pivot"
    elif any(w in ql for w in ("top", "highest", "largest", "sort")) and chart_type == "none":
        op = "filter_sort"
    else:
        op = "groupby"

    plan = {
        "operation": op,
        "group_col": group_col,
        "metric_col": metric_col,
        "filter_col": filter_col,
        "filter_val": filter_val,
        "cultural_only": cultural_only,
        "chart_type": chart_type,
        "limit": 20,
    }
    cult_txt = ", cultural_only=True" if cultural_only else ""
    rationale = f"Deterministic rule engine selected `{op}` (metric=`{metric_col}`, group=`{group_col}`{cult_txt}, chart=`{chart_type}`)."
    return plan, rationale


def _query_local_ollama_plan(question: str, df: pd.DataFrame, model_name: str, out_pref: str) -> Tuple[Dict[str, Any], str, bool]:
    """Request ONLY a structured JSON action plan from loopback Ollama with full Karnataka dataset context."""
    schema_txt = ", ".join(f"{c} ({df[c].dtype})" for c in df.columns[:20])
    sample_cats = ""
    if "poi_category" in df.columns:
        sample_cats = f"\npoi_category values: {sorted(df['poi_category'].dropna().unique().tolist())}"
    prompt = (
        f"{KARNATAKA_SEMANTIC_CONTEXT}\n\n"
        f"Current Table Columns: {schema_txt}{sample_cats}\n"
        f"Question: {question}\n"
        f"Requested output preference: {out_pref}\n"
        f"Allowed operations: {sorted(ALLOWED_OPS)}\n"
        f"Allowed chart_type values: {sorted(ALLOWED_CHARTS)}\n"
        "Return ONLY valid JSON with keys: operation, group_col, metric_col, filter_col, filter_val, cultural_only (bool), chart_type, limit, rationale. "
        "Choose metric_col semantically (e.g. popularity_score for visitors/popularity, entry_cost for fees). Do NOT write Python imports or prose outside JSON."
    )
    try:
        req_body = json.dumps({"model": model_name, "prompt": prompt, "stream": False, "options": {"temperature": 0.0}}).encode("utf-8")
        req = urllib.request.Request("http://localhost:11434/api/generate", data=req_body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = json.loads(resp.read().decode("utf-8")).get("response", "")
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if m:
            candidate = json.loads(m.group(0))
            ok, reason = validate_safe_plan(candidate, df)
            if ok:
                rationale = str(candidate.get("rationale", f"Structured plan produced by local Ollama `{model_name}`."))
                return candidate, f"**Ollama `{model_name}`:** {rationale}", True
    except Exception:
        pass

    plan, rationale = _deterministic_rule_planner(question, df, out_pref)
    return plan, f"**Deterministic Fallback (Ollama Offline/Unavailable):** {rationale}", False


def _render_output_console(out: Dict[str, Any], key_suffix: str, source_label: str = "Safe Operation Editor") -> None:
    """Render Output Console below editor & local chat."""
    st.markdown('<div id="execution-output-console"></div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown(f"#### 4. Execution Output Console · `{source_label}`")
        if not out["ok"]:
            st.error(f"Blocked / Invalid ({out['ms']} ms): {out['error']}")
            return

        st.success(f"Executed Safely (`{out['ms']} ms`) | Trace: {out['trace']}")
        if out.get("stdout"):
            st.code(out["stdout"], language="text")

        with st.expander("Equivalent Pandas Preview (Educational Code)", expanded=False):
            st.code(out.get("pandas_code", ""), language="python")

        if out.get("fig") is not None:
            apply_editorial_chart_theme(out["fig"])
            st.plotly_chart(out["fig"], width="stretch")

        res_df = out.get("result")
        if isinstance(res_df, pd.DataFrame) and not res_df.empty:
            if res_df.columns.duplicated().any():
                res_df = res_df.loc[:, ~res_df.columns.duplicated()]
            st.dataframe(res_df, width="stretch", hide_index=True, height=280)
            c1, c2 = st.columns(2)
            c1.download_button("Export Derived CSV", data=export_dataframe_to_csv(res_df), file_name="unit5_output.csv", mime="text/csv", use_container_width=True, key=f"u5_csv_{key_suffix}")
            c2.download_button("Export Derived Parquet", data=export_dataframe_to_parquet(res_df), file_name="unit5_output.parquet", mime="application/octet-stream", use_container_width=True, key=f"u5_pq_{key_suffix}")


def _run_editor_text(editor_val: str, exec_mode: str, df: pd.DataFrame, sel_file: str) -> Dict[str, Any]:
    """Execute current editor content in either Safe Operation Plan or Read-Only SQL mode."""
    if exec_mode.startswith("Safe Operation"):
        plan, p_err = parse_safe_editor_input(editor_val)
        if p_err:
            return {"ok": False, "error": p_err, "ms": 0.0, "stdout": "", "result": None, "fig": None, "trace": "", "pandas_code": ""}
        return execute_safe_plan(plan, df, sel_file)
    sql_res = ReadOnlySQLSandbox().execute_dataframe_query(editor_val, df, table_name="data")
    if sql_res.is_success:
        sql_df = pd.DataFrame(sql_res.rows, columns=sql_res.columns)
        return {
            "ok": True,
            "error": None,
            "ms": round(sql_res.execution_time_ms, 2),
            "stdout": f"Read-Only SQLite Authorizer executed SELECT ({sql_res.row_count} rows).",
            "result": sql_df,
            "fig": None,
            "pandas_code": f"# Equivalent SQL executed on read-only SQLite memory table `data`:\n# {editor_val}",
            "trace": f"Source ({sel_file}) -> SQLite Read-Only Authorizer -> {sql_res.row_count} rows",
        }
    return {"ok": False, "error": sql_res.error_message or "SQL blocked", "ms": 0.0, "stdout": "", "result": None, "fig": None, "trace": "", "pandas_code": ""}


@st.fragment
def _render_devlab_workbench() -> None:
    """Stage 7 layout: Dataset -> Safe Editor -> Local Chat Below Editor -> Output Console -> Unit 5 Reference."""
    ka_inv = get_karnataka_inventory()
    ka_files = [item["file_name"] for item in ka_inv]

    # 1. Dataset & Schema Selector
    c_file, c_lang = st.columns([1.5, 1.1])
    with c_file:
        sel_file = st.selectbox(
            "1. Select Karnataka Source File (Read-Only)",
            ka_files,
            index=ka_files.index("karnataka_attractions_poi.csv") if "karnataka_attractions_poi.csv" in ka_files else 0,
            key="devlab_ka_file_select",
        )
    with c_lang:
        exec_mode = st.selectbox(
            "Execution Mode",
            ["Safe Operation Plan (JSON + Pandas Preview)", "Bounded Read-Only SQL (table = data)"],
            index=0,
            key="devlab_exec_mode",
        )

    df = load_karnataka_table(sel_file)
    fmt = "Semi-Structured JSON (Normalized Table)" if sel_file.endswith(".json") else "Structured CSV"
    st.caption(f"**Format:** {fmt} | **Rows:** `{len(df):,}` | **Columns (`{len(df.columns)}`):** `{', '.join(df.columns[:10])}{'...' if len(df.columns) > 10 else ''}`")

    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not c.lower().endswith("_id") and c.lower() not in {"lat", "lng"}]
    if not num_cols:
        num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    cat_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    n_col = next(
        (c for c in ["entry_cost", "popularity_score", "typical_duration_minutes", "minutes", "distance_km", "cost", "nightly_rate", "expected_footfall", "rating"] if c in num_cols),
        num_cols[0] if num_cols else df.columns[0],
    )
    g_col = next((c for c in ["city_name", "poi_category", "mode", "status"] if c in df.columns), cat_cols[0] if cat_cols else df.columns[0])

    r_col_default = next((c for c in ["name", "poi_category", "title", "tags", "city_name"] if c in df.columns), g_col)

    if exec_mode.startswith("Safe Operation"):
        lessons = {
            "Unit 5 · Schema & Missingness Audit": json.dumps({"operation": "missing", "chart_type": "none", "limit": 25}, indent=2),
            "Unit 5 · GroupBy + Bar Chart": json.dumps({"operation": "groupby", "group_col": g_col, "metric_col": n_col, "chart_type": "bar", "limit": 25}, indent=2),
            "Unit 5 · Hierarchical MultiIndex Aggregation": json.dumps({"operation": "multiindex", "group_col": g_col, "metric_col": n_col, "chart_type": "none", "limit": 25}, indent=2),
            "Unit 5 · Regex String Search (.str.contains)": json.dumps({"operation": "regex", "regex_col": r_col_default, "regex_pattern": "Hampi|heritage|temple|palace|cab", "chart_type": "none", "limit": 20}, indent=2),
            "Unit 5 · Crosstab Pivot Table": json.dumps({"operation": "pivot", "group_col": g_col, "chart_type": "none", "limit": 25}, indent=2),
            "Unit 5 · Vectorized Z-Score & Scale": json.dumps({"operation": "vectorize", "group_col": g_col, "metric_col": n_col, "chart_type": "none", "limit": 20}, indent=2),
            "Unit 4 · Distribution Histogram": json.dumps({"operation": "describe", "group_col": g_col, "metric_col": n_col, "chart_type": "histogram", "limit": 25}, indent=2),
        }
    else:
        lessons = {
            "SQL · Bounded Top 20 Rows": "SELECT * FROM data LIMIT 20",
            "SQL · GroupBy Count & Mean": f"SELECT {g_col}, COUNT(*) AS n_rows, ROUND(AVG({n_col}), 2) AS avg_val FROM data GROUP BY {g_col} ORDER BY n_rows DESC",
            "SQL · Top 10 Sorted": f"SELECT * FROM data ORDER BY {n_col} DESC LIMIT 10",
        }

    lesson_keys = list(lessons.keys())
    sig = f"{sel_file}|{exec_mode}"
    if st.session_state.get("devlab_last_sig") != sig:
        st.session_state["devlab_last_sig"] = sig
        first_key = lesson_keys[0]
        st.session_state["devlab_recipe_select"] = first_key
        st.session_state["devlab_last_lesson"] = first_key
        st.session_state["devlab_code_text"] = lessons[first_key]
        st.session_state["devlab_editor_textarea"] = lessons[first_key]
        st.session_state.pop("devlab_chat_out", None)
        st.session_state.pop("devlab_editor_feedback", None)
        st.session_state.pop("devlab_pending_editor_text", None)

    # Apply any deferred editor text update BEFORE instantiating st.text_area
    if "devlab_pending_editor_text" in st.session_state:
        pending_txt = st.session_state.pop("devlab_pending_editor_text")
        st.session_state["devlab_code_text"] = pending_txt
        st.session_state["devlab_editor_textarea"] = pending_txt

    # 2. Editor, Preset, Run, Reset
    r_sel, r_load = st.columns([2.2, 0.8], vertical_alignment="bottom")
    with r_sel:
        chosen_lesson = st.selectbox("Unit 5 Guided Lesson Preset", lesson_keys, key="devlab_recipe_select")
    with r_load:
        load_clicked = st.button("Load Preset", use_container_width=True, key="devlab_load_recipe_btn")

    # Auto-sync editor when user changes preset dropdown or clicks Load Preset
    if load_clicked or st.session_state.get("devlab_last_lesson") != chosen_lesson:
        st.session_state["devlab_last_lesson"] = chosen_lesson
        st.session_state["devlab_code_text"] = lessons[chosen_lesson]
        st.session_state["devlab_editor_textarea"] = lessons[chosen_lesson]
        st.session_state["devlab_editor_feedback"] = f"Loaded `{chosen_lesson}` into editor — click **Run Editor Operation** to execute."

    editor_val = st.text_area(
        "2. Safe Operation Editor (Allowlisted JSON DSL or Read-Only SQL — no `exec`/`eval`)",
        height=155,
        key="devlab_editor_textarea",
    )
    st.session_state["devlab_code_text"] = editor_val

    b_run, b_rst = st.columns([1.4, 0.8])
    with b_run:
        run_clicked = st.button("Run Editor Operation", type="primary", use_container_width=True, key="devlab_run_btn")
    with b_rst:
        reset_clicked = st.button("Reset Editor", use_container_width=True, key="devlab_reset_btn")

    if reset_clicked:
        first_key = lesson_keys[0]
        st.session_state["devlab_last_lesson"] = first_key
        st.session_state["devlab_pending_editor_text"] = lessons[first_key]
        st.session_state.pop("devlab_chat_out", None)
        st.session_state["devlab_editor_feedback"] = "Editor reset to default preset."
        st.rerun(scope="fragment")

    editor_status_slot = st.empty()

    # 3. IMMEDIATELY BELOW EDITOR: Local Ollama Chat Assistant
    st.markdown("---")
    st.markdown("#### 3. Local Assistant Chat (Directly Below Editor)")
    ollama_ok, ollama_models = _check_ollama_status()
    rt_label = f"Ollama Online at localhost:11434 ({', '.join(ollama_models[:3])})" if ollama_ok else "Ollama Offline (Loopback unreachable — using transparent Deterministic Rule Engine)"
    st.caption(f"**Runtime Status:** {rt_label} · Source data never leaves this machine.")
    with st.expander("Dataset Context Provided to Local Assistant", expanded=False):
        st.code(KARNATAKA_SEMANTIC_CONTEXT, language="text")

    ai_c1, ai_c2 = st.columns([1.2, 1.4])
    with ai_c1:
        ai_model = st.selectbox("Local Model", ollama_models, key="ai_model_select")
    with ai_c2:
        ai_pref = st.selectbox(
            "Output Preference",
            ["Auto (Choose Visual vs Table vs Text)", "Visual Chart (Plotly)", "Structured Table (DataFrame)", "Text / Statistical Summary"],
            key="ai_output_pref",
        )

    with st.form("devlab_chat_form", border=False):
        chat_prompt = st.text_input(
            "Ask a question about the selected Karnataka table",
            value=st.session_state.get("devlab_chat_input", "Compare average entry cost across Karnataka cities visually"),
            key="devlab_chat_input",
        )
        ch_send, ch_stop, ch_clear = st.columns([1.2, 0.6, 0.7])
        send_chat = ch_send.form_submit_button("Send to Local Assistant", type="secondary", use_container_width=True)
        stop_chat = ch_stop.form_submit_button("Stop", use_container_width=True)
        clear_chat = ch_clear.form_submit_button("Clear Chat", use_container_width=True)
    if clear_chat:
        st.session_state.pop("devlab_chat_out", None)
        st.session_state.pop("devlab_editor_feedback", None)
    if stop_chat:
        st.session_state.pop("devlab_chat_out", None)
        st.info("Local assistant request stopped/cleared cleanly.")

    # Execute either Chat request or Editor Run
    active_output: Optional[Dict[str, Any]] = None
    output_source = "Safe Operation Editor"

    if run_clicked:
        st.session_state.pop("devlab_chat_out", None)
        active_output = _run_editor_text(editor_val, exec_mode, df, sel_file)
        output_source = "Safe Operation Editor"
        if active_output["ok"]:
            row_n = len(active_output["result"]) if isinstance(active_output.get("result"), pd.DataFrame) else 0
            has_chart = " + Plotly chart" if active_output.get("fig") is not None else ""
            editor_status_slot.success(
                f"Editor Executed Safely (`{active_output['ms']} ms`) — **{row_n} rows{has_chart}** rendered in **4. Execution Output Console** below."
            )
        else:
            editor_status_slot.error(f"Editor Error: {active_output['error']}")
    elif send_chat and chat_prompt.strip():
        known_keywords = (
            "compare", "entry", "cost", "fee", "city", "cities", "category", "missing", "null", "schema",
            "describe", "stats", "mean", "median", "regex", "pattern", "search", "multiindex", "hierarchy",
            "pivot", "crosstab", "top", "sort", "plot", "chart", "hist", "bar", "scatter", "box", "count",
            "duration", "distance", "minutes", "carbon", "footfall", "mode", "preview",
        )
        ql_check = chat_prompt.strip().lower()
        col_hit = any(c.lower() in ql_check or c.replace("_", " ") in ql_check for c in df.columns)
        if not col_hit and not any(k in ql_check for k in known_keywords):
            st.warning(
                f"Ambiguous Request: Could not map '{chat_prompt.strip()}' to columns in `{sel_file}`. "
                f"Specify a column ({', '.join(df.columns[:8])}) or operation (`compare`, `missing`, `describe`, `pivot`, `regex`)."
            )
        else:
            ai_plan, ai_note, used_llm = _query_local_ollama_plan(chat_prompt.strip(), df, ai_model, ai_pref)
            plan_json = json.dumps(ai_plan, indent=2)
            out = execute_safe_plan(ai_plan, df, sel_file)
            st.session_state["devlab_chat_out"] = {"note": ai_note, "out": out, "model": ai_model}
            st.session_state["devlab_pending_editor_text"] = plan_json
            st.rerun(scope="fragment")
    elif send_chat and not chat_prompt.strip():
        st.warning("Enter an analysis question before clicking Send.")
    elif "devlab_chat_out" in st.session_state:
        saved = st.session_state["devlab_chat_out"]
        st.info(saved["note"])
        active_output = saved["out"]
        output_source = "Local Assistant"

    if st.session_state.get("devlab_editor_feedback") and not run_clicked:
        editor_status_slot.info(st.session_state.pop("devlab_editor_feedback"))

    if active_output is None:
        active_output = _run_editor_text(editor_val, exec_mode, df, sel_file)

    # 4. Output Console Below Chat
    _render_output_console(active_output, key_suffix="main", source_label=output_source)

    # 5. Compact Unit 5 Reference & Concept-Only Limitations
    with st.expander("Unit 5 Syllabus Reference & Concept-Only Topics", expanded=False):
        st.dataframe(
            pd.DataFrame([
                {"Topic": "Series & DataFrame / Vectorization", "Status": "Live on Karnataka files", "How Shown": "Schema & Missingness Audit + GroupBy metrics"},
                {"Topic": "CSV / Semi-Structured JSON / Parquet I/O", "Status": "Live on Karnataka files", "How Shown": "Dataset selector + Derived CSV/Parquet export"},
                {"Topic": "MultiIndex & Hierarchical Indexing", "Status": "Live on Karnataka files", "How Shown": "Two-level GroupBy (`multiindex`) preset"},
                {"Topic": "String Manipulation & Regex", "Status": "Live on Karnataka files", "How Shown": "Safe `.str.contains` regex preset"},
                {"Topic": "Bounded Read-Only SQL", "Status": "Live on Karnataka files", "How Shown": "SQLite authorizer (SELECT-only, table=`data`)"},
                {"Topic": "Web Scraping / External Binary APIs", "Status": "Concept-Only (Marked)", "How Shown": "External network fetches disabled by project boundary"},
            ]),
            width="stretch",
            hide_index=True,
        )


def render_devlab_screen() -> None:
    """Render Stage 7 Safe Unit 5 DEV Lab & Local Chat Below Editor."""
    render_section_banner(
        section_key="devlab",
        title_html="DEV Lab · <em>Safe Unit 5 Workbench</em>",
        subtitle="Validated allowlisted operations with Pandas preview, Bounded Read-Only SQL, Local Ollama chat directly below editor, and Output Console.",
        kicker="06 / UNIT 5 · SAFE WORKBENCH & LOCAL ASSISTANT",
    )
    _render_devlab_workbench()
