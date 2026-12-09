"""Stage 4: Unit 2 Transformation & Missing-Data Lab (Derived Copies Only).

Provides pure, reversible data-transformation helpers and Streamlit UI for:
- Exact / key-based deduplication
- Missingness audit & safe replacement (never turns unknown fee into 0)
- Imputation comparison (listwise deletion, mean, median, and guarded lognormal MLE)
  with reproducible seeded masking on observed values
- Fixed-edge & quantile binning (`pd.cut` / `pd.qcut`) with tie handling
- Cardinality-checked joins with many-to-many guard
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from cultureroute.dev_lab import export_dataframe_to_csv, export_dataframe_to_parquet
from cultureroute.study_data import get_karnataka_inventory, load_karnataka_table
from cultureroute.ui_components import apply_editorial_chart_theme


def apply_deduplication(
    df: pd.DataFrame,
    subset_cols: Optional[Sequence[str]] = None,
    keep: str = "first",
) -> Tuple[pd.DataFrame, Dict[str, Any], str]:
    """Return deduplicated derived copy, metrics, and equivalent pandas snippet."""
    work = df.copy()
    before_rows = len(work)
    cols = list(subset_cols) if subset_cols else None
    dup_mask = work.duplicated(subset=cols, keep=False)
    dup_rows_involved = int(dup_mask.sum())
    deduped = work.drop_duplicates(subset=cols, keep=keep).reset_index(drop=True)
    removed = before_rows - len(deduped)
    code = (
        f"df_out = df.drop_duplicates(subset={cols!r}, keep={keep!r}).reset_index(drop=True)"
        if cols
        else f"df_out = df.drop_duplicates(keep={keep!r}).reset_index(drop=True)"
    )
    meta = {
        "before_rows": before_rows,
        "after_rows": len(deduped),
        "removed": removed,
        "dup_rows_involved": dup_rows_involved,
    }
    return deduped, meta, code


def apply_safe_replacement(
    df: pd.DataFrame,
    column: str,
    old_val: str,
    new_val: str,
) -> Tuple[pd.DataFrame, int, str]:
    """Replace values cleanly in a derived copy without turning missing numeric fees into 0."""
    work = df.copy()
    if column not in work.columns:
        return work, 0, ""

    if old_val == "<MISSING>":
        mask = work[column].isna() | (work[column].astype(str).str.strip() == "")
        # Guard against turning missing numeric entry_cost silently into "0"
        if column in {"entry_cost", "cost", "expected_footfall"} and str(new_val).strip() in {"0", "0.0"}:
            raise ValueError("Refusing to replace unknown fee/footfall directly with numeric 0; label 'Unknown' instead.")
        work[column] = work[column].astype(object)
        work.loc[mask, column] = new_val
        affected = int(mask.sum())
        code = f"df_out[{column!r}] = df[{column!r}].fillna({new_val!r})"
        return work, affected, code

    mask = work[column].astype(str) == old_val
    affected = int(mask.sum())
    work.loc[mask, column] = new_val
    code = f"df_out[{column!r}] = df[{column!r}].replace({old_val!r}, {new_val!r})"
    return work, affected, code


def evaluate_imputations_with_mask(
    df: pd.DataFrame,
    column: str,
    seed: int = 42,
    mask_frac: float = 0.25,
) -> Dict[str, Any]:
    """Audit missingness and evaluate deletion/mean/median/MLE via reproducible masking."""
    s = pd.to_numeric(df[column], errors="coerce")
    total = len(s)
    missing_cnt = int(s.isna().sum())
    observed = s.dropna()

    if len(observed) < 5:
        return {
            "ok": False,
            "reason": f"Column '{column}' has only {len(observed)} valid numeric values (< 5 required).",
            "total": total,
            "missing_cnt": missing_cnt,
        }

    mle_eligible = bool((observed > 0).all() and observed.nunique() >= 3)
    mle_reason = (
        "All observed values > 0 and non-constant; lognormal MLE exp(mean(log(x))) is mathematically defined."
        if mle_eligible
        else "MLE disabled: requires strictly positive (> 0), non-constant numeric values."
    )

    rng = np.random.default_rng(seed)
    n_mask = max(1, min(len(observed) - 1, int(round(len(observed) * mask_frac))))
    mask_pos = rng.choice(len(observed), size=n_mask, replace=False)
    train_vals = observed.drop(observed.index[mask_pos])
    test_vals = observed.iloc[mask_pos]

    mean_est = float(train_vals.mean())
    median_est = float(train_vals.median())
    mean_mae = float(np.mean(np.abs(test_vals - mean_est)))
    median_mae = float(np.mean(np.abs(test_vals - median_est)))

    obs_mean = float(observed.mean())
    obs_median = float(observed.median())
    rows = [
        {
            "Method": f"Listwise Deletion (n={len(observed)}/{total})",
            "Estimate": f"Mean={obs_mean:.2f} / Med={obs_median:.2f}",
            "Masked MAE": "N/A (drops nulls)",
            "Preserves Outliers?": "Drops incomplete rows",
        },
        {"Method": "Mean Imputation", "Estimate": round(mean_est, 2), "Masked MAE": round(mean_mae, 2), "Preserves Outliers?": "Sensitive"},
        {"Method": "Median Imputation", "Estimate": round(median_est, 2), "Masked MAE": round(median_mae, 2), "Preserves Outliers?": "Robust"},
    ]
    if mle_eligible:
        log_tr = np.log(train_vals[train_vals > 0])
        mle_med = float(np.exp(log_tr.mean()))
        mle_mae = float(np.mean(np.abs(test_vals - mle_med)))
        rows.append(
            {"Method": "Lognormal MLE Median exp(mu)", "Estimate": round(mle_med, 2), "Masked MAE": round(mle_mae, 2), "Preserves Outliers?": "Right-skew fit"}
        )

    return {
        "ok": True,
        "total": total,
        "observed_cnt": len(observed),
        "missing_cnt": missing_cnt,
        "seed": seed,
        "mask_size": n_mask,
        "mle_eligible": mle_eligible,
        "mle_reason": mle_reason,
        "comparison_df": pd.DataFrame(rows),
    }


def compute_discretization(
    df: pd.DataFrame,
    column: str,
    mode: str = "fixed",
    q_bins: int = 4,
) -> Dict[str, Any]:
    """Discretize a numeric series with explicit edges, ties check, and counts."""
    s = pd.to_numeric(df[column], errors="coerce").dropna()
    if len(s) == 0:
        return {"ok": False, "reason": f"No valid numeric rows in '{column}'."}
    if s.nunique() < 2:
        return {"ok": False, "reason": f"Column '{column}' is constant (value={s.iloc[0]}); binning is uninformative."}

    if mode == "fixed":
        if "cost" in column.lower():
            edges = [-0.01, 0.0, 100.0, 500.0, max(float(s.max()) + 1.0, 1000.0)]
            labels = ["Free (=0)", "Budget (0, 100]", "Moderate (100, 500]", "Premium (>500)"]
            binned = pd.cut(s, bins=edges, labels=labels, right=True)
            note = f"Fixed domain edges {edges}, right-closed `(a, b]`, unknowns excluded (n={len(s)})."
            code = f"pd.cut(df[{column!r}].dropna(), bins={edges!r}, labels={labels!r}, right=True)"
        else:
            binned, edges = pd.cut(s, bins=q_bins, retbins=True, right=True)
            note = f"Equal-width pd.cut across {q_bins} bins, edges={[round(float(e), 2) for e in edges]}."
            code = f"pd.cut(df[{column!r}].dropna(), bins={q_bins}, right=True)"
    else:
        binned, edges = pd.qcut(s, q=q_bins, duplicates="drop", retbins=True)
        note = f"Quantile pd.qcut(q={q_bins}, duplicates='drop'), actual bin count={len(edges)-1} due to ties."
        code = f"pd.qcut(df[{column!r}].dropna(), q={q_bins}, duplicates='drop')"

    counts = binned.value_counts().sort_index().reset_index()
    counts.columns = ["Bin Interval", "Row Count"]
    counts["Bin Interval"] = counts["Bin Interval"].astype(str)
    return {"ok": True, "counts_df": counts, "note": note, "code": code, "n_valid": len(s)}


def safe_verified_join(
    left_df: pd.DataFrame,
    right_df: pd.DataFrame,
    left_key: str,
    right_key: str,
    how: str = "inner",
    block_many_to_many: bool = True,
) -> Dict[str, Any]:
    """Perform key/cardinality-verified join blocking unexpected many-to-many explosion."""
    if left_df.empty or right_df.empty:
        return {"ok": False, "error": "Empty input table: cannot join when either table has 0 rows."}
    if left_key not in left_df.columns or right_key not in right_df.columns:
        return {"ok": False, "error": f"Invalid join key(s): '{left_key}' vs '{right_key}'."}

    l_valid = left_df[left_df[left_key].notna()]
    r_valid = right_df[right_df[right_key].notna()]
    l_nulls = int(left_df[left_key].isna().sum())
    r_nulls = int(right_df[right_key].isna().sum())

    l_unique = bool(l_valid[left_key].is_unique)
    r_unique = bool(r_valid[right_key].is_unique)
    if l_unique and r_unique:
        card = "1:1"
    elif l_unique and not r_unique:
        card = "1:many"
    elif not l_unique and r_unique:
        card = "many:1"
    else:
        card = "many:many"

    if card == "many:many" and block_many_to_many:
        return {
            "ok": False,
            "error": (
                f"Blocked many:many join (`{left_key}` not unique in left & `{right_key}` not unique in right) "
                "to prevent Cartesian row multiplication."
            ),
            "cardinality": card,
        }

    # Drop null keys before merging to prevent spurious NaN-to-NaN Cartesian joins
    merged = pd.merge(l_valid, r_valid, left_on=left_key, right_on=right_key, how=how, suffixes=("_left", "_right"))
    unmatched_left = len(set(l_valid[left_key].astype(str)) - set(r_valid[right_key].astype(str)))
    unmatched_right = len(set(r_valid[right_key].astype(str)) - set(l_valid[left_key].astype(str)))
    new_nulls = int(merged.isna().sum().sum()) - int(l_valid.isna().sum().sum())

    code = f"pd.merge(left_valid, right_valid, left_on={left_key!r}, right_on={right_key!r}, how={how!r})"
    return {
        "ok": True,
        "cardinality": card,
        "left_unique": l_unique,
        "right_unique": r_unique,
        "before_left": len(left_df),
        "before_right": len(right_df),
        "after_rows": len(merged),
        "left_key_nulls_dropped": l_nulls,
        "right_key_nulls_dropped": r_nulls,
        "unmatched_left_keys": unmatched_left,
        "unmatched_right_keys": unmatched_right,
        "new_nulls_created": max(0, new_nulls),
        "code": code,
        "merged_df": merged,
    }


def render_unit2_transformation_lab() -> None:
    """Interactive reversible Unit 2 workspace operating strictly on derived copies."""
    ka_inv = get_karnataka_inventory()
    ka_files = [item["file_name"] for item in ka_inv if item["format"] == "CSV"]

    c_src, c_rst = st.columns([2.2, 0.8], vertical_alignment="bottom")
    with c_src:
        sel_file = st.selectbox(
            "Raw Source Table (Read-Only Anchor)",
            ka_files,
            index=ka_files.index("karnataka_events_festivals.csv") if "karnataka_events_festivals.csv" in ka_files else 0,
            key="u2_source_file",
        )

    raw_df = load_karnataka_table(sel_file)
    if st.session_state.get("u2_loaded_file") != sel_file or "u2_working_df" not in st.session_state:
        st.session_state["u2_loaded_file"] = sel_file
        st.session_state["u2_working_df"] = raw_df.copy()
        st.session_state["u2_history"] = []
        st.session_state["u2_undo_stack"] = []

    with c_rst:
        if st.button("Reset to Raw Copy", use_container_width=True, key="u2_reset_btn"):
            st.session_state["u2_working_df"] = raw_df.copy()
            st.session_state["u2_history"] = []
            st.session_state["u2_undo_stack"] = []

    work_df: pd.DataFrame = st.session_state["u2_working_df"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Raw Rows (Untouched)", f"{len(raw_df):,}")
    m2.metric("Working Derived Rows", f"{len(work_df):,}", f"{len(work_df) - len(raw_df):+d}")
    m3.metric("Working Missing Cells", f"{int(work_df.isna().sum().sum()):,}", f"{int(work_df.isna().sum().sum()) - int(raw_df.isna().sum().sum()):+d}")
    m4.metric("Transform Steps", f"{len(st.session_state.get('u2_history', []))}")

    if st.session_state.get("u2_history"):
        with st.expander("How the Data Was Transformed (Step-by-Step Audit)", expanded=True):
            hist_rows = []
            for idx_h, item in enumerate(st.session_state["u2_history"], 1):
                if isinstance(item, dict):
                    hist_rows.append({"Step": idx_h, **item})
                else:
                    hist_rows.append({"Step": idx_h, "Operation": "Transform", "What We Did": str(item)})
            st.dataframe(pd.DataFrame(hist_rows), width="stretch", hide_index=True)

    sub1, sub2, sub3, sub4 = st.tabs([
        "A. Dedup & Replace (Reversible)",
        "B. Missingness & Imputation / MLE",
        "C. Discretization (Cut / Qcut)",
        "D. Cardinality-Checked Joins",
    ])

    with sub1:
        with st.expander("How Transformation Works (Simple Explanation & Equations)", expanded=False):
            st.markdown(
                "- **Isolated Copy Rule:** `W_0 = R.copy()` — all edits run on a working copy `W` so the raw table `R` on disk never changes.\n"
                "- **Deduplication:** Keeps the first or last row per unique key tuple $K$ and drops $\\Delta = |W_{\\text{before}}| - |W_{\\text{after}}|$ duplicates.\n"
                "- **Safe Replacement:** Maps exact target values (or `<MISSING>`) to a replacement label (`'Unknown'`), while refusing to replace missing fees/footfall with `0`."
            )

        col_l, col_r = st.columns(2)
        with col_l:
            st.markdown("**Deduplicate Working Copy**")
            key_cols = st.multiselect("Key columns (empty = full exact row dedup)", list(work_df.columns), key="u2_dedup_keys")
            keep_rule = st.radio("Keep rule", ["first", "last"], horizontal=True, key="u2_dedup_keep")
            if st.button("Apply Deduplication", key="u2_btn_dedup"):
                st.session_state["u2_undo_stack"].append(work_df.copy())
                before_nulls = int(work_df.isna().sum().sum())
                out_df, meta, code = apply_deduplication(work_df, key_cols or None, keep=keep_rule)
                after_nulls = int(out_df.isna().sum().sum())
                st.session_state["u2_working_df"] = out_df
                st.session_state["u2_history"].append({
                    "Operation": "Deduplicate",
                    "Rows (Before -> After)": f"{meta['before_rows']} -> {meta['after_rows']}",
                    "Nulls (Before -> After)": f"{before_nulls} -> {after_nulls}",
                    "What We Did": f"Removed {meta['removed']} duplicate row(s) keeping '{keep_rule}' (keys: {key_cols or 'all columns'})",
                    "Pandas Code": code,
                })
                work_df = out_df
                st.rerun()

        with col_r:
            st.markdown("**Safe Cell Replacement (Preserves Unknown Semantics)**")
            rep_col = st.selectbox("Column to clean", list(work_df.columns), key="u2_rep_col")
            rep_old = st.text_input("Value to replace (use `<MISSING>` for nulls)", "<MISSING>", key="u2_rep_old")
            rep_new = st.text_input("Replacement value", "Unknown", key="u2_rep_new")
            if st.button("Apply Replacement", key="u2_btn_rep"):
                try:
                    st.session_state["u2_undo_stack"].append(work_df.copy())
                    before_rows, before_nulls = len(work_df), int(work_df.isna().sum().sum())
                    out_df, aff, code = apply_safe_replacement(work_df, rep_col, rep_old, rep_new)
                    after_nulls = int(out_df.isna().sum().sum())
                    st.session_state["u2_working_df"] = out_df
                    st.session_state["u2_history"].append({
                        "Operation": "Replace",
                        "Rows (Before -> After)": f"{before_rows} -> {len(out_df)}",
                        "Nulls (Before -> After)": f"{before_nulls} -> {after_nulls}",
                        "What We Did": f"Replaced {aff} cell(s) in '{rep_col}' ('{rep_old}' -> '{rep_new}')",
                        "Pandas Code": code,
                    })
                    work_df = out_df
                    st.rerun()
                except ValueError as err:
                    st.session_state["u2_undo_stack"].pop()
                    st.error(str(err))

        u_c1, u_c2, u_c3, u_c4 = st.columns([0.9, 0.9, 1.0, 1.0])
        with u_c1:
            if st.button("Demo: Clean Missing Text", use_container_width=True, key="u2_demo_clean_btn", help="1-click demo: fills missing text cells in the first nullable non-fee column with 'Unknown'"):
                target_demo_col = next(
                    (
                        c for c in work_df.columns
                        if work_df[c].isna().any()
                        and not pd.api.types.is_numeric_dtype(work_df[c])
                        and c not in {"entry_cost", "cost", "expected_footfall", "ticket_price", "nightly_rate"}
                    ),
                    None,
                )
                if target_demo_col is None:
                    st.info("No nullable text column in this table — select a column on the right to clean.")
                else:
                    st.session_state["u2_undo_stack"].append(work_df.copy())
                    b_rows, b_nulls = len(work_df), int(work_df.isna().sum().sum())
                    out_df, aff, code = apply_safe_replacement(work_df, target_demo_col, "<MISSING>", "Unknown")
                    a_nulls = int(out_df.isna().sum().sum())
                    st.session_state["u2_working_df"] = out_df
                    st.session_state["u2_history"].append({
                        "Operation": "Demo Clean",
                        "Rows (Before -> After)": f"{b_rows} -> {len(out_df)}",
                        "Nulls (Before -> After)": f"{b_nulls} -> {a_nulls}",
                        "What We Did": f"Labeled {aff} missing cell(s) in '{target_demo_col}' as 'Unknown'",
                        "Pandas Code": code,
                    })
                    st.rerun()
        with u_c2:
            if st.button("Undo Last Step", disabled=not st.session_state.get("u2_undo_stack"), use_container_width=True, key="u2_undo_btn"):
                st.session_state["u2_working_df"] = st.session_state["u2_undo_stack"].pop()
                if st.session_state["u2_history"]:
                    st.session_state["u2_history"].pop()
                st.rerun()
        u_c3.download_button("Export Derived CSV", data=export_dataframe_to_csv(work_df), file_name=f"unit2_{sel_file}", mime="text/csv", use_container_width=True)
        u_c4.download_button("Export Derived Parquet", data=export_dataframe_to_parquet(work_df), file_name=f"unit2_{sel_file.replace('.csv','.parquet')}", mime="application/octet-stream", use_container_width=True)

        preview_n = int(st.session_state.get("table_page_size", 25))
        if not st.session_state.get("u2_history"):
            st.info("No transform applied yet — **Before (Raw)** and **After (Derived)** are identical (`df.copy()`). Apply Deduplication or Replacement above to see exact changes.")
        else:
            changed_cols = [
                c for c in raw_df.columns
                if c in work_df.columns and not raw_df[c].astype(str).equals(work_df[c].astype(str))
            ] if len(raw_df) == len(work_df) else []
            if len(raw_df) != len(work_df):
                st.success(f"**Exact Diff:** Row count changed from `{len(raw_df):,}` -> `{len(work_df):,}` (`{len(work_df) - len(raw_df):+d}` rows).")
            elif changed_cols:
                diff_rows = []
                for c in changed_cols:
                    b_s = raw_df[c].astype(str)
                    a_s = work_df[c].astype(str)
                    m = b_s != a_s
                    for r_idx in raw_df.index[m][:25]:
                        diff_rows.append({
                            "Row": int(r_idx) + 1,
                            "Column": c,
                            "Before (Raw)": "NaN" if pd.isna(raw_df.at[r_idx, c]) else str(raw_df.at[r_idx, c]),
                            "After (Derived)": "NaN" if pd.isna(work_df.at[r_idx, c]) else str(work_df.at[r_idx, c]),
                        })
                st.success(f"**Exact Diff:** `{len(diff_rows)}` cell(s) changed across column(s): `{', '.join(changed_cols)}`.")
                if diff_rows:
                    st.dataframe(pd.DataFrame(diff_rows), width="stretch", hide_index=True)
            else:
                st.info("Working copy matches raw values (no net cell differences).")

        cmp_b, cmp_a = st.columns(2)
        with cmp_b:
            st.markdown(f"**Before (Raw `{sel_file}`, {len(raw_df):,} rows)**")
            st.dataframe(raw_df.head(preview_n), width="stretch", hide_index=True)
        with cmp_a:
            st.markdown(f"**After (Derived Working Copy, {len(work_df):,} rows)**")
            st.dataframe(work_df.head(preview_n), width="stretch", hide_index=True)

    with sub2:
        with st.expander("Equations Used in Missing-Data Handling & MLE", expanded=True):
            st.latex(r"\bar{x}_{\text{Mean}} = \frac{1}{n}\sum_{i=1}^n x_i \qquad \text{Median}_{\text{MLE (Lognormal)}} = \exp\!\left(\frac{1}{n}\sum_{i=1}^n \ln(x_i)\right),\; x_i > 0 \qquad \text{MAE}_{\text{mask}} = \frac{1}{m}\sum_{j=1}^m |x_j - \hat{x}|")
        affected_rows = int(work_df.isna().any(axis=1).sum())
        st.caption(f"Missingness Audit: **{affected_rows:,} / {len(work_df):,}** rows contain at least one null (`NaN`), distinct from `'Unknown'` text labels.")
        null_df = pd.DataFrame([
            {
                "Column": c,
                "Null (NaN) Count": int(work_df[c].isna().sum()),
                "Missing (%)": round(float(work_df[c].isna().mean() * 100.0), 1),
                "Explicit 'Unknown' Labels": int((work_df[c].astype(str).str.strip().str.lower() == "unknown").sum()),
                "Dtype": str(work_df[c].dtype),
            }
            for c in work_df.columns
        ])
        st.dataframe(null_df, width="stretch", hide_index=True)

        num_cols = [c for c in work_df.columns if pd.api.types.is_numeric_dtype(work_df[c])]
        if num_cols:
            imp_c1, imp_c2 = st.columns([2.0, 1.0])
            with imp_c1:
                imp_col = st.selectbox(
                    "Numeric Variable for Deletion vs Mean vs Median vs MLE Study",
                    num_cols,
                    index=num_cols.index("expected_footfall") if "expected_footfall" in num_cols else 0,
                    key="u2_imp_col",
                )
            with imp_c2:
                imp_seed = int(st.number_input("Mask Seed", min_value=0, max_value=9999, value=42, step=1, key="u2_imp_seed"))
            res_imp = evaluate_imputations_with_mask(work_df, imp_col, seed=imp_seed, mask_frac=0.25)
            if not res_imp["ok"]:
                st.warning(res_imp["reason"])
            else:
                st.caption(
                    f"Seeded masking evaluation (`seed={res_imp['seed']}`, masked `{res_imp['mask_size']}` of `{res_imp['observed_cnt']}` observed values; "
                    f"`metric=MAE`; `{res_imp['missing_cnt']}` raw nulls kept unmarked). **MLE Status:** {res_imp['mle_reason']}"
                )
                st.dataframe(res_imp["comparison_df"], width="stretch", hide_index=True)
        else:
            st.info("No numeric columns available in this file for numeric imputation evaluation.")

    with sub3:
        st.caption("Discretization Equations: Fixed `pd.cut` partitions $(e_k, e_{k+1}]$ at domain thresholds; Quantile `pd.qcut` picks empirical $p$-quantiles $Q_p(x)$ so each bin holds $\\approx n/q$ rows (dropping duplicate edges on ties).")
        num_cols = [c for c in work_df.columns if pd.api.types.is_numeric_dtype(work_df[c])]
        if num_cols:
            b_col = st.selectbox("Column to Bin", num_cols, key="u2_bin_col")
            b_mode = st.radio("Binning Method", ["fixed", "quantile"], format_func=lambda x: "Fixed Domain Edges (pd.cut)" if x == "fixed" else "Quantile Bins (pd.qcut)", horizontal=True, key="u2_bin_mode")
            q_cnt = st.slider("Number of Bins", 2, 6, 4, key="u2_bin_q")
            bin_res = compute_discretization(work_df, b_col, mode=b_mode, q_bins=q_cnt)
            if not bin_res["ok"]:
                st.warning(bin_res["reason"])
            else:
                st.caption(f"{bin_res['note']} | Equivalent code: `{bin_res['code']}`")
                bc1, bc2 = st.columns([1.0, 1.3])
                with bc1:
                    st.dataframe(bin_res["counts_df"], width="stretch", hide_index=True)
                with bc2:
                    fig_b = px.bar(bin_res["counts_df"], x="Bin Interval", y="Row Count", color_discrete_sequence=["#365376"], title=f"Binned Distribution ({b_col}, n={bin_res['n_valid']})")
                    fig_b.update_layout(height=280, margin=dict(l=10, r=10, t=40, b=20))
                    apply_editorial_chart_theme(fig_b)
                    st.plotly_chart(fig_b, width="stretch")

    with sub4:
        st.caption("Join Cardinality Rule: `1:1`, `1:many`, and `many:1` preserve key semantics; `many:many` ($|L \\bowtie R| \\le |L| \\cdot |R|$) is blocked unless explicitly allowed to prevent row inflation.")
        join_presets = {
            "Attractions x Cities (many:1 on city_id)": ("karnataka_attractions_poi.csv", "karnataka_cities.csv", "city_id", "city_id", "left"),
            "Itinerary Stops x Attractions (many:1 on entity_id = poi_id)": ("karnataka_itinerary_stops.csv", "karnataka_attractions_poi.csv", "entity_id", "poi_id", "inner"),
            "Travel Legs x Cities (many:1 on city_name = name)": ("karnataka_travel_matrix.csv", "karnataka_cities.csv", "city_name", "name", "left"),
            "Unsafe Demo: Stops x Attractions on city_name (many:many blocked)": ("karnataka_itinerary_stops.csv", "karnataka_attractions_poi.csv", "city_name", "city_name", "inner"),
        }
        chosen_j = st.selectbox("Validated Karnataka Table Join", list(join_presets.keys()), key="u2_join_preset")
        how_j = st.radio("Join Type", ["inner", "left", "outer"], index=0, horizontal=True, key="u2_join_how")
        lf, rf, lk, rk, _ = join_presets[chosen_j]
        j_res = safe_verified_join(load_karnataka_table(lf), load_karnataka_table(rf), lk, rk, how=how_j)
        if not j_res["ok"]:
            st.error(j_res["error"])
        else:
            jm1, jm2, jm3, jm4 = st.columns(4)
            jm1.metric("Cardinality", j_res["cardinality"], f"Unique L:{j_res['left_unique']} / R:{j_res['right_unique']}")
            jm2.metric("Rows (Left -> After)", f"{j_res['before_left']} -> {j_res['after_rows']}")
            jm3.metric("Unmatched Keys (L / R)", f"{j_res['unmatched_left_keys']} / {j_res['unmatched_right_keys']}")
            jm4.metric("New Null Cells", f"{j_res['new_nulls_created']:,}")
            st.caption(f"Equivalent Pandas: `{j_res['code']}`")
            st.dataframe(j_res["merged_df"].head(15), width="stretch", hide_index=True)
