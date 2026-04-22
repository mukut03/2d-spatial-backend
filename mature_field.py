"""Mature-field analytics endpoints for the 2D Spatial Agent.

Implements the five causal-advantage assets consumed by the FE:

1. ``gap_decomposition`` — additive per-well / grid contributions by column group.
2. ``quality_indices`` — normalized completion / production / operations indices.
3. ``performance_class_eval`` — precision@k of each model's candidate ranking
   vs. ``Production_Performance_Class``.
4. ``post_intervention_backtest`` — predicted vs. realized uplift on wells that
   already had an intervention.
5. ``intervention_portfolio`` — NPV-ranked shortlist with recommended tags.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import pandas as pd
import schema_utils


# ── Column-group defaults ─────────────────────────────────────────────────────

_DEFAULT_COMPLETION_COLS = [
    "Lateral_Length_m",
    "Number_of_Stages",
    "Proppant_Volume_t",
    "Fluid_Injected_m3",
    "Pumping_Rate_bpm",
]
_DEFAULT_COMPLETION_INVERT = ["Cluster_Spacing_m"]

_DEFAULT_OPERATIONS_COLS = ["Lift_Efficiency"]
_DEFAULT_OPERATIONS_INVERT = ["Downtime_pct", "Workover_Count_Last_3Y"]

_DEFAULT_RESERVOIR_COLS = [
    "Porosity",
    "Permeability_mD",
    "Net_Pay_Thickness_m",
    "Reservoir_Pressure_psi",
]

_PERFORMANCE_CLASS_PREFIX = "Production_Performance_Class__"
_GOOD_LEVELS = {"good", "high"}
_FAIR_LEVELS = {"fair", "medium"}


def _finite(x) -> Optional[float]:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(x):
        return None
    return x


def _mean(series: pd.Series) -> float:
    try:
        v = float(series.mean())
        return v if math.isfinite(v) else 0.0
    except Exception:
        return 0.0


def _cell_for_xy(wx: float, wy: float, grid: dict) -> tuple[int, int]:
    grid_nx = int(grid.get("grid_nx", 1))
    grid_ny = int(grid.get("grid_ny", 1))
    x_range = grid.get("x_range") or [0.0, 1.0]
    y_range = grid.get("y_range") or [0.0, 1.0]
    x_span = max(x_range[1] - x_range[0], 1e-9)
    y_span = max(y_range[1] - y_range[0], 1e-9)
    cx = int(round((wx - x_range[0]) / x_span * (grid_nx - 1)))
    cy = int(round((wy - y_range[0]) / y_span * (grid_ny - 1)))
    cx = max(0, min(grid_nx - 1, cx))
    cy = max(0, min(grid_ny - 1, cy))
    return cy, cx  # (row, col)


def _slope_at_cell(slope_grid, ri: int, ci: int) -> float:
    try:
        v = slope_grid[ri][ci]
        return float(v) if math.isfinite(float(v)) else 0.0
    except Exception:
        return 0.0


def _build_feature_to_group(column_groups: dict, categoricals: list) -> dict:
    feature_to_group: dict[str, str] = {}
    for group, feats in (column_groups or {}).items():
        for f in feats:
            feature_to_group[f] = group
    # Map one-hot columns to the group of their categorical parent.
    for cat in (categoricals or []):
        parent_group = feature_to_group.get(cat.get("name"))
        if not parent_group:
            continue
        for col in cat.get("one_hot_columns", []):
            feature_to_group.setdefault(col, parent_group)
    return feature_to_group


def _well_value(well: dict, col: str, df_mean: float) -> float:
    v = well.get(col)
    vv = _finite(v)
    return vv if vv is not None else df_mean


def _run_target_column(run: dict) -> str:
    cfg = run.get("config") or {}
    return cfg.get("target_column") or "Production_Potential_bopd"


def _run_current_column(run: dict) -> str:
    cfg = run.get("config") or {}
    return cfg.get("current_column") or "Current_Oil_Rate_bopd"


def _filter_by_active_rule(run: dict, wells: list[dict]) -> list[dict]:
    rule = run.get("active_rule") or {}
    if not rule:
        return wells
    filtered = [w for w in wells if schema_utils.eval_active_rule(w, rule)]
    return filtered if filtered else wells


# ── 1. Gap decomposition ──────────────────────────────────────────────────────

def compute_gap_decomposition(run: dict, df: pd.DataFrame) -> dict:
    """Per-well additive contribution of each column group to predicted KPI."""
    result = run.get("result", {}) or {}
    grid = result.get("grid", {}) or {}
    slopes_payload = grid.get("trend_local_slopes") or {}
    slope_features = slopes_payload.get("features") or []
    slope_values = slopes_payload.get("values") or {}

    column_groups = run.get("column_groups") or {}
    categoricals = run.get("categoricals") or []
    feature_to_group = _build_feature_to_group(column_groups, categoricals)

    field_means: dict[str, float] = {}
    for f in slope_features:
        if f in df.columns:
            field_means[f] = _mean(df[f])

    all_wells = (result.get("training_wells") or []) + (result.get("prediction_wells") or [])
    all_wells = _filter_by_active_rule(run, all_wells)

    wells_out: list[dict] = []
    group_feature_totals: dict[str, dict[str, float]] = {g: {} for g in column_groups}
    for well in all_wells:
        wx = _finite(well.get("well_x"))
        wy = _finite(well.get("well_y"))
        if wx is None or wy is None:
            continue
        ri, ci = _cell_for_xy(wx, wy, grid)
        groups_contrib: dict[str, float] = {g: 0.0 for g in column_groups}
        feature_contrib_by_group: dict[str, dict[str, float]] = {g: {} for g in column_groups}
        for fname in slope_features:
            slope_grid = slope_values.get(fname)
            if not slope_grid:
                continue
            slope = _slope_at_cell(slope_grid, ri, ci)
            if slope == 0.0:
                continue
            mean_val = field_means.get(fname, 0.0)
            val = _well_value(well, fname, mean_val)
            contrib = slope * (val - mean_val)
            group = feature_to_group.get(fname)
            if group and group in groups_contrib:
                groups_contrib[group] += contrib
                feature_contrib_by_group[group][fname] = feature_contrib_by_group[group].get(fname, 0.0) + contrib
                group_feature_totals[group][fname] = group_feature_totals[group].get(fname, 0.0) + abs(contrib)

        total_predicted = (
            _finite(well.get("target_predicted"))
            or _finite(well.get("toc_predicted"))
            or _finite(well.get("toc_predicted_full"))
            or 0.0
        )
        wells_out.append({
            "well_id": str(well.get("well_id")),
            "total_predicted": total_predicted,
            "groups": {g: float(v) for g, v in groups_contrib.items()},
            "top_drivers_by_group": {
                g: [
                    {"feature": f, "contribution": float(v)}
                    for f, v in sorted(fmap.items(), key=lambda kv: abs(kv[1]), reverse=True)[:3]
                ]
                for g, fmap in feature_contrib_by_group.items()
            },
        })

    field_hotspots = {
        g: [
            {"feature": f, "abs_contribution_sum": float(v)}
            for f, v in sorted(fmap.items(), key=lambda kv: kv[1], reverse=True)[:5]
        ]
        for g, fmap in group_feature_totals.items()
    }
    return {
        "wells": wells_out,
        "column_groups": list(column_groups.keys()),
        "field_hotspots_by_group": field_hotspots,
    }


# ── 2. Quality indices ────────────────────────────────────────────────────────

def _compose_index(df: pd.DataFrame, positive_cols, invert_cols, wells) -> tuple[dict, list[str]]:
    """Return (well_id → index_value, source_columns_actually_used)."""
    sources: list[str] = []
    ranges: dict[str, tuple[float, float]] = {}
    usable_positive: list[str] = []
    usable_invert: list[str] = []

    for c in positive_cols:
        if c in df.columns:
            vals = df[c].dropna()
            if len(vals) > 0 and vals.max() > vals.min():
                ranges[c] = (float(vals.min()), float(vals.max()))
                usable_positive.append(c)
                sources.append(c)
    for c in invert_cols:
        if c in df.columns:
            vals = df[c].dropna()
            if len(vals) > 0 and vals.max() > vals.min():
                ranges[c] = (float(vals.min()), float(vals.max()))
                usable_invert.append(c)
                sources.append(c)

    out: dict[str, float] = {}
    for well in wells:
        parts: list[float] = []
        for c in usable_positive:
            v = _finite(well.get(c))
            if v is None:
                continue
            lo, hi = ranges[c]
            span = max(hi - lo, 1e-9)
            parts.append((v - lo) / span)
        for c in usable_invert:
            v = _finite(well.get(c))
            if v is None:
                continue
            lo, hi = ranges[c]
            span = max(hi - lo, 1e-9)
            parts.append(1.0 - (v - lo) / span)
        if parts:
            out[str(well.get("well_id"))] = float(sum(parts) / len(parts))
    return out, sources


def _shipped_score_index(df: pd.DataFrame, col: str, wells) -> tuple[dict, list[str]]:
    if col not in df.columns:
        return {}, []
    vals = df[col].dropna()
    if len(vals) == 0:
        return {}, []
    vmin = float(vals.min())
    vmax = float(vals.max())
    if vmax <= vmin:
        return {}, []
    span = vmax - vmin
    out = {}
    for well in wells:
        v = _finite(well.get(col))
        if v is None:
            continue
        out[str(well.get("well_id"))] = float((v - vmin) / span)
    return out, [col]


def compute_quality_indices(run: dict, df: pd.DataFrame) -> dict:
    """Normalized indices per well, keyed by semantic name."""
    result = run.get("result", {}) or {}
    wells = (result.get("training_wells") or []) + (result.get("prediction_wells") or [])
    wells = _filter_by_active_rule(run, wells)
    current_col = _run_current_column(run)
    target_col = _run_target_column(run)

    # Completion index — prefer pre-computed score
    completion_map, completion_sources = _shipped_score_index(df, "Completion_Quality_Score", wells)
    if not completion_map:
        completion_map, completion_sources = _compose_index(
            df, _DEFAULT_COMPLETION_COLS, _DEFAULT_COMPLETION_INVERT, wells,
        )

    # Operations index — prefer pre-computed score
    ops_map, ops_sources = _shipped_score_index(df, "Operational_Quality_Score", wells)
    if not ops_map:
        ops_map, ops_sources = _compose_index(
            df, _DEFAULT_OPERATIONS_COLS, _DEFAULT_OPERATIONS_INVERT, wells,
        )

    # Reservoir quality index — prefer geology score
    rq_map, rq_sources = _shipped_score_index(df, "Geology_Quality_Score", wells)
    if not rq_map:
        rq_map, rq_sources = _compose_index(df, _DEFAULT_RESERVOIR_COLS, [], wells)

    # Production index — normalized Current_Oil_Rate_bopd
    prod_map, prod_sources = _shipped_score_index(df, current_col, wells)

    # Gap ratio — Current / Production_Potential
    gap_map: dict[str, float] = {}
    if current_col in df.columns and target_col in df.columns:
        for well in wells:
            cur = _finite(well.get(current_col))
            pot = _finite(well.get(target_col))
            if cur is not None and pot and pot > 0:
                gap_map[str(well.get("well_id"))] = float(cur / pot)

    per_well = []
    well_ids = {str(w.get("well_id")) for w in wells}
    for wid in well_ids:
        indices = {}
        if wid in completion_map:
            indices["completion"] = completion_map[wid]
        if wid in ops_map:
            indices["operations"] = ops_map[wid]
        if wid in rq_map:
            indices["reservoir_quality"] = rq_map[wid]
        if wid in prod_map:
            indices["production"] = prod_map[wid]
        if wid in gap_map:
            indices["gap_ratio"] = gap_map[wid]
        per_well.append({"well_id": wid, "indices": indices})

    index_meta = {
        "completion": {
            "source_columns": completion_sources,
            "direction": "higher_is_better",
            "threshold_suggested": 0.5,
        },
        "operations": {
            "source_columns": ops_sources,
            "direction": "higher_is_better",
            "threshold_suggested": 0.5,
        },
        "reservoir_quality": {
            "source_columns": rq_sources,
            "direction": "higher_is_better",
            "threshold_suggested": 0.5,
        },
        "production": {
            "source_columns": prod_sources,
            "direction": "higher_is_better",
            "threshold_suggested": 0.5,
        },
        "gap_ratio": {
            "source_columns": [current_col, target_col],
            "direction": "lower_is_worse",
            "threshold_suggested": 0.85,
        },
    }

    return {"wells": per_well, "index_meta": index_meta}


# ── 3. Performance-class evaluation ───────────────────────────────────────────

def _reconstruct_performance_class(well: dict, df: pd.DataFrame) -> Optional[str]:
    # Direct column first
    if "Production_Performance_Class" in df.columns:
        raw = well.get("Production_Performance_Class")
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    # Then one-hot
    for col in df.columns:
        if col.startswith(_PERFORMANCE_CLASS_PREFIX):
            if _finite(well.get(col)) == 1.0:
                return col[len(_PERFORMANCE_CLASS_PREFIX):]
    return None


def _precision_at_k(sorted_wells: list, classes: dict[str, str], k: int) -> float:
    if not sorted_wells or k <= 0:
        return 0.0
    top = sorted_wells[:k]
    hits = 0
    for wid in top:
        cls = (classes.get(wid) or "").lower()
        if cls in _GOOD_LEVELS or cls in _FAIR_LEVELS:
            hits += 1
    return float(hits / min(k, len(top)))


def _ndcg(sorted_wells: list, classes: dict[str, str], k: int) -> float:
    def gain(cls: str) -> float:
        low = (cls or "").lower()
        if low in _GOOD_LEVELS:
            return 2.0
        if low in _FAIR_LEVELS:
            return 1.0
        return 0.0
    gains = [gain(classes.get(w, "")) for w in sorted_wells[:k]]
    dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
    ideal = sorted(
        [gain(classes.get(w, "")) for w in sorted_wells],
        reverse=True,
    )[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal)) or 1.0
    return float(dcg / idcg) if idcg > 0 else 0.0


def _rank_by(wells: list, key: str) -> list[str]:
    def score(w):
        return _finite(w.get(key)) if _finite(w.get(key)) is not None else -math.inf
    ordered = sorted(wells, key=score, reverse=True)
    return [str(w.get("well_id")) for w in ordered]


def compute_performance_class_eval(
    run: dict,
    df: pd.DataFrame,
    k_values: Optional[list[int]] = None,
) -> dict:
    k_values = k_values or [5, 10, 20]
    result = run.get("result", {}) or {}
    wells = (result.get("training_wells") or []) + (result.get("prediction_wells") or [])
    wells = _filter_by_active_rule(run, wells)
    if not wells:
        return {"models": {}, "k_values": k_values, "note": "no wells"}

    classes: dict[str, str] = {}
    for w in wells:
        c = _reconstruct_performance_class(w, df)
        if c is not None:
            classes[str(w.get("well_id"))] = c
    if not classes:
        return {"models": {}, "k_values": k_values, "note": "no performance class labels"}

    # Candidate key per model variant.
    model_keys = {
        "full": ["target_predicted", "toc_predicted", "toc_predicted_full"],
        "rf_only": ["target_predicted_rf_only", "toc_predicted_rf_only", "trend"],
        "no_causal": ["target_predicted_no_causal", "toc_predicted_no_causal"],
    }

    models_out: dict[str, dict] = {}
    for model, keys in model_keys.items():
        chosen_key = next((k for k in keys if any(k in w for w in wells)), keys[0])
        ranking = _rank_by(wells, chosen_key)
        metrics = {}
        for k in k_values:
            metrics[f"precision_at_{k}"] = _precision_at_k(ranking, classes, k)
            metrics[f"ndcg_at_{k}"] = _ndcg(ranking, classes, k)
            top = ranking[:k]
            metrics[f"top_{k}_good_hit_rate"] = (
                sum(1 for w in top if (classes.get(w) or "").lower() in _GOOD_LEVELS) / max(len(top), 1)
            )
        models_out[model] = metrics

    return {"models": models_out, "k_values": k_values, "labeled_wells": len(classes)}


# ── 4. Post-intervention back-test ────────────────────────────────────────────

def compute_post_intervention_backtest(run: dict, df: pd.DataFrame) -> dict:
    """Predicted vs. realized uplift for wells with a known post-intervention rate."""
    result = run.get("result", {}) or {}
    grid = result.get("grid", {}) or {}
    slopes_payload = grid.get("trend_local_slopes") or {}
    slope_features = slopes_payload.get("features") or []
    slope_values = slopes_payload.get("values") or {}
    column_groups = run.get("column_groups") or {}

    operational_cols = set(column_groups.get("operations", []) or [])
    completion_cols = set(column_groups.get("completion", []) or [])
    actionable_cols = operational_cols | completion_cols

    post_col = "Post_Intervention_Oil_Rate_bopd"
    cur_col = _run_current_column(run)

    if post_col not in df.columns or cur_col not in df.columns:
        return {"wells": [], "rmse": None, "r2": None, "note": "post-intervention columns missing"}

    wells = (result.get("training_wells") or []) + (result.get("prediction_wells") or [])
    wells = _filter_by_active_rule(run, wells)

    field_means = {
        f: _mean(df[f]) for f in slope_features if f in df.columns
    }

    preds: list[float] = []
    actuals: list[float] = []
    wells_out: list[dict] = []

    for well in wells:
        post = _finite(well.get(post_col))
        cur = _finite(well.get(cur_col))
        if post is None or cur is None:
            continue
        actual_uplift = post - cur
        wx = _finite(well.get("well_x"))
        wy = _finite(well.get("well_y"))
        if wx is None or wy is None:
            continue
        ri, ci = _cell_for_xy(wx, wy, grid)

        # Treat the well's features as post-intervention; compare against field mean.
        predicted_uplift = 0.0
        features_used: list[str] = []
        for fname in slope_features:
            if actionable_cols and fname not in actionable_cols:
                continue
            slope_grid = slope_values.get(fname)
            if not slope_grid:
                continue
            slope = _slope_at_cell(slope_grid, ri, ci)
            if slope == 0.0:
                continue
            mean_val = field_means.get(fname, 0.0)
            val = _well_value(well, fname, mean_val)
            predicted_uplift += slope * (val - mean_val)
            features_used.append(fname)

        preds.append(predicted_uplift)
        actuals.append(actual_uplift)
        wells_out.append({
            "well_id": str(well.get("well_id")),
            "predicted_uplift": float(predicted_uplift),
            "actual_uplift": float(actual_uplift),
            "features_used": features_used[:10],
        })

    if not preds:
        return {"wells": [], "rmse": None, "r2": None, "note": "no post-intervention rows matched"}

    arr_p = np.array(preds, dtype=float)
    arr_a = np.array(actuals, dtype=float)
    rmse = float(np.sqrt(np.mean((arr_p - arr_a) ** 2)))
    ss_res = float(np.sum((arr_p - arr_a) ** 2))
    ss_tot = float(np.sum((arr_a - arr_a.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else None

    return {"wells": wells_out, "rmse": rmse, "r2": r2}


# ── 5. Intervention portfolio ─────────────────────────────────────────────────

_DEFAULT_OIL_PRICE = 75.0
_DEFAULT_DISCOUNT = 0.10
_DEFAULT_FORECAST_YEARS = 3


def _econ_inputs(well: dict, df: pd.DataFrame) -> tuple[float, float]:
    cost = _finite(well.get("Intervention_Cost_usd")) or 250_000.0
    price = _finite(well.get("Oil_Price_Assumption_usd_per_bbl")) or _DEFAULT_OIL_PRICE
    return cost, price


def _dominant_negative_group(groups_contrib: dict) -> Optional[str]:
    if not groups_contrib:
        return None
    ordered = sorted(groups_contrib.items(), key=lambda kv: kv[1])
    worst = ordered[0]
    if worst[1] >= 0:
        return None
    return worst[0]


def _intervention_tag(
    well: dict,
    groups_contrib: dict,
    indices: dict,
    df_cols: set,
    current_col: str,
    target_col: str,
) -> str:
    cur = _finite(well.get(current_col))
    pot = _finite(well.get(target_col))

    if cur is not None and cur == 0:
        return "reactivate"

    dominant_neg = _dominant_negative_group(groups_contrib)
    if dominant_neg == "operations":
        return "workover"
    if dominant_neg == "completion":
        return "refrac"

    # Lift-change heuristic: Rod Pump + operations weakness.
    for col in df_cols:
        if col == "Current_Lift_Type__Rod Pump" or col.lower() == "current_lift_type__rod_pump":
            if _finite(well.get(col)) == 1.0 and (indices.get("operations", 1.0) < 0.4):
                return "lift_change"

    if indices.get("completion", 0.5) < 0.3 and (pot is not None and pot > 0):
        return "refrac"

    if pot is not None and cur is not None and pot > 0 and cur / pot < 0.3:
        return "drop"

    return "monitor"


def compute_intervention_portfolio(
    run: dict,
    df: pd.DataFrame,
    gap_decomp: dict,
    quality_indices: dict,
) -> dict:
    result = run.get("result", {}) or {}
    wells = (result.get("training_wells") or []) + (result.get("prediction_wells") or [])
    wells = _filter_by_active_rule(run, wells)
    current_col = _run_current_column(run)
    target_col = _run_target_column(run)

    decomp_lookup = {w["well_id"]: w for w in (gap_decomp.get("wells") or [])}
    index_lookup = {w["well_id"]: w.get("indices", {}) for w in (quality_indices.get("wells") or [])}
    df_cols = set(df.columns)

    entries: list[dict] = []
    for well in wells:
        wid = str(well.get("well_id"))
        cost, price = _econ_inputs(well, df)
        cur = _finite(well.get(current_col)) or 0.0
        pot = _finite(well.get(target_col)) or 0.0
        predicted_uplift = max(pot - cur, 0.0)
        annual_uplift_dollars = predicted_uplift * 365.0 * price

        npv = -cost
        for y in range(1, _DEFAULT_FORECAST_YEARS + 1):
            npv += annual_uplift_dollars / ((1.0 + _DEFAULT_DISCOUNT) ** y)

        payback_months = None
        if annual_uplift_dollars > 0:
            payback_months = float((cost / annual_uplift_dollars) * 12.0)

        groups_contrib = (decomp_lookup.get(wid) or {}).get("groups", {})
        indices = index_lookup.get(wid, {})
        tag = _intervention_tag(well, groups_contrib, indices, df_cols, current_col, target_col)

        confidence = _finite(well.get("confidence"))
        if confidence is None:
            unc = _finite(well.get("uncertainty"))
            confidence = 1.0 - min(max(unc or 0.5, 0.0), 1.0)

        entries.append({
            "well_id": wid,
            "intervention_type": tag,
            "predicted_uplift_bopd": float(predicted_uplift),
            "intervention_cost_usd": float(cost),
            "oil_price_usd_per_bbl": float(price),
            "annual_uplift_usd": float(annual_uplift_dollars),
            "payback_months": payback_months,
            "npv_3yr_usd": float(npv),
            "confidence": float(confidence),
            "well_x": _finite(well.get("well_x")),
            "well_y": _finite(well.get("well_y")),
        })

    entries.sort(key=lambda e: e["npv_3yr_usd"], reverse=True)

    return {
        "wells": entries,
        "assumptions": {
            "oil_price_default_usd_per_bbl": _DEFAULT_OIL_PRICE,
            "discount_rate": _DEFAULT_DISCOUNT,
            "forecast_years": _DEFAULT_FORECAST_YEARS,
            "current_column": current_col,
            "target_column": target_col,
        },
    }
