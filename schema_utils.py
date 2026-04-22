"""Dataset schema introspection for the 2D Spatial Agent.

Produces the richer upload metadata the frontend consumes:

- ``target_eligible_columns`` — continuous-only prediction targets
- ``categoricals`` — reconstructed one-hot groups
- ``column_groups`` — coarse topical groupings used by gap decomposition
- ``performance_class_column`` — ground-truth label column when present
"""

from __future__ import annotations

import re
from typing import Iterable, Optional

import numpy as np
import pandas as pd


# Meta columns that are never valid prediction targets.
_META_EXCLUDED = {"Well_X", "Well_Y", "Well_ID", "formation"}

# Legacy numeric proxies that get excluded from target dropdowns.
_LEGACY_TARGET_EXCLUDED = {"toc_content", "final_kpi"}


# Regex patterns for coarse column groups (lowercased match).
_GROUP_PATTERNS: dict[str, list[str]] = {
    "reservoir": [
        r"porosity", r"permeability", r"saturation", r"net_pay", r"thickness",
        r"reservoir_pressure", r"initial_pressure", r"bottom_hole_temperature",
        r"depth", r"water_cut", r"cumulative_production", r"skin",
        r"pressure_interference",
    ],
    "geomechanics": [
        r"brittleness", r"young", r"poisson", r"stress", r"fracture_gradient",
        r"minimum_horizontal_stress",
    ],
    "pvt": [
        r"oil_gravity", r"api_gravity", r"gas_oil_ratio", r"gor", r"viscosity",
        r"bubble_point", r"formation_volume", r"water_salinity",
    ],
    "completion": [
        r"lateral_length", r"number_of_stages", r"stage_count",
        r"proppant", r"fluid_injected", r"pumping_rate", r"cluster_spacing",
        r"completion_type", r"fracture_half_length", r"horizontal_length",
    ],
    "operations": [
        r"downtime", r"lift_efficiency", r"current_lift_type", r"lift_type",
        r"workover", r"choke_size", r"flow_assurance", r"operational_score",
        r"gas_lift", r"artificial_lift", r"injection_rate",
    ],
    "economics": [
        r"cost", r"price", r"npv", r"payback", r"breakeven",
        r"capex", r"opex", r"intervention_cost", r"oil_price",
    ],
    "quality_scores": [r"quality_score", r"quality_index"],
    "source_rock": [
        r"\btoc\b", r"kerogen", r"maturity", r"\bhi_", r"\bro_", r"vitrinite",
        r"source_rock_effectiveness", r"thermal_maturity",
    ],
    "kpi": [
        r"production_potential", r"final_kpi", r"estimated_ultimate_recovery",
        r"eur\b",
    ],
    "outcome": [
        r"current_oil_rate", r"post_intervention_oil_rate", r"capturable_upside",
        r"production_performance_class", r"observed_rate",
    ],
}


def _detect_one_hot_groups(df: pd.DataFrame) -> tuple[list[dict], set[str]]:
    """Find one-hot groups identified by ``Prefix__Level`` naming.

    Columns must be numeric-binary within the dataset to qualify.
    """
    grouped: dict[str, list[tuple[str, str]]] = {}
    for col in df.columns:
        if "__" not in col:
            continue
        prefix, _, level = col.rpartition("__")
        if not prefix or not level:
            continue
        grouped.setdefault(prefix, []).append((col, level))

    categoricals: list[dict] = []
    one_hot_cols: set[str] = set()

    for prefix, entries in grouped.items():
        if len(entries) < 2:
            continue
        col_names = [c for c, _ in entries]

        if not all(pd.api.types.is_numeric_dtype(df[c]) for c in col_names):
            continue

        # Treat as one-hot when each column is binary 0/1.
        is_binary = True
        for c in col_names:
            uniques = set(df[c].dropna().unique().tolist())
            numeric_uniques = {float(v) for v in uniques}
            if not numeric_uniques.issubset({0.0, 1.0}):
                is_binary = False
                break
        if not is_binary:
            continue

        categoricals.append({
            "name": prefix,
            "levels": [lvl for _, lvl in entries],
            "prefix": f"{prefix}__",
            "one_hot_columns": col_names,
        })
        one_hot_cols.update(col_names)

    categoricals.sort(key=lambda c: c["name"])
    return categoricals, one_hot_cols


def _is_binary(series: pd.Series) -> bool:
    try:
        uniques = set(series.dropna().unique().tolist())
        numeric = {float(v) for v in uniques}
        return numeric.issubset({0.0, 1.0}) and len(numeric) <= 2
    except Exception:
        return False


def _is_likely_kpi(col: str) -> bool:
    cl = col.lower()
    return bool(re.search(r"production_potential|final_kpi", cl))


def _target_eligible(df: pd.DataFrame, one_hot_cols: Iterable[str]) -> list[str]:
    one_hot_set = set(one_hot_cols)
    out: list[str] = []
    for c in df.columns:
        if c in _META_EXCLUDED or c in _LEGACY_TARGET_EXCLUDED or c in one_hot_set:
            continue
        if not pd.api.types.is_numeric_dtype(df[c]):
            continue
        if _is_binary(df[c]):
            continue
        out.append(c)
    return out


def _build_column_groups(
    columns: Iterable[str],
    one_hot_cols: set[str],
    categoricals: list[dict],
) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {g: [] for g in _GROUP_PATTERNS}

    def match_group(name: str) -> Optional[str]:
        low = name.lower()
        for gname, patterns in _GROUP_PATTERNS.items():
            if any(re.search(p, low) for p in patterns):
                return gname
        return None

    for col in columns:
        if col in one_hot_cols or col in _META_EXCLUDED:
            continue
        gname = match_group(col)
        if gname:
            groups[gname].append(col)

    # Categorical names (not individual levels) attach to their topical group too.
    for cat in categoricals:
        gname = match_group(cat["name"])
        if gname and cat["name"] not in groups[gname]:
            groups[gname].append(cat["name"])

    return groups


def _performance_class_column(
    columns: Iterable[str],
    categoricals: list[dict],
) -> Optional[str]:
    target = "production_performance_class"
    for c in columns:
        if c.lower() == target:
            return c
    for cat in categoricals:
        if cat["name"].lower() == target:
            return cat["name"]
    return None


def introspect_dataset(df: pd.DataFrame) -> dict:
    """Return the schema payload the FE expects on upload responses."""
    categoricals, one_hot_cols = _detect_one_hot_groups(df)
    return {
        "target_eligible_columns": _target_eligible(df, one_hot_cols),
        "categoricals": categoricals,
        "column_groups": _build_column_groups(df.columns, one_hot_cols, categoricals),
        "performance_class_column": _performance_class_column(df.columns, categoricals),
    }


def eval_active_rule(row: dict, rule: Optional[dict]) -> bool:
    """Evaluate an ``active_rule`` descriptor against a well row.

    Defaults to True when no rule is supplied or the referenced column is missing.
    """
    if not rule:
        return True
    col = rule.get("column")
    op = rule.get("op", ">")
    value = rule.get("value", 0)
    if col is None:
        return True
    raw = row.get(col)
    if raw is None:
        return True
    try:
        raw_n = float(raw)
        value_n = float(value)
    except (TypeError, ValueError):
        return True
    if op == ">":
        return raw_n > value_n
    if op == ">=":
        return raw_n >= value_n
    if op == "<":
        return raw_n < value_n
    if op == "<=":
        return raw_n <= value_n
    if op == "==":
        return raw_n == value_n
    if op == "!=":
        return raw_n != value_n
    return True
