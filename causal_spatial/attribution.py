"""
Local attribution on the causal RF trend (finite differences in feature space).

This is not PCM/CCM; ``method: rf_finite_diff_v1`` identifies the source.
PCM/CCM can reuse the same response keys with a different ``method``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_trend_local_slopes(
    trend_model,
    X_grid: pd.DataFrame,
    df_train: pd.DataFrame,
    feature_cols: list[str],
    feat_imp_sorted: list[dict],
    grid_nx: int,
    grid_ny: int,
    top_k: int = 8,
    di_effect_scores: dict | None = None,
) -> dict[str, Any]:
    """
    Centered finite-difference slope of RF trend w.r.t. each (top-K) feature,
    in original feature units: d(trend_pred)/d(feature_j) approximated on the grid.

    ``feat_imp_sorted``: list of {"feature": str, "importance": float}, highest first.
    ``di_effect_scores``: optional {feature: causal_effect} from Data Intervention.
        When provided, slopes are boosted proportionally to DI scores and dampened
        when the RF and DI disagree on causal direction.
    """
    order = [d["feature"] for d in feat_imp_sorted if d.get("feature") in feature_cols]
    selected: list[str] = []
    seen: set[str] = set()
    for name in order:
        if name in seen:
            continue
        seen.add(name)
        selected.append(name)
        if len(selected) >= top_k:
            break

    if not selected:
        return {
            "method": "rf_finite_diff_v1",
            "features": [],
            "delta": {},
            "values": {},
            "di_effect_scores": di_effect_scores or {},
        }

    deltas: dict[str, float] = {}
    raw_slopes: dict[str, np.ndarray] = {}

    for j in selected:
        col_vals = df_train[j].to_numpy(dtype=float)
        std = float(np.nanstd(col_vals))
        span = float(np.nanmax(col_vals) - np.nanmin(col_vals)) if len(col_vals) else 0.0
        delta = max(1e-9, 0.05 * std if std > 0 else (0.01 * span if span > 0 else 1e-6))
        deltas[j] = delta

        Xp = X_grid.copy()
        Xm = X_grid.copy()
        Xp[j] = Xp[j] + delta
        Xm[j] = Xm[j] - delta

        p_plus = trend_model.predict(Xp)
        p_minus = trend_model.predict(Xm)
        raw_slopes[j] = (p_plus - p_minus) / (2.0 * delta)

    if di_effect_scores:
        max_di = max((abs(v) for v in di_effect_scores.values()), default=1.0) or 1.0
        alpha = 0.3
        for j in selected:
            if j not in di_effect_scores:
                continue
            di_score = di_effect_scores[j]
            raw_slopes[j] = raw_slopes[j] * (1.0 + alpha * abs(di_score) / max_di)
            di_sign = np.sign(di_score) if di_score != 0 else 0
            rf_sign = np.sign(np.mean(raw_slopes[j]))
            if di_sign != 0 and rf_sign != 0 and di_sign != rf_sign:
                raw_slopes[j] *= 0.5

    values: dict[str, list[list[float]]] = {}
    for j in selected:
        arr = raw_slopes[j].reshape(grid_ny, grid_nx)
        values[j] = arr.tolist()

    return {
        "method": "rf_finite_diff_v1",
        "features": selected,
        "delta": deltas,
        "values": values,
        "di_effect_scores": di_effect_scores or {},
    }


def _bilinear_sample(Z: np.ndarray, xmin: float, xmax: float, ymin: float, ymax: float, x: float, y: float) -> float:
    """Z shape (ny, nx); row 0 = ymin, last row = ymax."""
    ny, nx = Z.shape
    if nx < 2 or ny < 2:
        return float("nan")
    if x < xmin or x > xmax or y < ymin or y > ymax:
        return float("nan")

    sx = (x - xmin) / (xmax - xmin) * (nx - 1)
    sy = (y - ymin) / (ymax - ymin) * (ny - 1)

    ix = int(np.floor(sx))
    iy = int(np.floor(sy))
    ix = int(np.clip(ix, 0, nx - 2))
    iy = int(np.clip(iy, 0, ny - 2))

    fx = sx - ix
    fy = sy - iy

    z00 = Z[iy, ix]
    z01 = Z[iy, ix + 1]
    z10 = Z[iy + 1, ix]
    z11 = Z[iy + 1, ix + 1]

    return float((1.0 - fx) * (1.0 - fy) * z00 + fx * (1.0 - fy) * z01 + (1.0 - fx) * fy * z10 + fx * fy * z11)


def sample_explore_ray(
    grid_bundle: dict[str, Any],
    origin_x: float,
    origin_y: float,
    azimuth_deg: float,
    n_samples: int,
    max_distance_m: float | None,
) -> dict[str, Any]:
    """
    Sample TOC, uncertainty, trend, and per-feature local slopes along a ray.

    ``azimuth_deg``: 0 = +X (Well_X increasing), 90 = +Y (Well_Y increasing), CCW.
    """
    xmin, xmax = grid_bundle["x_range"]
    ymin, ymax = grid_bundle["y_range"]
    if not (xmin <= origin_x <= xmax and ymin <= origin_y <= ymax):
        raise ValueError("Origin must lie inside the model grid extent.")

    toc = np.asarray(grid_bundle["toc"], dtype=float)
    unc = np.asarray(grid_bundle["uncertainty"], dtype=float)
    trend = np.asarray(grid_bundle["trend"], dtype=float)

    if max_distance_m is None or max_distance_m <= 0:
        max_distance_m = float(np.hypot(xmax - xmin, ymax - ymin))

    theta = np.radians(azimuth_deg)
    ux, uy = float(np.cos(theta)), float(np.sin(theta))

    slopes_meta = grid_bundle.get("trend_local_slopes") or {}
    feature_names: list[str] = list(slopes_meta.get("features") or [])
    feat_arrays: dict[str, np.ndarray] = {}
    raw_vals = slopes_meta.get("values") or {}
    for fname in feature_names:
        if fname in raw_vals:
            feat_arrays[fname] = np.asarray(raw_vals[fname], dtype=float)

    n = max(2, int(n_samples))
    distances: list[float] = []
    sample_points: list[dict[str, Any]] = []

    for i in range(n):
        t = max_distance_m * (i / (n - 1))
        wx = origin_x + t * ux
        wy = origin_y + t * uy

        if wx < xmin or wx > xmax or wy < ymin or wy > ymax:
            break

        distances.append(float(t))
        toc_v = _bilinear_sample(toc, xmin, xmax, ymin, ymax, wx, wy)
        unc_v = _bilinear_sample(unc, xmin, xmax, ymin, ymax, wx, wy)
        tr_v = _bilinear_sample(trend, xmin, xmax, ymin, ymax, wx, wy)

        fslopes: dict[str, float] = {}
        for fname, arr in feat_arrays.items():
            fslopes[fname] = _bilinear_sample(arr, xmin, xmax, ymin, ymax, wx, wy)

        sample_points.append(
            {
                "distance_m": float(t),
                "x": float(wx),
                "y": float(wy),
                "toc": toc_v,
                "uncertainty": unc_v,
                "trend": tr_v,
                "feature_slopes": fslopes,
            }
        )

    per_feature: dict[str, list[float]] = {f: [] for f in feature_names}
    toc_series: list[float] = []
    unc_series: list[float] = []
    trend_series: list[float] = []
    dist_series: list[float] = []

    for pt in sample_points:
        dist_series.append(pt["distance_m"])
        toc_series.append(pt["toc"])
        unc_series.append(pt["uncertainty"])
        trend_series.append(pt["trend"])
        for f in feature_names:
            per_feature[f].append(pt["feature_slopes"].get(f, float("nan")))

    return {
        "method": slopes_meta.get("method", "rf_finite_diff_v1"),
        "x_range": [float(xmin), float(xmax)],
        "y_range": [float(ymin), float(ymax)],
        "origin": {"x": float(origin_x), "y": float(origin_y)},
        "azimuth_deg": float(azimuth_deg),
        "max_distance_m": float(max_distance_m),
        "distances_m": dist_series,
        "toc": toc_series,
        "uncertainty": unc_series,
        "trend": trend_series,
        "per_feature": per_feature,
        "sample_points": sample_points,
    }
