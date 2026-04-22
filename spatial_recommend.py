"""
Heuristic new-well siting for 2D spatial runs.

Kept in sync with parabole-hypothesis-validation-backend
services/agents/spatial_toc_prediction.py (recommend_wells + _grid_min_max_norm).
"""


def _grid_min_max_norm(values_2d):
    flat = []
    for row in values_2d or []:
        for v in row:
            if v is not None and isinstance(v, (int, float)) and not (v != v):  # not NaN
                flat.append(float(v))
    if not flat:
        return 0.0, 1.0, lambda vv: 0.5
    lo, hi = min(flat), max(flat)

    def norm(vv):
        if vv is None or not isinstance(vv, (int, float)) or vv != vv:
            return 0.5
        if hi <= lo:
            return 0.5
        return (float(vv) - lo) / (hi - lo)

    return lo, hi, norm


def recommend_wells(run: dict, body: dict):
    """
    Rank new well locations from completed grid outputs (heuristic siting).

    Args:
        run: A completed run dict with run["result"]["grid"] and well lists.
        body: Request payload (same keys as SpatialRecommendWellsRequest in the main API).

    Raises:
        ValueError: Same conditions as werkzeug BadRequest in the Flask service.
    """
    g = run["result"]["grid"]
    tw = run["result"]["training_wells"]
    pw = run["result"].get("prediction_wells") or []
    wells = list(tw) + list(pw)

    ranking_surface = (body.get("ranking_surface") or "toc").lower()
    if ranking_surface not in ("toc", "trend", "no_causal"):
        raise ValueError(
            "ranking_surface must be one of: toc, trend, no_causal"
        )

    primary_key = {"toc": "toc", "trend": "trend", "no_causal": "no_causal"}[
        ranking_surface
    ]
    unc_key = {
        "toc": "uncertainty",
        "trend": "uncertainty_rf_only",
        "no_causal": "uncertainty_no_causal",
    }[ranking_surface]

    n_wells = int(body.get("n_wells", 5))
    w_primary = float(body.get("w_primary", 1.0))
    w_unc = float(body.get("w_unc", 0.0))
    w_trend = float(body.get("w_trend", 0.0))
    exclusion_mult = float(body.get("exclusion_mult", 2.0))
    spacing_mult = float(body.get("spacing_mult", 3.0))
    max_unc_norm = float(body.get("max_unc_norm", 1.0))

    primary = g[primary_key]
    unc_grid = g[unc_key]
    nx = int(g["grid_nx"])
    ny = int(g["grid_ny"])

    use_trend = ranking_surface == "toc" and w_trend > 0
    trend_vals = g["trend"] if use_trend else None

    if not wells:
        raise ValueError("No wells available to define map bounds.")

    xs = [float(w["well_x"]) for w in wells]
    ys = [float(w["well_y"]) for w in wells]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    dx = (max_x - min_x) / max(nx - 1, 1)
    dy = (max_y - min_y) / max(ny - 1, 1)
    cell_d = (dx * dx + dy * dy) ** 0.5
    exclusion_r = cell_d * exclusion_mult
    min_sep = cell_d * spacing_mult

    _, _, norm_p = _grid_min_max_norm(primary)
    _, _, norm_u = _grid_min_max_norm(unc_grid)
    _, _, norm_t = (
        _grid_min_max_norm(trend_vals)
        if trend_vals
        else (0, 1, lambda _v: 0.0)
    )

    candidates = []
    for ri in range(ny):
        for ci in range(nx):
            x = min_x + (ci + 0.5) * dx
            y = min_y + (ri + 0.5) * dy
            near = False
            for w in wells:
                d2 = (float(w["well_x"]) - x) ** 2 + (float(w["well_y"]) - y) ** 2
                if d2 < exclusion_r * exclusion_r:
                    near = True
                    break
            if near:
                continue

            pv = primary[ri][ci]
            uv = unc_grid[ri][ci]
            tv = trend_vals[ri][ci] if trend_vals else None

            n_p = norm_p(pv)
            n_u = norm_u(uv) if uv is not None else 0.0
            n_tr = norm_t(tv) if tv is not None else 0.0
            if max_unc_norm < 1.0 and n_u > max_unc_norm:
                continue

            score = w_primary * n_p - w_unc * n_u + w_trend * n_tr
            candidates.append(
                {
                    "ri": ri,
                    "ci": ci,
                    "x": x,
                    "y": y,
                    "primary": float(pv) if pv is not None else None,
                    "unc": float(uv) if uv is not None else None,
                    "trend": float(tv) if tv is not None else None,
                    "n_primary": n_p,
                    "n_unc": n_u,
                    "n_trend": n_tr,
                    "score": score,
                }
            )

    candidates.sort(key=lambda c: c["score"], reverse=True)

    out = []
    for p in candidates:
        too_close = any(
            (o["x"] - p["x"]) ** 2 + (o["y"] - p["y"]) ** 2 < min_sep * min_sep
            for o in out
        )
        if too_close:
            continue
        out.append(p)
        if len(out) >= n_wells:
            break

    for i, row in enumerate(out):
        row["rank"] = i + 1

    return {
        "recommendations": out,
        "meta": {
            "ranking_surface": ranking_surface,
            "n_wells_requested": n_wells,
            "n_wells_returned": len(out),
            "weights": {
                "w_primary": w_primary,
                "w_unc": w_unc,
                "w_trend": w_trend,
            },
            "exclusion_mult": exclusion_mult,
            "spacing_mult": spacing_mult,
            "max_unc_norm": max_unc_norm,
        },
    }
