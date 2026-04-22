"""
2D TOC Spatial Prediction Pipeline
===================================
Extracted from causal_detrend_residual_kriging_gp_bayesian_2d.py

Exposes a single run() function that accepts a dataframe + config
and returns all results needed by the frontend API.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from scipy.spatial.distance import cdist
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern, WhiteKernel, ConstantKernel as C
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from causal_spatial.attribution import compute_trend_local_slopes

DEFAULT_TARGET_COL = "TOC"
X_COL = "Well_X"
Y_COL = "Well_Y"
_BASE_EXCLUDED = {X_COL, Y_COL, "Well_ID", "toc_content", "final_kpi"}
JITTER = 1e-9


# ── Variogram helpers ──────────────────────────────────────────────────────────

def empirical_variogram_2d(coords, residuals, n_bins=16):
    D = cdist(coords, coords, metric="euclidean")
    dR = residuals[:, None] - residuals[None, :]
    G = 0.5 * dR ** 2
    iu = np.triu_indices(len(coords), k=1)
    h, g = D[iu], G[iu]
    max_dist = np.percentile(h, 90)
    mask = h <= max_dist
    h, g = h[mask], g[mask]
    bins = np.linspace(0, max_dist, n_bins + 1)
    bin_centers = 0.5 * (bins[:-1] + bins[1:])
    gamma_hat = np.full(n_bins, np.nan)
    counts = np.zeros(n_bins, dtype=int)
    for i in range(n_bins):
        m = (h >= bins[i]) & (h < bins[i + 1])
        counts[i] = int(np.sum(m))
        if counts[i] > 0:
            gamma_hat[i] = float(np.mean(g[m]))
    keep = ~np.isnan(gamma_hat)
    return bin_centers[keep], gamma_hat[keep], counts[keep]


def spherical_variogram(h, nugget, sill, vrange):
    h = np.asarray(h, dtype=float)
    a = max(float(vrange), 1e-12)
    ratio = h / a
    inside = nugget + sill * (1.5 * ratio - 0.5 * ratio ** 3)
    outside = nugget + sill
    return np.where(h <= a, inside, outside)


def fit_spherical_variogram(h, gamma_hat):
    h, gamma_hat = np.asarray(h, dtype=float), np.asarray(gamma_hat, dtype=float)
    gmax = max(float(np.max(gamma_hat)), 1e-6)
    hmax = max(float(np.max(h)), 1e-6)
    nugget_grid = np.linspace(0.0, max(gmax * 0.4, 1e-6), 18)
    sill_grid = np.linspace(max(gmax * 0.3, 1e-6), max(gmax * 2.0, 1e-6), 28)
    range_grid = np.linspace(max(hmax * 0.15, 1e-6), hmax, 30)
    weights = 1.0 / np.maximum(h, np.percentile(h, 15))
    weights /= weights.sum()
    best, best_err = None, np.inf
    for nugget in nugget_grid:
        for sill in sill_grid:
            for vrange in range_grid:
                pred = spherical_variogram(h, nugget, sill, vrange)
                err = float(np.sum(weights * (pred - gamma_hat) ** 2))
                if err < best_err:
                    best_err = err
                    best = (float(nugget), float(sill), float(vrange))
    return best


# ── Kriging ────────────────────────────────────────────────────────────────────

def covariance_from_variogram(h, nugget, sill, vrange):
    return (nugget + sill) - spherical_variogram(h, nugget, sill, vrange)


def ordinary_kriging_2d(coords_train, residuals_train, coords_query, nugget, sill, vrange):
    coords_train = np.asarray(coords_train, dtype=float)
    residuals_train = np.asarray(residuals_train, dtype=float).reshape(-1)
    coords_query = np.asarray(coords_query, dtype=float)
    n = len(coords_train)
    K = covariance_from_variogram(cdist(coords_train, coords_train), nugget, sill, vrange)
    K += np.eye(n) * JITTER
    A = np.zeros((n + 1, n + 1))
    A[:n, :n] = K
    A[:n, n] = 1.0
    A[n, :n] = 1.0
    means = np.zeros(len(coords_query))
    variances = np.zeros(len(coords_query))
    for i, q in enumerate(coords_query):
        hq = cdist(coords_train, q.reshape(1, -1)).reshape(-1)
        k = covariance_from_variogram(hq, nugget, sill, vrange)
        b = np.zeros(n + 1)
        b[:n] = k
        b[n] = 1.0
        sol = np.linalg.solve(A, b)
        w, mu = sol[:n], sol[n]
        means[i] = np.dot(w, residuals_train)
        variances[i] = max((nugget + sill) - np.dot(w, k) - mu, 1e-12)
    return means, variances


# ── IDW feature interpolation ──────────────────────────────────────────────────

def idw_interpolate_feature(coords_train, values_train, coords_query, power=2.0, eps=1e-12):
    D = cdist(coords_query, coords_train)
    W = 1.0 / np.maximum(D, eps) ** power
    W /= W.sum(axis=1, keepdims=True)
    return W @ values_train


# ── Main pipeline ──────────────────────────────────────────────────────────────

def run(df: pd.DataFrame, grid_nx: int = 80, grid_ny: int = 70,
        df_predict: pd.DataFrame = None, feature_cols=None,
        target_col: str = None, di_effect_scores: dict = None) -> dict:
    """
    Run the full 2D spatial prediction pipeline.

    Parameters
    ----------
    df           : Training wells DataFrame with at least Well_X, Well_Y, <target> columns
    grid_nx      : number of grid columns
    grid_ny      : number of grid rows
    df_predict   : Optional hold-out / prediction wells DataFrame (same schema as df)
    feature_cols : Explicit list of feature column names (e.g. from Data Intervention).
                   When None, auto-detect all numeric non-excluded columns.
    target_col   : Name of the target column to predict. Defaults to "TOC".
    di_effect_scores : Optional dict {feature_name: causal_effect_score} from Data Intervention.
                       Used to pre-weight features and blend into attribution slopes.

    Returns
    -------
    dict with keys: grid, accuracy, training_wells, prediction_wells, variogram
    """
    TARGET_COL = target_col or DEFAULT_TARGET_COL
    EXCLUDED_COLS = _BASE_EXCLUDED | {TARGET_COL}

    required = {TARGET_COL, X_COL, Y_COL}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    coords = df[[X_COL, Y_COL]].to_numpy(dtype=float)
    y = df[TARGET_COL].to_numpy(dtype=float)

    if feature_cols is not None:
        missing_cols = [c for c in feature_cols if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Feature columns not found in data: {missing_cols}")
        non_numeric = [c for c in feature_cols if not pd.api.types.is_numeric_dtype(df[c])]
        if non_numeric:
            raise ValueError(f"Feature columns are not numeric: {non_numeric}")
    else:
        all_candidate_cols = [c for c in df.columns if c not in EXCLUDED_COLS]
        feature_cols = [c for c in all_candidate_cols if pd.api.types.is_numeric_dtype(df[c])]

    if not feature_cols:
        raise ValueError("No numeric predictor columns found for causal de-trending.")

    X = df[feature_cols].copy()

    di_weights = None
    if di_effect_scores:
        scores = np.array([abs(di_effect_scores.get(c, 0.0)) for c in feature_cols])
        if scores.max() > 0:
            di_weights = 1.0 + scores / scores.max()  # range [1, 2]
            X = X * di_weights

    # Step 1 — Causal trend model (Random Forest)
    trend_model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("rf", RandomForestRegressor(
            n_estimators=600, min_samples_leaf=2, random_state=42, n_jobs=-1
        )),
    ])
    trend_model.fit(X, y)
    trend_mean_obs = trend_model.predict(X)

    rf = trend_model.named_steps["rf"]
    X_proc = trend_model.named_steps["scaler"].transform(
        trend_model.named_steps["imputer"].transform(X)
    )
    tree_preds_obs = np.column_stack([t.predict(X_proc) for t in rf.estimators_])
    trend_var_obs = np.maximum(tree_preds_obs.var(axis=1, ddof=1), 1e-10)

    # Step 2 — Residuals
    residuals = y - trend_mean_obs

    # Feature importances from the RF (for causal attribution)
    importances = rf.feature_importances_
    feat_imp = sorted(
        [{"feature": feature_cols[i], "importance": float(importances[i])} for i in range(len(feature_cols))],
        key=lambda x: x["importance"], reverse=True,
    )

    feat_imp_di = None
    if di_effect_scores:
        di_arr = np.array([abs(di_effect_scores.get(feature_cols[i], 0.0)) for i in range(len(feature_cols))])
        if di_arr.max() > 0:
            di_norm = di_arr / di_arr.max()
            rf_imp = importances.copy()
            blended = 0.6 * rf_imp + 0.4 * di_norm
            blended /= blended.sum()
            feat_imp_di = sorted(
                [{"feature": feature_cols[i], "importance": float(blended[i]),
                  "rf_importance": float(rf_imp[i]), "di_score": float(di_norm[i])}
                 for i in range(len(feature_cols))],
                key=lambda x: x["importance"], reverse=True,
            )

    # Variogram on raw TOC (before detrending) — shows geological trend contamination
    h_raw, gamma_raw, counts_raw = empirical_variogram_2d(coords, y)

    # Steps 3 & 4 — Variogram on residuals (after detrending)
    h_emp, gamma_emp, pair_counts = empirical_variogram_2d(coords, residuals)
    nugget, sill, vrange = fit_spherical_variogram(h_emp, gamma_emp)

    # Step 6 — Gaussian Process
    kernel = (
        C(1.0, (1e-3, 1e3))
        * (
            RBF(length_scale=1500.0, length_scale_bounds=(50.0, 1e5))
            + Matern(length_scale=2000.0, nu=1.5, length_scale_bounds=(50.0, 1e5))
        )
        + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-6, 1e0))
    )
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=4, random_state=42)
    gp.fit(coords, residuals)

    # Build prediction grid
    xmin, xmax = coords[:, 0].min(), coords[:, 0].max()
    ymin, ymax = coords[:, 1].min(), coords[:, 1].max()
    grid_x = np.linspace(xmin, xmax, grid_nx)
    grid_y = np.linspace(ymin, ymax, grid_ny)
    xx, yy = np.meshgrid(grid_x, grid_y)
    grid_points = np.column_stack([xx.ravel(), yy.ravel()])

    # Step 7 — Trend on grid
    X_grid = pd.DataFrame({col: idw_interpolate_feature(coords, df[col].to_numpy(dtype=float), grid_points)
                            for col in feature_cols})
    if di_weights is not None:
        X_grid = X_grid * di_weights
    trend_mean_grid = trend_model.predict(X_grid)
    Xg_proc = trend_model.named_steps["scaler"].transform(
        trend_model.named_steps["imputer"].transform(X_grid)
    )
    trend_var_grid = np.maximum(
        np.column_stack([t.predict(Xg_proc) for t in rf.estimators_]).var(axis=1, ddof=1), 1e-10
    )

    trend_local_slopes = compute_trend_local_slopes(
        trend_model, X_grid, df, feature_cols, feat_imp, grid_nx, grid_ny, top_k=8,
        di_effect_scores=di_effect_scores,
    )

    # Step 5 — Kriging on grid
    krig_mean_grid, krig_var_grid = ordinary_kriging_2d(coords, residuals, grid_points, nugget, sill, vrange)

    # Step 6 — GP on grid
    gp_mean_grid, gp_std_grid = gp.predict(grid_points, return_std=True)
    gp_var_grid = np.maximum(gp_std_grid ** 2, 1e-10)

    # Step 7 — Bayesian fusion
    krig_prec = 1.0 / np.maximum(krig_var_grid, 1e-10)
    gp_prec = 1.0 / np.maximum(gp_var_grid, 1e-10)
    resid_fused_var = 1.0 / (krig_prec + gp_prec)
    resid_fused_mean = resid_fused_var * (krig_mean_grid * krig_prec + gp_mean_grid * gp_prec)
    resid_fused_var += 0.15 * (krig_mean_grid - gp_mean_grid) ** 2

    # Step 8 — Final TOC grid
    toc_mean_grid = trend_mean_grid + resid_fused_mean
    toc_std_grid = np.sqrt(np.maximum(trend_var_grid + resid_fused_var, 1e-12))
    toc_lower95 = toc_mean_grid - 1.96 * toc_std_grid
    toc_upper95 = toc_mean_grid + 1.96 * toc_std_grid

    # Step 9 — Accuracy (with causal)
    krig_res_w, krig_var_w = ordinary_kriging_2d(coords, residuals, coords, nugget, sill, vrange)
    gp_res_w, gp_std_w = gp.predict(coords, return_std=True)
    gp_var_w = gp_std_w ** 2
    kp = 1.0 / np.maximum(krig_var_w, 1e-10)
    gp_p = 1.0 / np.maximum(gp_var_w, 1e-10)
    rfv_w = 1.0 / (kp + gp_p)
    rfm_w = rfv_w * (krig_res_w * kp + gp_res_w * gp_p)
    toc_pred_causal = trend_mean_obs + rfm_w

    rmse_c = float(np.sqrt(mean_squared_error(y, toc_pred_causal)))
    mae_c = float(mean_absolute_error(y, toc_pred_causal))
    r2_c = float(r2_score(y, toc_pred_causal))

    # RF-only accuracy (trend model alone, no spatial interpolation)
    rmse_rf = float(np.sqrt(mean_squared_error(y, trend_mean_obs)))
    mae_rf = float(mean_absolute_error(y, trend_mean_obs))
    r2_rf = float(r2_score(y, trend_mean_obs))

    # Step 9 — Accuracy (without causal)
    # Matches original script exactly: krig is run on raw y (no detrending),
    # but the same GP (trained on residuals) is reused — so "no causal" means
    # the trend is dropped and GP only knows residual-scale patterns.
    # This demonstrates how much causal de-trending contributes.
    krig_res_nc, krig_var_nc = ordinary_kriging_2d(coords, y, coords, nugget, sill, vrange)
    gp_res_nc, gp_std_nc = gp.predict(coords, return_std=True)
    gp_var_nc = gp_std_nc ** 2
    kp_nc = 1.0 / np.maximum(krig_var_nc, 1e-10)
    gp_p_nc = 1.0 / np.maximum(gp_var_nc, 1e-10)
    rfv_nc = 1.0 / (kp_nc + gp_p_nc)
    toc_pred_nc = rfv_nc * (krig_res_nc * kp_nc + gp_res_nc * gp_p_nc)

    rmse_nc = float(np.sqrt(mean_squared_error(y, toc_pred_nc)))
    mae_nc = float(mean_absolute_error(y, toc_pred_nc))
    r2_nc = float(r2_score(y, toc_pred_nc))

    # Step 10 — "No causal" grid (same broken baseline extended to all grid points)
    krig_nc_grid, krig_var_nc_grid = ordinary_kriging_2d(coords, y, grid_points, nugget, sill, vrange)
    gp_nc_grid, gp_std_nc_grid = gp.predict(grid_points, return_std=True)
    gp_var_nc_grid = np.maximum(gp_std_nc_grid ** 2, 1e-10)
    kp_nc_g = 1.0 / np.maximum(krig_var_nc_grid, 1e-10)
    gp_p_nc_g = 1.0 / np.maximum(gp_var_nc_grid, 1e-10)
    rfv_nc_g = 1.0 / (kp_nc_g + gp_p_nc_g)
    toc_nc_grid = rfv_nc_g * (krig_nc_grid * kp_nc_g + gp_nc_grid * gp_p_nc_g)

    # Per-mode uncertainty grids
    nc_disagree_grid = 0.15 * (krig_nc_grid - gp_nc_grid) ** 2
    unc_nc_grid = np.sqrt(np.maximum(rfv_nc_g + nc_disagree_grid, 1e-12))
    unc_rf_grid = np.sqrt(np.maximum(trend_var_grid, 1e-12))

    # Build well_id list
    well_ids = df["Well_ID"].tolist() if "Well_ID" in df.columns else [f"WELL_{i+1}" for i in range(len(df))]

    _extra_cols = [c for c in df.columns
                   if c not in {X_COL, Y_COL, TARGET_COL, "Well_ID"}
                   and pd.api.types.is_numeric_dtype(df[c])]

    training_wells = [
        {
            "well_id": str(well_ids[i]),
            "well_x": float(coords[i, 0]),
            "well_y": float(coords[i, 1]),
            "toc_observed": float(y[i]),
            "toc_predicted": float(toc_pred_causal[i]),
            "toc_predicted_full": float(toc_pred_causal[i]),
            "toc_predicted_no_causal": float(toc_pred_nc[i]),
            "toc_predicted_rf_only": float(trend_mean_obs[i]),
            **{col: float(df.iloc[i][col])
               for col in _extra_cols if pd.notna(df.iloc[i][col])},
        }
        for i in range(len(df))
    ]

    # Predict at hold-out wells if provided
    prediction_wells = []
    accuracy_holdout = None
    accuracy_holdout_rf = None
    accuracy_holdout_nc = None

    if df_predict is not None and len(df_predict) > 0:
        coords_p = df_predict[[X_COL, Y_COL]].to_numpy(dtype=float)
        y_p = df_predict[TARGET_COL].to_numpy(dtype=float)
        pred_ids = df_predict["Well_ID"].tolist() if "Well_ID" in df_predict.columns else [f"PRED_{i+1}" for i in range(len(df_predict))]

        X_p = df_predict[feature_cols].copy()
        trend_p = trend_model.predict(X_p)

        X_p_proc = trend_model.named_steps["scaler"].transform(
            trend_model.named_steps["imputer"].transform(X_p)
        )
        tree_preds_p = np.column_stack([t.predict(X_p_proc) for t in rf.estimators_])
        trend_var_p = np.maximum(tree_preds_p.var(axis=1, ddof=1), 1e-10)

        residuals_p = y_p - trend_p

        # Full pipeline predictions at hold-out wells
        krig_res_p, krig_var_p = ordinary_kriging_2d(coords, residuals, coords_p, nugget, sill, vrange)
        gp_res_p, gp_std_p = gp.predict(coords_p, return_std=True)
        gp_var_p = np.maximum(gp_std_p ** 2, 1e-10)

        krig_prec_p = 1.0 / np.maximum(krig_var_p, 1e-10)
        gp_prec_p = 1.0 / np.maximum(gp_var_p, 1e-10)
        resid_fused_var_p = 1.0 / (krig_prec_p + gp_prec_p)
        resid_fused_mean_p = resid_fused_var_p * (krig_res_p * krig_prec_p + gp_res_p * gp_prec_p)

        toc_pred_p = trend_p + resid_fused_mean_p
        unc_p = np.sqrt(np.maximum(trend_var_p + resid_fused_var_p, 1e-12))

        # No-causal predictions at hold-out wells
        krig_nc_p, krig_var_nc_p = ordinary_kriging_2d(coords, y, coords_p, nugget, sill, vrange)
        gp_nc_p, gp_std_nc_p = gp.predict(coords_p, return_std=True)
        gp_var_nc_p = np.maximum(gp_std_nc_p ** 2, 1e-10)
        kp_nc_p = 1.0 / np.maximum(krig_var_nc_p, 1e-10)
        gp_p_nc_p = 1.0 / np.maximum(gp_var_nc_p, 1e-10)
        rfv_nc_p = 1.0 / (kp_nc_p + gp_p_nc_p)
        toc_pred_nc_p = rfv_nc_p * (krig_nc_p * kp_nc_p + gp_nc_p * gp_p_nc_p)
        unc_nc_p = np.sqrt(np.maximum(rfv_nc_p + 0.15 * (krig_nc_p - gp_nc_p) ** 2, 1e-12))

        # RF-only uncertainty at hold-out wells
        unc_rf_p = np.sqrt(np.maximum(trend_var_p, 1e-12))

        _extra_cols_p = [c for c in df_predict.columns
                         if c not in {X_COL, Y_COL, TARGET_COL, "Well_ID"}
                         and pd.api.types.is_numeric_dtype(df_predict[c])]

        prediction_wells = [
            {
                "well_id": str(pred_ids[i]),
                "well_x": float(coords_p[i, 0]),
                "well_y": float(coords_p[i, 1]),
                "toc_observed": float(y_p[i]),
                "toc_predicted": float(toc_pred_p[i]),
                "toc_predicted_full": float(toc_pred_p[i]),
                "toc_predicted_no_causal": float(toc_pred_nc_p[i]),
                "toc_predicted_rf_only": float(trend_p[i]),
                "uncertainty": float(unc_p[i]),
                "uncertainty_full": float(unc_p[i]),
                "uncertainty_no_causal": float(unc_nc_p[i]),
                "uncertainty_rf_only": float(unc_rf_p[i]),
                **{col: float(df_predict.iloc[i][col])
                   for col in _extra_cols_p if pd.notna(df_predict.iloc[i][col])},
            }
            for i in range(len(df_predict))
        ]

        rmse_h = float(np.sqrt(mean_squared_error(y_p, toc_pred_p)))
        mae_h = float(mean_absolute_error(y_p, toc_pred_p))
        r2_h = float(r2_score(y_p, toc_pred_p))
        accuracy_holdout = {"rmse": rmse_h, "mae": mae_h, "r2": r2_h}

        rmse_h_rf = float(np.sqrt(mean_squared_error(y_p, trend_p)))
        mae_h_rf = float(mean_absolute_error(y_p, trend_p))
        r2_h_rf = float(r2_score(y_p, trend_p))
        accuracy_holdout_rf = {"rmse": rmse_h_rf, "mae": mae_h_rf, "r2": r2_h_rf}

        rmse_h_nc = float(np.sqrt(mean_squared_error(y_p, toc_pred_nc_p)))
        mae_h_nc = float(mean_absolute_error(y_p, toc_pred_nc_p))
        r2_h_nc = float(r2_score(y_p, toc_pred_nc_p))
        accuracy_holdout_nc = {"rmse": rmse_h_nc, "mae": mae_h_nc, "r2": r2_h_nc}

    accuracy = {
        "with_causal":    {"rmse": rmse_c,  "mae": mae_c,  "r2": r2_c},
        "without_causal": {"rmse": rmse_nc, "mae": mae_nc, "r2": r2_nc},
        "rf_only":        {"rmse": rmse_rf, "mae": mae_rf, "r2": r2_rf},
    }
    if accuracy_holdout is not None:
        accuracy["holdout"] = accuracy_holdout
        accuracy["holdout_rf_only"] = accuracy_holdout_rf
        accuracy["holdout_no_causal"] = accuracy_holdout_nc

    return {
        "kpi_name": TARGET_COL,
        "grid": {
            "grid_nx": grid_nx,
            "grid_ny": grid_ny,
            "x_range": [float(xmin), float(xmax)],
            "y_range": [float(ymin), float(ymax)],
            "toc": toc_mean_grid.reshape(grid_ny, grid_nx).tolist(),
            "uncertainty": toc_std_grid.reshape(grid_ny, grid_nx).tolist(),
            "uncertainty_rf_only": unc_rf_grid.reshape(grid_ny, grid_nx).tolist(),
            "uncertainty_no_causal": unc_nc_grid.reshape(grid_ny, grid_nx).tolist(),
            "trend": trend_mean_grid.reshape(grid_ny, grid_nx).tolist(),
            "no_causal": toc_nc_grid.reshape(grid_ny, grid_nx).tolist(),
            "residual": resid_fused_mean.reshape(grid_ny, grid_nx).tolist(),
            "lower95": toc_lower95.reshape(grid_ny, grid_nx).tolist(),
            "upper95": toc_upper95.reshape(grid_ny, grid_nx).tolist(),
            "trend_local_slopes": trend_local_slopes,
        },
        "accuracy": accuracy,
        "training_wells": training_wells,
        "prediction_wells": prediction_wells,
        "feature_importances": feat_imp,
        "feature_importances_di": feat_imp_di,
        "variogram": {
            "residual": {
                "empirical": [
                    {"lag_distance": float(h_emp[i]), "semivariance": float(gamma_emp[i]), "pair_count": int(pair_counts[i])}
                    for i in range(len(h_emp))
                ],
                "fitted_model": {
                    "type": "spherical",
                    "nugget": float(nugget),
                    "sill": float(sill),
                    "range": float(vrange),
                },
            },
            "raw_toc": {
                "empirical": [
                    {"lag_distance": float(h_raw[i]), "semivariance": float(gamma_raw[i]), "pair_count": int(counts_raw[i])}
                    for i in range(len(h_raw))
                ],
            },
        },
    }
