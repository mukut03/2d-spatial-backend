# Accuracy Metrics — How RMSE / MAE / R² Work Here

## Endpoint

`GET /api/agent/{org_name}/{project_name}/2d-spatial/runs/{run_id}/accuracy`

Handler in `main.py`:

```python
@app.get("/api/agent/{org_name}/{project_name}/2d-spatial/runs/{run_id}/accuracy")
async def get_accuracy(org_name: str, project_name: str, run_id: str):
    run = _get_run_or_404(run_id)
    _require_complete(run)
    return run["result"]["accuracy"]
```

Metrics are computed once when the run completes and cached on the run object. The endpoint just serves the cached dict.

## Computation (`pipeline.py`)

Import:

```python
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
```

Three model variants produce prediction vectors on the training wells:

- `toc_pred_causal` — Full pipeline (causal trend + kriging + GP residual fusion)
- `trend_mean_obs` — RF-only (causal trend model, no spatial interpolation)
- `toc_pred_nc` — Without causal (kriging + GP on raw `y`, no detrending)

### In-sample metrics

```python
rmse_c = float(np.sqrt(mean_squared_error(y, toc_pred_causal)))
mae_c  = float(mean_absolute_error(y, toc_pred_causal))
r2_c   = float(r2_score(y, toc_pred_causal))

rmse_rf = float(np.sqrt(mean_squared_error(y, trend_mean_obs)))
mae_rf  = float(mean_absolute_error(y, trend_mean_obs))
r2_rf   = float(r2_score(y, trend_mean_obs))

rmse_nc = float(np.sqrt(mean_squared_error(y, toc_pred_nc)))
mae_nc  = float(mean_absolute_error(y, toc_pred_nc))
r2_nc   = float(r2_score(y, toc_pred_nc))
```

### Hold-out metrics

When the user supplies a `df_predict` dataframe of held-out wells, the same three variants are predicted at those coordinates (`toc_pred_p`, `trend_p`, `toc_pred_nc_p`) and scored against the held-out truth `y_p`:

```python
rmse_h = float(np.sqrt(mean_squared_error(y_p, toc_pred_p)))
mae_h  = float(mean_absolute_error(y_p, toc_pred_p))
r2_h   = float(r2_score(y_p, toc_pred_p))
accuracy_holdout = {"rmse": rmse_h, "mae": mae_h, "r2": r2_h}

rmse_h_rf = float(np.sqrt(mean_squared_error(y_p, trend_p)))
mae_h_rf  = float(mean_absolute_error(y_p, trend_p))
r2_h_rf   = float(r2_score(y_p, trend_p))
accuracy_holdout_rf = {"rmse": rmse_h_rf, "mae": mae_h_rf, "r2": r2_h_rf}

rmse_h_nc = float(np.sqrt(mean_squared_error(y_p, toc_pred_nc_p)))
mae_h_nc  = float(mean_absolute_error(y_p, toc_pred_nc_p))
r2_h_nc   = float(r2_score(y_p, toc_pred_nc_p))
accuracy_holdout_nc = {"rmse": rmse_h_nc, "mae": mae_h_nc, "r2": r2_h_nc}
```

Hold-out is computed only if `df_predict` is non-empty. In-sample metrics on kriging-based models overstate accuracy because kriging exactly interpolates training points; hold-out is the honest comparison.

## Response shape

```python
accuracy = {
    "with_causal":    {"rmse": rmse_c,  "mae": mae_c,  "r2": r2_c},
    "without_causal": {"rmse": rmse_nc, "mae": mae_nc, "r2": r2_nc},
    "rf_only":        {"rmse": rmse_rf, "mae": mae_rf, "r2": r2_rf},
}
if accuracy_holdout is not None:
    accuracy["holdout"]           = accuracy_holdout
    accuracy["holdout_rf_only"]   = accuracy_holdout_rf
    accuracy["holdout_no_causal"] = accuracy_holdout_nc
```

Flat `{ variant: { rmse, mae, r2 } }`. The three training-wells keys are always present; the three `holdout*` keys are present only when hold-out wells exist. The dict is stored at `run["result"]["accuracy"]` and returned verbatim by the GET handler.

## Frontend consumption (summary)

- `SpatialAgentService.getAccuracy(org, project, runId)` → returns the dict above.
- Rendered as a comparison table in `Agent2dspatialpredictionoutput.jsx` (active-tab hold-out block) and in run-manager cards in `Agent2dspatialrunmanager.jsx` using `holdout.r2 / .rmse / .mae`.
- Cross-model deltas (`% RMSE improvement`, `% R² improvement`) are computed in JS from the same dict; no extra backend calls.
