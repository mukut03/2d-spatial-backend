"""
2D Spatial Agent — FastAPI Backend
====================================
Serves the endpoints consumed by the React frontend (aligned with
parabole-hypothesis-validation-backend agent routes under /api/agent/.../2d-spatial/).

Run with:
    uvicorn main:app --reload --port 8000
"""

import io
import uuid
import logging
from datetime import datetime, timezone

import pandas as pd
import requests as http_requests

from fastapi import FastAPI, Request, UploadFile, File, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, ConfigDict
from typing import Optional, List, Dict

import pipeline
import mature_field
import schema_utils
from causal_spatial.attribution import sample_explore_ray
from spatial_recommend import recommend_wells as compute_recommended_wells

logger = logging.getLogger(__name__)

app = FastAPI(title="2D Spatial TOC Prediction API")

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    logger.error("Validation error on %s %s: %s", request.method, request.url, exc.errors())
    logger.error("Request headers: %s", dict(request.headers))
    return JSONResponse(status_code=422, content={"detail": exc.errors()})

# Allow requests from the React dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:3001",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:3001",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── In-memory stores (sufficient for local dev) ────────────────────────────────
# datasets:  { dataset_id: { "df": DataFrame, "wells": [...], "formations": [...] } }
# runs:      { run_id: { "status": str, "config": dict, "result": dict|None, "error": str|None } }
datasets: dict = {}
runs: dict = {}

SPATIAL_LLM_URL = 'http://152.70.146.40:8888/api/train/llm/rag'


# ── Request models ─────────────────────────────────────────────────────────────

class RunConfig(BaseModel):
    dataset_id: str
    grid_x_min: Optional[float] = None
    grid_x_max: Optional[float] = None
    grid_y_min: Optional[float] = None
    grid_y_max: Optional[float] = None
    grid_nx: int = 80
    grid_ny: int = 70
    selected_formations: Optional[List[str]] = None
    training_wells: Optional[List[str]] = None
    prediction_wells: Optional[List[str]] = None
    use_causal: bool = True
    confidence_level: float = 0.95
    feature_cols: Optional[List[str]] = None
    target_column: Optional[str] = "TOC"
    current_column: Optional[str] = "Current_Oil_Rate_bopd"
    kpi_label: Optional[str] = None
    label: Optional[str] = None
    di_effect_scores: Optional[Dict[str, float]] = None
    run_model_config: Optional[dict] = None
    # Mature-field additions.
    active_rule: Optional[dict] = None
    gap_decomposition_groups: Optional[List[str]] = None
    screening_preset: Optional[str] = None


class SpatialRecommendWellsRequest(BaseModel):
    """Matches api.schema.agent.SpatialRecommendWellsRequest (marshmallow) in the main backend."""

    model_config = ConfigDict(extra="ignore")

    n_wells: int = Field(default=5, description="Number of recommended new well locations")
    ranking_surface: str = Field(default="toc", description="toc | trend | no_causal")
    w_primary: float = Field(default=1.0, description="Weight on normalized primary surface")
    w_unc: float = Field(default=0.0, description="Penalty weight on normalized uncertainty")
    w_trend: float = Field(default=0.0, description="Bonus weight on normalized trend (TOC mode only)")
    exclusion_mult: float = Field(default=2.0, description="Exclusion radius as multiple of cell diagonal")
    spacing_mult: float = Field(default=3.0, description="Min spacing between picks, × cell diagonal")
    max_unc_norm: float = Field(
        default=1.0, description="Drop cells above this normalized uncertainty (1=off)"
    )


class LlmInvokeRequest(BaseModel):
    query: str
    messages: Optional[list] = []


# ── Helper ─────────────────────────────────────────────────────────────────────

def _get_run_or_404(run_id: str) -> dict:
    if run_id not in runs:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    return runs[run_id]


def _require_complete(run: dict):
    if run["status"] != "complete":
        raise HTTPException(
            status_code=400,
            detail=f"Run is not complete yet (status: {run['status']})."
        )


def _grid_layer_payload(run: dict, layer_key: str) -> dict:
    g = run["result"]["grid"]
    out = {"grid_nx": g["grid_nx"], "grid_ny": g["grid_ny"], "values": g[layer_key]}
    if "x_range" in g:
        out["x_range"] = g["x_range"]
        out["y_range"] = g["y_range"]
    return out


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.post("/api/agent/{org_name}/{project_name}/2d-spatial/datasets/upload")
async def upload_dataset(org_name: str, project_name: str, file: UploadFile = File(...)):
    """
    Upload a well data CSV.
    Required columns: Well_X, Well_Y
    Optional:         Well_ID, formation, TOC (or custom target), plus any geological predictor columns
    """
    contents = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(contents))
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Could not parse CSV: {e}")

    # Normalize common column name variants so both old and new CSVs work
    col_map = {}
    lower_cols = {c.lower(): c for c in df.columns}
    for canonical, variants in {
        "Well_ID": ["well_id"],
        "Well_X": ["well_x"],
        "Well_Y": ["well_y"],
        "TOC": ["toc", "toc_observed"],
    }.items():
        if canonical not in df.columns:
            for v in variants:
                if v in lower_cols:
                    col_map[lower_cols[v]] = canonical
                    break
    if col_map:
        df.rename(columns=col_map, inplace=True)

    required = {"Well_X", "Well_Y"}
    missing = required - set(df.columns)
    if missing:
        raise HTTPException(status_code=422, detail=f"Missing required columns: {missing}")

    dataset_id = str(uuid.uuid4())

    if "Well_ID" not in df.columns:
        df["Well_ID"] = [f"WELL_{i+1}" for i in range(len(df))]

    well_list = [
        {
            "well_id": str(row["Well_ID"]),
            "well_x": float(row["Well_X"]),
            "well_y": float(row["Well_Y"]),
        }
        for _, row in df.iterrows()
    ]

    formation_list = (
        sorted(df["formation"].dropna().unique().tolist())
        if "formation" in df.columns
        else []
    )

    x_range = [float(df["Well_X"].min()), float(df["Well_X"].max())]
    y_range = [float(df["Well_Y"].min()), float(df["Well_Y"].max())]

    schema = schema_utils.introspect_dataset(df)

    datasets[dataset_id] = {
        "df": df,
        "wells": well_list,
        "formations": formation_list,
        "schema": schema,
    }

    one_hot_cols = set()
    for cat in schema["categoricals"]:
        one_hot_cols.update(cat.get("one_hot_columns", []))

    non_target_excluded = {"Well_X", "Well_Y", "Well_ID", "toc_content", "final_kpi"}
    numeric_cols = [
        c for c in df.columns
        if c not in non_target_excluded
        and c not in one_hot_cols
        and c != "TOC"
        and pd.api.types.is_numeric_dtype(df[c])
    ]

    return {
        "dataset_id": dataset_id,
        "filename": file.filename,
        "num_wells": len(df),
        "x_range": x_range,
        "y_range": y_range,
        "wells": well_list,
        "formations": formation_list,
        "numeric_columns": numeric_cols,
        "target_eligible_columns": schema["target_eligible_columns"],
        "categoricals": schema["categoricals"],
        "column_groups": schema["column_groups"],
        "performance_class_column": schema["performance_class_column"],
    }


@app.get("/api/agent/{org_name}/{project_name}/2d-spatial/runs")
async def list_runs(org_name: str, project_name: str):
    """List all 2D spatial runs for this project."""
    return {
        "runs": [
            {
                "run_id": rid,
                "status": r["status"],
                "created_at": r.get("created_at"),
                "target_column": (r.get("config") or {}).get("target_column"),
                "kpi_label": (r.get("config") or {}).get("kpi_label"),
                "label": (r.get("config") or {}).get("label"),
                "active_rule": r.get("active_rule"),
            }
            for rid, r in runs.items()
        ]
    }


@app.post("/api/agent/{org_name}/{project_name}/2d-spatial/runs")
async def start_run(org_name: str, project_name: str, config: RunConfig):
    """
    Start a full analysis run. Runs synchronously for now (simple local dev).
    Returns run_id and final status immediately.
    """
    if config.dataset_id not in datasets:
        raise HTTPException(status_code=404, detail=f"Dataset '{config.dataset_id}' not found.")

    run_id = str(uuid.uuid4())
    dataset_entry = datasets[config.dataset_id]
    schema = dataset_entry.get("schema") or {}
    runs[run_id] = {
        "status": "running",
        "config": config.model_dump(),
        "result": None,
        "error": None,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_id": config.dataset_id,
        "column_groups": schema.get("column_groups", {}),
        "categoricals": schema.get("categoricals", []),
        "performance_class_column": schema.get("performance_class_column"),
        "active_rule": config.active_rule or {"column": "Current_Oil_Rate_bopd", "op": ">", "value": 0},
        "screening_preset": config.screening_preset,
    }

    df_all: pd.DataFrame = dataset_entry["df"].copy()

    if config.selected_formations and "formation" in df_all.columns:
        df_all = df_all[df_all["formation"].isin(config.selected_formations)]
        if df_all.empty:
            runs[run_id]["status"] = "failed"
            runs[run_id]["error"] = "No wells remain after formation filter."
            raise HTTPException(status_code=422, detail="No wells remain after applying formation filter.")

    df_train = df_all
    df_predict = None

    if config.training_wells:
        df_train = df_all[df_all["Well_ID"].astype(str).isin(config.training_wells)]
        if df_train.empty:
            runs[run_id]["status"] = "failed"
            runs[run_id]["error"] = "No training wells remain after filtering."
            raise HTTPException(status_code=422, detail="No training wells remain after filtering.")

    if config.prediction_wells:
        df_predict = df_all[df_all["Well_ID"].astype(str).isin(config.prediction_wells)]
        if df_predict.empty:
            df_predict = None

    try:
        result = pipeline.run(
            df_train,
            grid_nx=config.grid_nx,
            grid_ny=config.grid_ny,
            df_predict=df_predict,
            feature_cols=config.feature_cols,
            target_col=config.target_column,
            di_effect_scores=config.di_effect_scores,
        )
        runs[run_id]["result"] = result
        runs[run_id]["status"] = "complete"
    except Exception as e:
        logger.exception("2D spatial pipeline run failed")
        runs[run_id]["status"] = "failed"
        runs[run_id]["error"] = str(e)
        raise HTTPException(status_code=500, detail=str(e))

    return {"run_id": run_id, "status": "complete"}


@app.get("/api/agent/{org_name}/{project_name}/2d-spatial/runs/{run_id}/status")
async def get_run_status(org_name: str, project_name: str, run_id: str):
    run = _get_run_or_404(run_id)
    return {
        "run_id": run_id,
        "status": run["status"],
        "error_message": run.get("error"),
        "run_model_config": run["config"].get("run_model_config"),
    }


@app.get("/api/agent/{org_name}/{project_name}/2d-spatial/runs/{run_id}/grid/toc")
async def get_grid_toc(org_name: str, project_name: str, run_id: str):
    run = _get_run_or_404(run_id)
    _require_complete(run)
    return _grid_layer_payload(run, "toc")


@app.get("/api/agent/{org_name}/{project_name}/2d-spatial/runs/{run_id}/grid/uncertainty")
async def get_grid_uncertainty(org_name: str, project_name: str, run_id: str):
    run = _get_run_or_404(run_id)
    _require_complete(run)
    return _grid_layer_payload(run, "uncertainty")


@app.get("/api/agent/{org_name}/{project_name}/2d-spatial/runs/{run_id}/grid/uncertainty_rf_only")
async def get_grid_uncertainty_rf_only(org_name: str, project_name: str, run_id: str):
    run = _get_run_or_404(run_id)
    _require_complete(run)
    return _grid_layer_payload(run, "uncertainty_rf_only")


@app.get("/api/agent/{org_name}/{project_name}/2d-spatial/runs/{run_id}/grid/uncertainty_no_causal")
async def get_grid_uncertainty_no_causal(org_name: str, project_name: str, run_id: str):
    run = _get_run_or_404(run_id)
    _require_complete(run)
    return _grid_layer_payload(run, "uncertainty_no_causal")


@app.get("/api/agent/{org_name}/{project_name}/2d-spatial/runs/{run_id}/grid/trend")
async def get_grid_trend(org_name: str, project_name: str, run_id: str):
    run = _get_run_or_404(run_id)
    _require_complete(run)
    return _grid_layer_payload(run, "trend")


@app.get("/api/agent/{org_name}/{project_name}/2d-spatial/runs/{run_id}/grid/no_causal")
async def get_grid_no_causal(org_name: str, project_name: str, run_id: str):
    run = _get_run_or_404(run_id)
    _require_complete(run)
    return _grid_layer_payload(run, "no_causal")


@app.get("/api/agent/{org_name}/{project_name}/2d-spatial/runs/{run_id}/grid/residual")
async def get_grid_residual(org_name: str, project_name: str, run_id: str):
    run = _get_run_or_404(run_id)
    _require_complete(run)
    return _grid_layer_payload(run, "residual")


@app.get(
    "/api/agent/{org_name}/{project_name}/2d-spatial/runs/{run_id}/grid/trend_local_slopes",
)
async def get_grid_trend_local_slopes(org_name: str, project_name: str, run_id: str):
    """
    Per-cell finite-difference slopes of the RF trend w.r.t. top geological features.
    Same keys can later be populated by PCM/CCM (see ``method``).
    """
    run = _get_run_or_404(run_id)
    _require_complete(run)
    g = run["result"]["grid"]
    slopes = g.get("trend_local_slopes") or {
        "method": None,
        "features": [],
        "delta": {},
        "values": {},
    }
    return {
        "grid_nx": g["grid_nx"],
        "grid_ny": g["grid_ny"],
        "x_range": g.get("x_range"),
        "y_range": g.get("y_range"),
        **slopes,
    }


@app.get("/api/agent/{org_name}/{project_name}/2d-spatial/runs/{run_id}/explore/ray")
async def get_explore_ray(
    org_name: str,
    project_name: str,
    run_id: str,
    origin_x: float = Query(..., description="Profile origin Well_X"),
    origin_y: float = Query(..., description="Profile origin Well_Y"),
    azimuth_deg: float = Query(
        0.0,
        description="Bearing: 0° = +Well_X, 90° = +Well_Y (counter-clockwise).",
    ),
    n_samples: int = Query(40, ge=2, le=200),
    max_distance_m: Optional[float] = Query(
        None,
        description="Profile length; default = grid diagonal.",
    ),
):
    """
    Sample predicted TOC, uncertainty, trend, and per-feature local slopes along a ray.
    """
    run = _get_run_or_404(run_id)
    _require_complete(run)
    g = run["result"]["grid"]
    try:
        return sample_explore_ray(
            g,
            origin_x,
            origin_y,
            azimuth_deg,
            n_samples,
            max_distance_m,
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e


@app.get("/api/agent/{org_name}/{project_name}/2d-spatial/runs/{run_id}/feature_importances")
async def get_feature_importances(org_name: str, project_name: str, run_id: str):
    run = _get_run_or_404(run_id)
    _require_complete(run)
    return run["result"]["feature_importances"]


@app.get("/api/agent/{org_name}/{project_name}/2d-spatial/runs/{run_id}/feature_importances_di")
async def get_feature_importances_di(org_name: str, project_name: str, run_id: str):
    run = _get_run_or_404(run_id)
    _require_complete(run)
    return run["result"].get("feature_importances_di") or []


@app.get("/api/agent/{org_name}/{project_name}/2d-spatial/runs/{run_id}/accuracy")
async def get_accuracy(org_name: str, project_name: str, run_id: str):
    run = _get_run_or_404(run_id)
    _require_complete(run)
    return run["result"]["accuracy"]


@app.get("/api/agent/{org_name}/{project_name}/2d-spatial/runs/{run_id}/wells")
async def get_wells(org_name: str, project_name: str, run_id: str):
    run = _get_run_or_404(run_id)
    _require_complete(run)
    return {
        "training_wells": run["result"]["training_wells"],
        "prediction_wells": run["result"].get("prediction_wells", []),
    }


@app.post("/api/agent/{org_name}/{project_name}/2d-spatial/runs/{run_id}/recommend-wells")
async def post_recommend_wells(
    org_name: str,
    project_name: str,
    run_id: str,
    body: SpatialRecommendWellsRequest,
):
    """
    Rank new well locations from completed grid outputs (heuristic siting).
    Same contract as POST .../2d-spatial/runs/<run_id>/recommend-wells on the Flask agent API.
    """
    run = _get_run_or_404(run_id)
    _require_complete(run)
    try:
        return compute_recommended_wells(run, body.model_dump())
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e


@app.get("/api/agent/{org_name}/{project_name}/2d-spatial/runs/{run_id}/variogram")
async def get_variogram(org_name: str, project_name: str, run_id: str):
    run = _get_run_or_404(run_id)
    _require_complete(run)
    return run["result"]["variogram"]


# ── Mature-field analytics endpoints ──────────────────────────────────────────

def _dataset_df_for_run(run: dict) -> pd.DataFrame:
    dataset_id = run.get("dataset_id")
    if dataset_id and dataset_id in datasets:
        return datasets[dataset_id]["df"]
    raise HTTPException(status_code=400, detail="Run has no dataset context.")


@app.get("/api/agent/{org_name}/{project_name}/2d-spatial/runs/{run_id}/gap_decomposition")
async def get_gap_decomposition(org_name: str, project_name: str, run_id: str):
    run = _get_run_or_404(run_id)
    _require_complete(run)
    df = _dataset_df_for_run(run)
    return mature_field.compute_gap_decomposition(run, df)


@app.get("/api/agent/{org_name}/{project_name}/2d-spatial/runs/{run_id}/quality_indices")
async def get_quality_indices(org_name: str, project_name: str, run_id: str):
    run = _get_run_or_404(run_id)
    _require_complete(run)
    df = _dataset_df_for_run(run)
    return mature_field.compute_quality_indices(run, df)


@app.get("/api/agent/{org_name}/{project_name}/2d-spatial/runs/{run_id}/performance_class_eval")
async def get_performance_class_eval(org_name: str, project_name: str, run_id: str):
    run = _get_run_or_404(run_id)
    _require_complete(run)
    df = _dataset_df_for_run(run)
    return mature_field.compute_performance_class_eval(run, df)


@app.get("/api/agent/{org_name}/{project_name}/2d-spatial/runs/{run_id}/post_intervention_backtest")
async def get_post_intervention_backtest(org_name: str, project_name: str, run_id: str):
    run = _get_run_or_404(run_id)
    _require_complete(run)
    df = _dataset_df_for_run(run)
    return mature_field.compute_post_intervention_backtest(run, df)


@app.get("/api/agent/{org_name}/{project_name}/2d-spatial/runs/{run_id}/intervention_portfolio")
async def get_intervention_portfolio(org_name: str, project_name: str, run_id: str):
    run = _get_run_or_404(run_id)
    _require_complete(run)
    df = _dataset_df_for_run(run)
    gap = mature_field.compute_gap_decomposition(run, df)
    indices = mature_field.compute_quality_indices(run, df)
    return mature_field.compute_intervention_portfolio(run, df, gap, indices)


@app.post("/api/agent/{org_name}/{project_name}/2d-spatial/llm/invoke")
async def llm_invoke(org_name: str, project_name: str, body: LlmInvokeRequest):
    """Proxy a query to the LLM/RAG service and return its response."""
    if not body.query:
        raise HTTPException(status_code=400, detail="query is required")
    try:
        resp = http_requests.post(
            SPATIAL_LLM_URL,
            json={"query": body.query, "messages": body.messages or []},
            timeout=60,
        )
        resp.raise_for_status()
        return resp.json()
    except http_requests.Timeout:
        raise HTTPException(status_code=504, detail="LLM service timed out")
    except http_requests.RequestException as e:
        raise HTTPException(status_code=502, detail=f"LLM service error: {str(e)}")
