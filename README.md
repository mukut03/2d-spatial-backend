# 2D Spatial — Backend (FastAPI)

FastAPI service for the **2D spatial prediction** agent: causal de-trending, kriging / GP, grids, variograms, explore-ray, and mature-field helpers. The API path layout matches the Parabole agent contract under `/api/agent/{org}/{project}/2d-spatial/...` so the React app can use this service locally or remotely.

## Prerequisites

- Python 3.10+ recommended  
- A virtual environment (recommended)

## Run the backend (local)

```bash
cd 2d-spatial-backend
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

- **Interactive docs:** [http://localhost:8000/docs](http://localhost:8000/docs)  
- Default listen address: all interfaces on port **8000** (so other devices on your LAN can hit it if the firewall allows).

## Use with the Parabole frontend (`parabole-train-v4-combined-ui-react`)

The 2D spatial UI calls this backend only when `spatial_api_ip` and `spatial_api_port` are set in the frontend `config.js`. The client builds the base URL as  
`` `${spatial_api_ip}:${spatial_api_port}` `` (see `src/services/AiAgentService.js`).

### Local backend + `npm start` (React, usually port 3000)

In **`parabole-train-v4-combined-ui-react/src/config/config.js`**, set (or keep) defaults:

```js
  // 2D Spatial Agent backend
  spatial_api_ip: runtimeConfig.spatial_api_ip || 'http://localhost',
  spatial_api_port: runtimeConfig.spatial_api_port || '8000',
```

CORS in `main.py` already allows `http://localhost:3000` and `http://127.0.0.1:3000`. If you use another origin, add it to `allow_origins` in `main.py`.

### Pointing at a different host (deployed or LAN)

1. In **`config.js`**, for example:
   - `spatial_api_ip: 'http://192.168.1.10'` and `spatial_api_port: '8000'`, or  
   - `spatial_api_ip: 'https://your-server.example.com'` and `spatial_api_port: '443'` (only if the app is served on that port with TLS).

2. You can also inject values at build/runtime via `window.__RUNTIME_CONFIG__` (same keys: `spatial_api_ip`, `spatial_api_port`) without editing source, if your deployment supports that.

3. If `spatial_api_ip` or `spatial_api_port` is missing in config, the frontend falls back to the main **hypothesis validation** base URL—so for pure local 2D development, keep both `spatial_api_*` values set as above.

### Quick checklist

| Step | Action |
|------|--------|
| 1 | Start this backend: `uvicorn main:app --reload --port 8000` |
| 2 | In frontend `config.js`, set `spatial_api_ip` + `spatial_api_port` (see above) |
| 3 | Start the React app (`npm start`), open the **2D spatial prediction** agent, upload data and run from the config screen |

## Expected CSV

Uploads should include at least well coordinates, a **target (KPI) column** chosen in the UI (e.g. production potential or TOC, depending on dataset), and optional predictor columns. The exact contract is shared with the main Parabole validation backend.

## API overview

See inline table in the older docs or **OpenAPI** at `/docs` for the full list. Key families:

- Dataset upload, run start / status  
- Grids: primary prediction, uncertainty, trend, no-causal, residual (as implemented)  
- Wells, variogram, feature importances, explore-ray, recommendations, LLM summary hooks where configured  

> **Note:** In-memory storage is used for local dev; restarting the process clears runs unless you add persistence.

## License / contributions

Pushed to [github.com/mukut03/2d-spatial-backend](https://github.com/mukut03/2d-spatial-backend) for use alongside the Parabole UI.
