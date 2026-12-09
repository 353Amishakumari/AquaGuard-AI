# AquaGuard AI — Security & MLOps Hardening Report (Phase 7)

**Review Date:** 2026-12-07  
**Project:** AquaGuard AI (`C:\Users\KIIT\Documents\AquaGuard-AI`)

---

## 1. Secrets & Environment Variable Hygiene

- **Git Exclusion (`.gitignore`):** `.env`, `.env.*` (with explicit exception `!.env.example`), `.venv/`, `chroma_db/`, `artifacts/chroma_db/`, `artifacts/rag/`, and `backup_before_phase9_fixes/` are excluded from Git tracking.
- **Template (`.env.example`):** Documents optional API keys (`OPENAI_API_KEY`, `GEMINI_API_KEY`, `ANTHROPIC_API_KEY`, `HUGGINGFACE_API_TOKEN`) and Earth observation credentials (`COPERNICUS_DATASPACE_*`, `NASA_EARTHDATA_*`) with empty placeholder values only.
- **Zero Key Exposure in UI:** `app/Home.py` and `src/api/main.py` never read, print, or serialize secret environment variables to Streamlit session state, HTTP responses, or generated PDF/Markdown reports.
- **Offline Safe Operation:** RAG embedding generation (`src/rag/embedding_manager.py`) and all 7 LangGraph agents execute locally without requiring paid external LLM API keys.

---

## 2. Uploaded File & Input Validation Controls

1. **In-Memory Upload Parsing (`app/components/workflow_helpers.py`):**
   - **Maximum Upload Cap:** Strictly enforces `MAX_UPLOAD_BYTES = 25 * 1024 * 1024` (25 MB per file) alongside Streamlit's `[server] maxUploadSize = 25`, `enableCORS = true`, `enableXsrfProtection = true`, and `[browser] gatherUsageStats = false` in `.streamlit/config.toml`.
   - **Extension Allowlist:** Accepts only `.tif`, `.tiff`, and `.npy`.
   - **Deserialization Safety:** `np.load(..., allow_pickle=False)` prevents arbitrary pickle code execution on uploaded `.npy` arrays.
   - **Zero Disk Retention:** Uploaded rasters are parsed via `BytesIO` and `rasterio.io.MemoryFile` in memory and are never persisted to the server filesystem.
2. **Data Validation Gate (`src/agents/data_validation_agent.py`):**
   - Validates presence, dimensions, numeric types, latitude `[-90, 90]`, longitude `[-180, 180]`, CRS, non-future ISO-8601 timestamps, and provenance metadata before any downstream ML or RAG node runs.
3. **API Input Bounds (`src/api/main.py`):**
   - Pydantic validation restricts `/rag/query` length (`2..500` chars) and `top_k` (`1..15`), rejecting null assessment payloads with HTTP `400`.

---

## 3. Model Loading, Error Handling & Path Portability

- **Artifact Path Resolution:** All model loaders resolve paths dynamically via `src.utils.config_loader.get_project_root()` rather than hardcoded Windows user paths.
- **Graceful Degradation:** Missing checkpoints (`unet_flood_sar.pth`, `multimodal_xgboost.joblib`, `deep_ensemble_member_*.pth`) or optional packages (`torch`, `captum`, `shap`) trigger explicit warnings and safe `INSUFFICIENT_DATA` / fallback paths without exposing host tracebacks in UI alerts.
- **Docker Containerization (`Dockerfile`, `docker-compose.yml`):** Uses `python:3.11-slim`, installs system GDAL (`gdal-bin`, `libgdal-dev`, `libspatialindex-dev`), runs Streamlit on port `8501` and FastAPI (`src.api.main:app`) on port `8000`.

---

## 4. Operational Checklist Before Public Release

1. Verify `git diff` and `git status` contain zero `.env` files, API tokens, or absolute user-home paths in tracked code.
2. Run `.venv\Scripts\python.exe -m pytest -q` and confirm 100% pass rate.
3. Restrict CORS and attach reverse-proxy TLS termination (handled automatically by Streamlit Community Cloud or Render HTTPS ingress).
