# AquaGuard AI — Cloud Deployment Guide (Phase 8)

**Target Repository:** `https://github.com/353Amishakumari/AquaGuard-AI`  
**Recommended Platforms:** Streamlit Community Cloud (Primary) or Render (Docker / Web Service)  
**Verified Public URL:** *Not yet deployed — requires user cloud account authorization & GitHub push.*

---

## 1. Deployment Architecture & Readiness Files Created

| File | Purpose |
| :--- | :--- |
| `.streamlit/config.toml` | Headless server configuration, XSRF protection, 25 MB upload limit, custom ocean theme |
| `packages.txt` | Minimal Debian `apt` packages (`gdal-bin`, `libgdal-dev`, `libspatialindex-dev`) required by geospatial libraries on Streamlit Community Cloud |
| `requirements.txt` | Python 3.11 binary-wheel dependencies including CPU-only Linux PyTorch (`--extra-index-url https://download.pytorch.org/whl/cpu`), `numpy<2.0.0`, `langgraph`, `chromadb`, `streamlit`, `reportlab` (without conflicting unused `langchain-community`) |
| `render.yaml` | One-click Render Blueprint (`PYTHON_VERSION=3.11.9`, Streamlit web service) |
| `Dockerfile` & `docker-compose.yml` | Multi-service container setup (Streamlit UI `:8501` + FastAPI `:8000`) |

---

## 2. Key Cloud Resource & Artifact Considerations

1. **Repository Size & `.gitignore`:**
   - Binary model weights (`*.pth`, `*.pt`, `*.joblib`, `*.pkl`), large `data/processed/*` rasters, `.venv/`, `.env`, `.streamlit/secrets.toml`, `artifacts/rag/`, `artifacts/chroma_db/`, `artifacts/explainability/uncertainty/` duplicates, and `backup_before_phase9_fixes/` are excluded from Git.
   - Lightweight JSON metrics (`artifacts/models/*.json`, `artifacts/uncertainty/*.json`, `artifacts/explainability/*.json`), the interactive map (`artifacts/maps/bhubaneswar_study_area.html`), and PNG charts (`artifacts/plots/*.png`) are tracked so Sections 1–7 of `app/Home.py` render immediately on Streamlit Community Cloud (~`6.95 MB` total tracked workspace footprint).
   - `app/Home.py` is designed for **cloud-resilient degradation**: if any artifact JSON/PNG/GeoTIFF is absent, interactive SAR uploaders, **DEMO DATA** multi-agent workflows, the NDMA/IMD/OSDMA RAG chatbot, and PDF report generation continue executing cleanly in memory.
2. **ChromaDB Persistence & Offline Embeddings in Cloud Containers:**
   - `src/rag/vector_store.py` uses an in-memory `chromadb.Client()` seeded on demand from `data/documents/`, avoiding ephemeral filesystem lock errors on Streamlit Cloud / Render containers.
   - `src/rag/embedding_manager.py` automatically detects Streamlit Community Cloud (`/mount/src`) or `AQUAGUARD_OFFLINE_EMBEDDINGS=1` and switches to lightweight zero-download deterministic 384-d embeddings blended with Okapi-BM25 in `HybridRetriever`, preventing PyTorch/HuggingFace RAM spikes on 1 GB cloud workers. Set `AQUAGUARD_USE_HF_EMBEDDINGS = "1"` in Streamlit Secrets only if running on a larger memory tier.
   - `src/rag/semantic_chunker.py` uses NLTK sentence tokenization with automatic offline regex fallback (`_split_sentences`), ensuring zero startup crashes if NLTK `punkt` corpora are absent.

---

## 3. Option A — Deploy on Streamlit Community Cloud (Recommended)

> [!IMPORTANT]
> **Python 3.11 Is Mandatory on Streamlit Community Cloud:** Streamlit Community Cloud now defaults to Python 3.14 if left unchanged, which breaks `numpy<2.0.0`, `zstandard`, and `cffi` wheel resolution. You **must** choose **Python 3.11** under **Advanced settings** during app creation. If an earlier deployment failed on Python 3.14, **delete that app first** on `share.streamlit.io` and recreate it with Python 3.11.

1. Push the finalized branch to `https://github.com/353Amishakumari/AquaGuard-AI`.
2. Sign in to [share.streamlit.io](https://share.streamlit.io/) with your GitHub account.
3. Click **Create app** → select repository `353Amishakumari/AquaGuard-AI`, branch `main`, and main file path:
   ```text
   app/Home.py
   ```
4. Under **Advanced settings**, explicitly select **Python version: `3.11`** (mandatory; matches `.venv` `3.11.18` and prebuilt binary wheels in `requirements.txt`).
5. (Optional) Add any external API keys under **Secrets** (not required for offline RAG/LangGraph/PDF execution).
6. Click **Deploy**. Streamlit Cloud installs `packages.txt` (`gdal-bin`, `libgdal-dev`, `libspatialindex-dev`, `libffi-dev`, `pkg-config`) and binary wheels from `requirements.txt` cleanly.

---

## 4. Option B — Deploy on Render (Blueprint via `render.yaml`)

- **Build Command:** `pip install --upgrade pip && pip install -r requirements.txt`
- **Start Command:** `streamlit run app/Home.py --server.port $PORT --server.address 0.0.0.0`
- **Environment Variables:** `PYTHON_VERSION=3.11.9`, `ENVIRONMENT=production`, `LOG_LEVEL=INFO`
- **Note on `rasterio` / GDAL:** If native pip wheels lack system GDAL on Render native Python, switch the Render service runtime from `python` to `docker` using the included `Dockerfile`.

---

## 5. Troubleshooting

- **Build timeout on `torch` / `sentence-transformers`:** On free-tier 512 MB RAM instances, PyTorch + SentenceTransformers can exceed memory during model weights download. Keep `auto_build_index` using lightweight local documents (`data/documents/`) and `weights_only=True` / CPU mode.
- **`ImportError: libgdal.so`:** Confirm `packages.txt` (Streamlit Cloud) or `Dockerfile` (`libgdal-dev`) is active.
