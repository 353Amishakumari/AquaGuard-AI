# AquaGuard AI

**An Agentic Multimodal AI Framework for Urban Flood Prediction, Risk Assessment and Evidence-Grounded Disaster Response**

Initial study area: Bhubaneswar, Odisha, India.

## Research and engineering principles
- Distinguish flood susceptibility, observed inundation, and forecasting.
- Do not label historical or demonstration data as live alerts.
- Record dataset source, license, spatial/temporal resolution, processing steps, and limitations.
- Use spatial and event-based temporal holdouts to reduce leakage.
- Report measured results only; never invent model scores or research findings.
- Treat AI-generated response advice as decision support, not an official emergency warning.

## Project layout
- `configs/`: project configuration
- `data/`: raw, intermediate, processed, labelled and external data
- `src/`: ingestion, preprocessing, models, RAG, agents, evaluation and API
- `app/`: Streamlit interface
- `research/`: literature review, methodology, experiments and paper
- `tests/`: automated tests
- `deployment/`: cloud and operational deployment files

## Initial setup (Windows PowerShell)
Use Python 3.11 if available.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Start the initial Streamlit landing page:

```powershell
streamlit run app/Home.py
```

## Data policy
Large datasets, credentials, model checkpoints, vector databases and generated reports are not committed to Git. See `.gitignore`.

## Current status
Starter scaffold only. No flood model, live data feed, validated labels, or operational warning system is included yet.
