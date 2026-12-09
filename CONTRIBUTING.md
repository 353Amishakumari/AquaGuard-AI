# Contributing to AquaGuard AI

Thank you for your interest in contributing to **AquaGuard AI**.

## Development Setup

1. Clone the repository and create a Python 3.11 virtual environment:
   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` if configuring optional API keys (never commit `.env`).
3. Run the automated verification suite before opening a pull request:
   ```powershell
   .\.venv\Scripts\python.exe -m pytest -v
   ```

## Scientific & Engineering Standards

- Maintain strict spatial block validation (zero leakage across geographic holdouts).
- Never fabricate model metrics, confidence scores, prediction intervals, or RAG citations.
- Keep missing/insufficient inputs clearly marked as `INSUFFICIENT_DATA` rather than defaulting to zero risk or zero uncertainty.
- Include unit tests under `tests/` for every new agent, preprocessing step, or API endpoint.
