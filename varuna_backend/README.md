# Varuna API

FastAPI backend. See the repository root README for architecture, roles, and deployment.

    pip install -r requirements.txt
    cp .env.example .env      # add GEMINI_API_KEY
    uvicorn main:app --port 8000
    python -m pytest -q

Reused from the earlier Varuna project: `agents/`, `data_connectors/`, `orchestrator/`, `sar/`.
New for Varuna: `llm_client.py` (Gemini), `auth.py`, `varuna_store.py`, `varuna_ai.py`, `varuna_api.py`.
