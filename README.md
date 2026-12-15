# EPL Assistant

A FastAPI + LangGraph + Streamlit app that answers natural-language questions
about the English Premier League ("Which club is leading the table?", "Who
are the top scorers?", etc.) using:

- **Live data**: [football-data.org](https://www.football-data.org/) free API for standings, scorers, and matches.
- **LLM**: your custom Sapient AI Products chat-completions API.
- **RAG**: local, free vector search (Chroma + sentence-transformers embeddings) over a small set of club history / stadium / rules documents, for background knowledge the live API doesn't cover.

## Architecture

```
Streamlit UI (epl_app/ui/ui.py)
        │ HTTP
        ▼
FastAPI backend (epl_app/main.py) — http://127.0.0.1:8000
        ├── GET  /standings         → football_data_client.py (live PL table)
        ├── GET  /scorers           → football_data_client.py (top scorers)
        ├── GET  /matches           → football_data_client.py (fixtures/results)
        ├── POST /ask               → orchestrator.py (LangGraph: fetch_context → generate_answer)
        └── POST /ask-simple        → agents/epl_agent.py (same logic, no graph, for debugging)
```

`fetch_context` pulls live standings/scorers (as needed) plus relevant chunks
from the local Chroma store, then `generate_answer` sends that context + the
question to your custom LLM API and returns its answer.

## Setup

```bash
cd C:/dev/GenAI201/epl_assistant
.venv\Scripts\activate          # already created; PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and fill in:

```
LLM_API_TOKEN=<your sapientaiproducts bearer token>
LLM_APP_TOKEN=<your sapientaiproducts X-App-Authorization token>
FOOTBALL_DATA_API_KEY=<free key from https://www.football-data.org/client/register>
```

## One-time: ingest background knowledge into the local vector store

```bash
python -m epl_app.ingest_docs
```

This reads the `.txt` files in `epl_app/data/` and stores embeddings in a
local Chroma DB (`./chroma_store/`, created automatically). No external
service or paid key required — embeddings run locally via
`sentence-transformers`.

## Run the backend

```bash
uvicorn epl_app.main:app --reload --port 8000
```

Check `http://127.0.0.1:8000/health` and interactive docs at
`http://127.0.0.1:8000/docs`.

## Run the UI

```bash
streamlit run epl_app/ui/ui.py
```

## Notes / things to verify

- The custom LLM API's documented example only shows a single `user`-role
  message, so `llm_client.py` folds any system instructions into the user
  message rather than assuming `system` role support. If your API does
  support a `system` role, you can simplify `agents/epl_agent.py` /
  `orchestrator.py` to send it separately.
- `llm_client._extract_content()` tries a few common response shapes
  (OpenAI-style `choices[0].message.content`, or flat `content`/`response`
  fields). If your API returns something different, check the first failed
  call's logged raw response and adjust `_extract_content`.
- football-data.org's free tier has a low rate limit (~10 req/min), so
  `football_data_client.py` caches responses for 5 minutes in-memory.
