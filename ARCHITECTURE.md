# EPL Assistant — Architecture & Working Documentation

This document explains, in detail, how the EPL Assistant app is built, how
data flows through it end-to-end, and why each component exists. It
complements `README.md` (which focuses on setup/run instructions).

---

## 1. High-level overview

EPL Assistant is a natural-language Q&A app for the English Premier League.
A user can ask things like *"Which club is leading the table?"* or *"Who are
the top scorers?"* and get an answer grounded in **live data**, not just the
LLM's possibly-stale training knowledge.

It combines three independent data sources at answer time:

| Source | What it provides | Technology |
|---|---|---|
| **Live sports data** | Current standings, top scorers, fixtures/results | football-data.org REST API |
| **Background knowledge** | Club history, stadiums, competition rules/trivia | Local RAG: Chroma vector DB + local embeddings |
| **Reasoning/synthesis** | Turns raw data + question into a natural-language answer | Custom internal LLM API (Sapient AI Products) |

No OpenAI key and no paid vector DB are required — the LLM is your
organization's internal/custom chat-completions endpoint, and the vector
store runs entirely locally and for free.

---

## 2. Component diagram

```
┌─────────────────────────────┐
│   Streamlit UI               │   epl_app/ui/ui.py
│   (3 tabs: Standings,        │   - calls backend over plain HTTP (requests)
│    Top Scorers, Ask)         │
└───────────────┬──────────────┘
                 │ HTTP (localhost:8000)
                 ▼
┌──────────────────────────────────────────────────────────┐
│  FastAPI backend — epl_app/main.py                        │
│                                                            │
│  GET  /health              liveness check                 │
│  GET  /standings           raw live standings (JSON)       │
│  GET  /scorers              raw live top scorers (JSON)     │
│  GET  /matches              raw live fixtures/results        │
│  POST /ask                  LangGraph-orchestrated Q&A        │
│  POST /ask-simple           same Q&A logic, no graph (debug)  │
└───────┬───────────────────────────────┬───────────────────┘
        │                               │
        │ (raw data endpoints)          │ (/ask, /ask-simple)
        ▼                               ▼
┌──────────────────────┐   ┌─────────────────────────────────────┐
│ football_data_client  │   │ orchestrator.py (LangGraph)          │
│  .py                  │   │   fetch_context_node →               │
│  - calls football-     │   │   generate_answer_node               │
│    data.org v4 API     │   │                                       │
│  - 5-min in-memory     │   │ agents/epl_agent.py                  │
│    cache per endpoint   │   │   build_context(question):            │
└──────────────────────┘   │     - decide if standings/scorers      │
                             │       are needed (keyword heuristics)  │
                             │     - call football_data_client        │
                             │     - call rag.query_knowledge()        │
                             │     - concatenate into one context blob │
                             └───────────────┬─────────────────────┘
                                             │
                             ┌───────────────┴─────────────────────┐
                             ▼                                     ▼
                  ┌─────────────────────┐             ┌─────────────────────────┐
                  │ rag.py                │             │ llm_client.py             │
                  │  - Chroma vector store │             │  - calls custom LLM API    │
                  │  - HuggingFace local    │             │    (Sapient AI Products)   │
                  │    embeddings           │             │  - builds Authorization +  │
                  │    (all-MiniLM-L6-v2)   │             │    X-App-Authorization      │
                  │  - persisted to         │             │    headers                  │
                  │    ./chroma_store/      │             │  - parses response JSON     │
                  └─────────────────────┘             └─────────────────────────┘
```

---

## 3. Request flow: `POST /ask` (the core feature)

This is the most important flow — answering a free-form question like
*"Which club is leading the table?"*.

1. **UI → Backend**
   `ui.py`'s "Ask a Question" tab sends `POST /ask` with `{"question": "..."}`.

2. **FastAPI endpoint (`main.py::ask`)**
   Builds an initial LangGraph state:
   ```python
   state = {"question": "...", "context": None, "answer": None}
   result = workflow.invoke(state)
   ```
   `workflow` is a compiled LangGraph graph built once at startup by
   `orchestrator.build_epl_graph()`.

3. **LangGraph node 1 — `fetch_context_node`** (`orchestrator.py`)
   Delegates to `epl_agent.build_context(question)`, which:
   - **Decides what live data is relevant** using simple keyword heuristics
     (`_needs_standings`, `_needs_scorers` in `agents/epl_agent.py`).
     - `_needs_standings` currently *always* returns `True` — standings are
       cheap (cached) and useful context for almost any question.
     - `_needs_scorers` triggers only if the question mentions goals/scorers/
       striker/golden boot, etc.
   - **Fetches live data** via `football_data_client.py`:
     - `get_standings()` → `GET /competitions/PL/standings` on football-data.org
     - `get_scorers(limit=10)` → `GET /competitions/PL/scorers`
     - Both are turned into compact pipe-delimited text tables by
       `summarize_standings()` / `summarize_scorers()` — this keeps the LLM
       prompt small and easy for the model to read (no need to dump full JSON).
   - **Fetches background knowledge** via `rag.query_knowledge(question, k=3)`:
     - Embeds the question using the same local embedding model used at
       ingest time, does a similarity search against the Chroma collection,
       and returns the top 3 matching chunks (club history, stadiums, rules).
   - **Concatenates everything** into one `context` string with `##` section
     headers: `## Current Premier League Standings`, `## Top Scorers`,
     `## Background Knowledge`.
   - Any individual failure (e.g. football-data.org key missing, RAG error)
     is caught and turned into an inline `(unavailable: ...)` note rather
     than crashing the whole request — the app **degrades gracefully**.

4. **LangGraph node 2 — `generate_answer_node`** (`orchestrator.py`)
   - Builds a single prompt combining:
     - `SYSTEM_PROMPT` (instructs the LLM to answer *only* from the given
       context, and to say so if it can't),
     - the `context` string gathered above,
     - the original `question`.
   - **Important design choice**: this is sent as a *single user-role
     message*, not a separate `system` + `user` message pair. The custom
     LLM API's documented example only shows a `role: "user"` message, so
     the app doesn't assume `system` role support — it folds the system
     instructions directly into the user message content.
   - Calls `llm_client.chat(messages)` to get the final natural-language
     answer. On failure, the error is caught and a friendly fallback message
     is returned instead of propagating an exception.

5. **Backend → UI**
   `main.py` returns `{question, answer, context, response_time}`. The UI
   displays `answer` prominently and puts the raw `context` behind an
   expandable "Show context used" section — useful for understanding *why*
   the LLM said what it said, and for debugging if an answer looks wrong.

`POST /ask-simple` runs the exact same two steps (`build_context` then an
LLM call) but as a plain Python function call (`agents/epl_agent.answer_question`)
instead of going through the LangGraph graph. It exists purely for debugging/
comparison — if `/ask` ever misbehaves, `/ask-simple` helps isolate whether
the issue is in the graph wiring or in the underlying agent logic (it isn't,
today — both paths call the same code).

---

## 4. The custom LLM client (`llm_client.py`)

Rather than using `langchain-openai` (as the original trip_planner app did),
this app talks to an internal/custom chat-completions API over plain HTTP.

**Request shape sent:**
```http
POST https://uat.sapientaiproducts.com/api/v1/llm/chat/completions
Authorization: Bearer <LLM_API_TOKEN>
X-App-Authorization: Bearer <LLM_APP_TOKEN>
Content-Type: application/json

{"messages": [{"role": "user", "content": "<system+context+question>"}]}
```

**Token normalization quirk (important):** `.env` values for
`LLM_API_TOKEN`/`LLM_APP_TOKEN` can be stored either as a raw JWT or already
prefixed with `Bearer `. The internal `_as_bearer()` helper strips any
existing `Bearer ` prefix and re-adds exactly one, so the header is never
accidentally doubled into `Bearer Bearer eyJ...` (which the API correctly
rejects with `401 Unauthorized` — this was an actual bug hit and fixed
during development).

**Response parsing:** `_extract_content()` is deliberately tolerant and
tries several common shapes in order:
1. OpenAI-style: `choices[0].message.content`
2. OpenAI-style (older/completions): `choices[0].text`
3. Flat `content` field
4. Flat `response` field
5. `message.content` (non-list "message" object)

If none match, it raises `LLMClientError` with the raw response body
(truncated) so you can see exactly what shape to add support for.

**LangChain compatibility (optional, unused by default):** the file also
defines `SapientChatModel`, a minimal `langchain_core.BaseChatModel`
subclass wrapping the same `chat()` function. This isn't wired into the
current agent/orchestrator code (which calls `chat()` directly for
simplicity), but it's available if you later want to use LangChain
abstractions like `RetrievalQA` or agent executors with this custom LLM,
the same way the original trip_planner app used `ChatOpenAI`.

---

## 5. Live sports data (`football_data_client.py`)

Talks to **football-data.org v4**, a free-tier REST API for football data.

- Auth: `X-Auth-Token: <FOOTBALL_DATA_API_KEY>` header (not Bearer — this is
  football-data.org's own scheme, separate from the custom LLM auth).
- Endpoints used:
  - `GET /competitions/PL/standings` — full league table
  - `GET /competitions/PL/scorers?limit=N` — top scorers
  - `GET /competitions/PL/matches?status=&matchday=` — fixtures/results
- **Caching**: the free tier allows only ~10 requests/minute. A simple
  in-memory dict (`_CACHE`) keyed by `f"{path}?{params}"` stores each
  response for 5 minutes (`_CACHE_TTL_SECONDS`). This means rapid repeated
  questions (e.g. multiple users asking standings-related questions within
  5 minutes) hit the cache instead of the live API, avoiding rate-limit
  errors. The cache is per-process and in-memory — it resets when the
  FastAPI server restarts, and isn't shared across multiple server
  instances.
- **Summarization helpers**: `summarize_standings()` and
  `summarize_scorers()` convert the (fairly deeply nested) JSON into flat,
  pipe-delimited text tables. This is purely for LLM context efficiency —
  it's much cheaper (fewer tokens) and more reliable for the LLM to reason
  over a compact table than a large raw JSON blob.
- **Error handling**: a missing API key or any network/HTTP error raises
  `FootballDataError` with a descriptive message; callers (the agent) catch
  this and continue with whatever other context is available rather than
  failing the whole request.

---

## 6. Local RAG store (`rag.py` + `ingest_docs.py`)

This provides background knowledge the live stats API doesn't have —
club history, stadium facts, and competition rules/trivia — entirely for
free and entirely locally (no Pinecone, no OpenAI embeddings API).

### Storage & embeddings
- **Vector store**: [Chroma](https://www.trychroma.com/), via
  `langchain_chroma.Chroma`. Persisted to disk at `CHROMA_PERSIST_DIR`
  (default `./chroma_store/`), so ingested data survives process restarts.
- **Embeddings**: `langchain_huggingface.HuggingFaceEmbeddings` running the
  `sentence-transformers/all-MiniLM-L6-v2` model **locally** (downloaded
  once from Hugging Face Hub and cached under
  `~/.cache/huggingface/hub/`). No API key, no per-call cost, no network
  dependency after the first download.
- `get_embeddings()` and `get_vectorstore()` use module-level singletons
  (`_embeddings`, `_vectorstore`) so the (relatively slow to load) embedding
  model and Chroma client are only initialized once per process, not once
  per request.

### Source documents (`epl_app/data/*.txt`)
Three plain-text files, each covering a different topic:
- `club_history.txt` — league title history, famous achievements
- `stadiums.txt` — home grounds, capacities, nicknames
- `rules_trivia.txt` — competition structure, points system, "Big Six", etc.

### Ingestion (`ingest_docs.py`)
Run manually (not part of the live request path) whenever you add/change
documents:
```bash
python -m epl_app.ingest_docs
```
Steps:
1. Loads every `.txt` file in `epl_app/data/`.
2. Splits each file into ~500-character chunks (`RecursiveCharacterTextSplitter`,
   50-char overlap) using `langchain_text_splitters` — keeps each chunk small
   enough to be a focused, independently-retrievable unit of context.
3. Tags each chunk with `metadata={"source": "<filename>"}` for traceability.
4. Calls `rag.ingest_documents(docs, reset=True)`.
   - `reset=True` **clears all existing vectors in the collection first**
     (`store.delete(ids=store.get()["ids"])`) before adding the new ones.
     This makes the script **idempotent** — running it multiple times
     produces the same final state instead of duplicating every chunk on
     each run (a bug that was caught and fixed during development).

### Retrieval at query time (`rag.query_knowledge`)
`store.similarity_search(question, k=3)` embeds the question with the same
model used at ingest time and returns the 3 most similar chunks (cosine
similarity under the hood, Chroma's default). `summarize_knowledge()` then
formats them as `[source_file] chunk text` blocks for inclusion in the LLM
prompt, so the model can also see which document a fact came from.

---

## 7. LangGraph orchestration (`orchestrator.py`)

Rather than calling `build_context()` then `chat()` as two plain function
calls, the `/ask` endpoint routes through an explicit **LangGraph
`StateGraph`**:

```python
class EPLState(TypedDict):
    question: str
    context: Optional[str]
    answer: Optional[str]
```

```
fetch_context (fetch_context_node)
        │
        ▼
generate_answer (generate_answer_node)
```

- `set_entry_point("fetch_context")` + `add_edge("fetch_context",
  "generate_answer")` wires a simple linear two-node pipeline.
- `build_epl_graph()` is called **once** at FastAPI startup (`main.py`,
  module level: `workflow = build_epl_graph()`) and the compiled graph is
  reused across every `/ask` request — compilation isn't repeated per call.
- Each node receives and returns the full `EPLState` dict, mutating it in
  place (`state["context"] = ...`, `state["answer"] = ...`) and passing it
  to the next node.

**Why use a graph for just two steps?** It's intentionally over-engineered
for the current simplicity, mirroring the pattern used in the reference
`trip_planner` app. The benefit is extensibility: adding new behavior later
(e.g. a conditional branch that asks a clarifying question if the query is
ambiguous, a dedicated `fetch_fixtures_node` for "when do they play next"
questions, or a `check_cache_node`) is a matter of adding nodes/edges to this
file without restructuring the request-handling code in `main.py`.

---

## 8. FastAPI backend (`main.py`)

| Endpoint | Method | Purpose | Backing logic |
|---|---|---|---|
| `/health` | GET | Liveness probe | returns static `{"status": "ok"}` |
| `/standings` | GET | Raw live PL table + text summary | `football_data_client.get_standings()` |
| `/scorers` | GET | Raw live top scorers + text summary | `football_data_client.get_scorers()` |
| `/matches` | GET | Raw fixtures/results, optional `status`/`matchday` filters | `football_data_client.get_matches()` |
| `/ask` | POST | Natural-language Q&A (LangGraph path) | `orchestrator.build_epl_graph()` |
| `/ask-simple` | POST | Natural-language Q&A (direct function-call path, no graph) | `agents.epl_agent.answer_question()` |

- `load_dotenv()` is called at the very top of `main.py`, before any other
  app imports, so `config.py`'s `Settings` class (which also calls
  `load_dotenv()` defensively) always sees variables from `.env` in the
  current working directory.
- Every endpoint wraps its logic in try/except and converts internal
  exceptions into appropriate `HTTPException`s (`502` for upstream data
  provider failures, `500` for internal/LLM failures) with the original
  error message in `detail`, rather than leaking raw stack traces to
  clients while still logging the full exception server-side
  (`exc_info=True` on the `/ask` and `/ask-simple` handlers).
- An `@app.on_event("startup")` hook logs a one-line "API started" message —
  useful for confirming the process is actually up in logs/console.

---

## 9. Streamlit UI (`epl_app/ui/ui.py`)

A single-page app with three tabs, each independent and calling the backend
over plain HTTP via the `requests` library (no shared session state needed
between tabs since there's no multi-turn conversation in this app, unlike
trip_planner's chat UI):

1. **📊 Standings** — "Refresh Standings" button calls `GET /standings`,
   flattens the nested JSON into a list of row dicts, and renders it as a
   `st.dataframe` (Position, Club, Played, Won, Drawn, Lost, GD, Points).
2. **🥅 Top Scorers** — "Refresh Top Scorers" button calls `GET /scorers`,
   renders Rank/Player/Club/Goals as a `st.dataframe`.
3. **💬 Ask a Question** — free-text input + "Ask" button calls `POST /ask`,
   displays the `answer` as markdown, shows the response time as a caption,
   and puts the full `context` string behind a collapsible
   `st.expander("Show context used")` — this is the main debugging/
   transparency aid: if the LLM gives a wrong or vague answer, you can
   immediately inspect exactly what data it was given.

All three tabs independently handle request failures with `st.error(...)`,
so one broken data source (e.g. missing API key) doesn't crash the whole UI.

---

## 10. Configuration (`config.py` + `.env`)

All environment-dependent values are centralized in one `Settings` class so
nothing else in the codebase calls `os.getenv()` directly:

| Variable | Purpose | Default |
|---|---|---|
| `LLM_API_URL` | Custom LLM chat-completions endpoint | Sapient UAT URL |
| `LLM_API_TOKEN` | `Authorization` bearer token | *(required)* |
| `LLM_APP_TOKEN` | `X-App-Authorization` bearer token | falls back to `LLM_API_TOKEN` if unset |
| `LLM_TIMEOUT_SECONDS` | HTTP timeout for LLM calls | `60` |
| `FOOTBALL_DATA_API_KEY` | football-data.org free API key | *(required for live data)* |
| `FOOTBALL_DATA_BASE_URL` | API base URL | `https://api.football-data.org/v4` |
| `PL_COMPETITION_CODE` | Competition code | `PL` (Premier League) |
| `CHROMA_PERSIST_DIR` | Local vector DB folder | `./chroma_store` |
| `CHROMA_COLLECTION_NAME` | Chroma collection name | `epl_knowledge` |
| `EMBEDDING_MODEL_NAME` | HuggingFace embedding model | `sentence-transformers/all-MiniLM-L6-v2` |

`Settings` is instantiated once as a module-level singleton (`settings =
Settings()`) and imported everywhere (`from epl_app.config import
settings`), so all modules see a single consistent configuration snapshot
loaded at process start.

---

## 11. End-to-end example trace

**User asks (via Streamlit):** *"Which club is leading the table?"*

1. UI → `POST /ask {"question": "Which club is leading the table?"}`
2. `main.py::ask` builds `EPLState` and invokes the LangGraph workflow.
3. `fetch_context_node` → `epl_agent.build_context(...)`:
   - `_needs_standings` → `True` (always) → fetches live standings from
     football-data.org (or returns cached result if fetched in the last 5
     min) → formatted as a Pos/Club/Played/.../Points text table.
   - `_needs_scorers` → `False` (no goal-related keywords) → skipped.
   - `rag.query_knowledge(...)` → returns top-3 similar background chunks
     (likely something from `club_history.txt` given the semantic overlap
     with "leading"/"table"/titles).
   - All three joined into one `context` string.
4. `generate_answer_node` → builds one user message:
   ```
   You are an expert Premier League assistant. ... ONLY the CONTEXT ...

   CONTEXT:
   ## Current Premier League Standings
   Pos | Club | Played | Won | Drawn | Lost | GD | Points
   1 | Arsenal | 12 | 9 | 2 | 1 | 18 | 29
   2 | Manchester City | 12 | 8 | 3 | 1 | 15 | 27
   ...

   ## Background Knowledge
   [club_history.txt] Manchester City have won the most Premier League
   titles in the 2010s and 2020s...

   QUESTION:
   Which club is leading the table?
   ```
   → `llm_client.chat(...)` → custom LLM API → e.g. *"Arsenal are currently
   leading the Premier League table with 29 points after 12 games."*
5. Response flows back through `generate_answer_node` → `workflow.invoke`
   → `main.py` → JSON response → Streamlit renders the answer and (if
   expanded) the full context used to produce it.

---

## 12. Known constraints / design trade-offs

- **Keyword-based routing, not LLM-based**: whether to fetch scorers data is
  decided by simple substring matching (`_needs_scorers`), not by asking the
  LLM to classify intent first. This is fast and free but means questions
  that don't literally contain words like "scorer"/"goal" won't trigger that
  data fetch even if relevant. Standings are always fetched as a safe
  default. This is deliberately simple — a natural extension point would be
  an LLM-based or LangGraph-conditional-edge router.
- **In-memory cache**: resets on server restart, not shared across multiple
  server processes/instances — fine for a single-instance demo, not for
  horizontally-scaled production deployment.
- **Chroma persistence is local disk**: fine for a single-machine demo; for
  multi-user/production use you'd want either a shared Chroma server mode or
  a managed vector DB.
- **Single LLM message, no conversation memory**: each `/ask` call is
  stateless — there's no multi-turn chat history (unlike trip_planner's
  `/chat-trip`), so follow-up questions like "and who's second?" won't have
  context from the previous question.
