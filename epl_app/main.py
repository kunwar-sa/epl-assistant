from dotenv import load_dotenv
load_dotenv()

import time
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from epl_app import football_data_client as fd
from epl_app.orchestrator import build_epl_graph, EPLState
from epl_app.agents import epl_agent
from epl_app.logger import get_logger

logger = get_logger("main")

app = FastAPI(title="EPL Assistant", version="0.1")
workflow = build_epl_graph()


class AskQuery(BaseModel):
    question: str


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.on_event("startup")
async def startup_event():
    logger.info("EPL Assistant API started.")


# ---------------- Raw data endpoints ---------------- #
@app.get("/standings")
async def standings():
    try:
        data = fd.get_standings()
        return {"standings": data, "summary": fd.summarize_standings(data)}
    except Exception as e:
        logger.error(f"Standings fetch failed: {e}")
        raise HTTPException(status_code=502, detail=str(e))


@app.get("/scorers")
async def scorers(limit: int = 10):
    try:
        data = fd.get_scorers(limit=limit)
        return {"scorers": data, "summary": fd.summarize_scorers(data)}
    except Exception as e:
        logger.error(f"Scorers fetch failed: {e}")
        raise HTTPException(status_code=502, detail=str(e))


@app.get("/matches")
async def matches(status: str | None = None, matchday: int | None = None):
    try:
        return fd.get_matches(status=status, matchday=matchday)
    except Exception as e:
        logger.error(f"Matches fetch failed: {e}")
        raise HTTPException(status_code=502, detail=str(e))


# ---------------- Q&A endpoint (LangGraph orchestrated) ---------------- #
@app.post("/ask")
async def ask(query: AskQuery):
    logger.info(f"Received question: {query.question}")
    try:
        start = time.time()
        state: EPLState = {"question": query.question, "context": None, "answer": None}
        result = workflow.invoke(state)
        duration = time.time() - start
        logger.info(f"Answered in {duration:.2f}s")
        return {
            "question": query.question,
            "answer": result["answer"],
            "context": result["context"],
            "response_time": f"{duration:.2f}s",
        }
    except Exception as e:
        logger.error(f"/ask failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to answer question: {e}")


# ---------------- Simple (non-graph) Q&A, for comparison/debugging ---------------- #
@app.post("/ask-simple")
async def ask_simple(query: AskQuery):
    try:
        start = time.time()
        result = epl_agent.answer_question(query.question)
        duration = time.time() - start
        result["response_time"] = f"{duration:.2f}s"
        return result
    except Exception as e:
        logger.error(f"/ask-simple failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to answer question: {e}")
