"""
Core agent logic: given a user question about the Premier League, decide what
live data to fetch (standings / scorers / matches), optionally pull background
knowledge from the local RAG store, and ask the LLM to answer using that
context only.
"""
from typing import Any, Dict

from epl_app import football_data_client as fd
from epl_app import rag
from epl_app.llm_client import chat
from epl_app.logger import get_logger

logger = get_logger("epl_agent")

SYSTEM_PROMPT = """You are an expert Premier League assistant. Answer the
user's question using ONLY the CONTEXT provided below (live standings,
stats, and background knowledge). Be concise and specific — cite club names,
positions, and numbers from the context when relevant.

If the context does not contain enough information to answer confidently,
say so clearly instead of guessing."""


def _needs_scorers(question: str) -> bool:
    keywords = ["scorer", "goal", "top scorer", "striker", "golden boot"]
    q = question.lower()
    return any(k in q for k in keywords)


def _needs_standings(question: str) -> bool:
    keywords = [
        "standing", "table", "leading", "top of the table", "position",
        "points", "rank", "first place", "bottom", "relegation", "won", "lost",
        "played", "draw",
    ]
    q = question.lower()
    return any(k in q for k in keywords) or True  # default: always include standings


def build_context(question: str) -> str:
    """Gather live + background context relevant to the question."""
    context_parts = []

    if _needs_standings(question):
        try:
            standings = fd.get_standings()
            context_parts.append("## Current Premier League Standings\n" + fd.summarize_standings(standings))
        except Exception as e:
            logger.error(f"Failed to fetch standings: {e}")
            context_parts.append("## Current Premier League Standings\n(unavailable: " + str(e) + ")")

    if _needs_scorers(question):
        try:
            scorers = fd.get_scorers(limit=10)
            context_parts.append("## Top Scorers\n" + fd.summarize_scorers(scorers))
        except Exception as e:
            logger.error(f"Failed to fetch scorers: {e}")
            context_parts.append("## Top Scorers\n(unavailable: " + str(e) + ")")

    try:
        docs = rag.query_knowledge(question, k=3)
        if docs:
            context_parts.append("## Background Knowledge\n" + rag.summarize_knowledge(docs))
    except Exception as e:
        logger.error(f"RAG lookup failed: {e}")

    return "\n\n".join(context_parts)


def answer_question(question: str) -> Dict[str, Any]:
    """Main entry point: answer a free-form EPL question."""
    context = build_context(question)

    # NOTE: the custom LLM API's documented example only shows a single
    # "user" role message, so we fold the system prompt into the user
    # message rather than assuming "system" role support.
    messages = [
        {
            "role": "user",
            "content": (
                f"{SYSTEM_PROMPT}\n\nCONTEXT:\n{context}\n\nQUESTION:\n{question}"
            ),
        },
    ]

    try:
        answer = chat(messages)
    except Exception as e:
        logger.error(f"LLM call failed: {e}")
        answer = f"Sorry, I couldn't generate an answer right now: {e}"

    return {"question": question, "answer": answer, "context": context}
