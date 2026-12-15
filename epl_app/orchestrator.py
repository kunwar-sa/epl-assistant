"""
LangGraph orchestration for the EPL assistant.

Flow:
    fetch_context -> generate_answer

Kept as an explicit graph (rather than a single function) so it mirrors the
trip_planner project's pattern and is easy to extend later (e.g. add a
"needs_clarification" branch, or a fixtures/injury-news node).
"""
from typing import TypedDict, Optional

from langgraph.graph import StateGraph

from epl_app.agents import epl_agent
from epl_app.logger import get_logger

logger = get_logger("orchestrator")


class EPLState(TypedDict):
    question: str
    context: Optional[str]
    answer: Optional[str]


def fetch_context_node(state: EPLState) -> EPLState:
    logger.info(f"Fetching context for question: {state['question']}")
    state["context"] = epl_agent.build_context(state["question"])
    return state


def generate_answer_node(state: EPLState) -> EPLState:
    logger.info("Generating answer from LLM")
    from epl_app.llm_client import chat
    from epl_app.agents.epl_agent import SYSTEM_PROMPT

    messages = [
        {
            "role": "user",
            "content": (
                f"{SYSTEM_PROMPT}\n\nCONTEXT:\n{state['context']}\n\n"
                f"QUESTION:\n{state['question']}"
            ),
        }
    ]
    try:
        state["answer"] = chat(messages)
    except Exception as e:
        logger.error(f"LLM call failed: {e}")
        state["answer"] = f"Sorry, I couldn't generate an answer right now: {e}"
    return state


def build_epl_graph():
    workflow = StateGraph(EPLState)
    workflow.add_node("fetch_context", fetch_context_node)
    workflow.add_node("generate_answer", generate_answer_node)

    workflow.set_entry_point("fetch_context")
    workflow.add_edge("fetch_context", "generate_answer")

    return workflow.compile()
