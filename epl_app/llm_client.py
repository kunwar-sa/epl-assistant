"""
Thin client for the custom Sapient AI Products LLM chat-completions API.

The API shape is:
POST {LLM_API_URL}
Headers:
    Authorization: Bearer <token>
    X-App-Authorization: Bearer <token>
Body:
    {"messages": [{"role": "user", "content": "..."}]}

This module exposes a small `chat()` helper plus a LangChain-compatible
`SapientChatModel` so the rest of the app (agents, LangGraph nodes) can be
written in a provider-agnostic way.
"""
import json
import requests
from typing import Any, List, Optional

from epl_app.config import settings
from epl_app.logger import get_logger

logger = get_logger("llm_client")


class LLMClientError(Exception):
    pass


def chat(messages: List[dict], timeout: Optional[int] = None) -> str:
    """Call the custom LLM API with a list of {role, content} messages.

    Returns the assistant's reply text.
    """
    if not settings.LLM_API_TOKEN:
        raise LLMClientError(
            "LLM_API_TOKEN is not set. Add it to your .env file."
        )

    def _as_bearer(token: str) -> str:
        """Accept tokens stored either as a raw JWT or already prefixed with
        'Bearer ' in .env, and always produce exactly one 'Bearer ' prefix."""
        token = token.strip()
        if token.lower().startswith("bearer "):
            token = token[len("bearer "):].strip()
        return f"Bearer {token}"

    headers = {
        "Authorization": _as_bearer(settings.LLM_API_TOKEN),
        "X-App-Authorization": _as_bearer(settings.LLM_APP_TOKEN or settings.LLM_API_TOKEN),
        "Content-Type": "application/json",
    }
    payload = {"messages": messages}

    try:
        resp = requests.post(
            settings.LLM_API_URL,
            headers=headers,
            json=payload,
            timeout=timeout or settings.LLM_TIMEOUT_SECONDS,
        )
        resp.raise_for_status()
    except requests.exceptions.RequestException as e:
        logger.error(f"LLM API call failed: {e}")
        raise LLMClientError(f"LLM API call failed: {e}") from e

    data = resp.json()
    return _extract_content(data)


def _extract_content(data: dict) -> str:
    """Best-effort extraction of the reply text, tolerant of a few common
    response shapes (OpenAI-style choices[], or a flat content/response field).
    """
    try:
        if "choices" in data:
            choice = data["choices"][0]
            if "message" in choice:
                return choice["message"]["content"]
            if "text" in choice:
                return choice["text"]
        if "content" in data:
            return data["content"]
        if "response" in data:
            return data["response"]
        if "message" in data and isinstance(data["message"], dict):
            return data["message"].get("content", "")
    except (KeyError, IndexError, TypeError) as e:
        logger.error(f"Unexpected LLM response shape: {e}; raw={json.dumps(data)[:500]}")

    raise LLMClientError(f"Could not parse LLM response: {json.dumps(data)[:500]}")


# ---------------- Optional LangChain-compatible wrapper ---------------- #
try:
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import (
        AIMessage,
        BaseMessage,
        HumanMessage,
        SystemMessage,
    )
    from langchain_core.outputs import ChatGeneration, ChatResult

    def _to_api_messages(messages: List[BaseMessage]) -> List[dict]:
        role_map = {"human": "user", "ai": "assistant", "system": "system"}
        out = []
        for m in messages:
            role = role_map.get(m.type, "user")
            out.append({"role": role, "content": m.content})
        return out

    class SapientChatModel(BaseChatModel):
        """Minimal LangChain BaseChatModel wrapping the Sapient LLM API."""

        model_name: str = "sapient-default"

        @property
        def _llm_type(self) -> str:
            return "sapient-chat-model"

        def _generate(
            self,
            messages: List[BaseMessage],
            stop: Optional[List[str]] = None,
            run_manager: Optional[Any] = None,
            **kwargs: Any,
        ) -> ChatResult:
            api_messages = _to_api_messages(messages)
            content = chat(api_messages)
            message = AIMessage(content=content)
            generation = ChatGeneration(message=message)
            return ChatResult(generations=[generation])

except ImportError:  # langchain_core not installed yet
    SapientChatModel = None  # type: ignore
