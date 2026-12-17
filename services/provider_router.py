"""OpenAI-primary provider routing with transient-error Gemini fallback."""

from __future__ import annotations

import asyncio
from typing import Any, Callable

from services.openai_provider import OpenAIProviderError, OpenAIResponsesProvider
from services.orchestrator import OrchestratorAgent
from services.verification import AnswerVerificationAgent


def is_retryable_provider_error(exc: BaseException) -> bool:
    status = getattr(exc, "status_code", getattr(exc, "code", None))
    if status in {429, 500, 502, 503, 504}:
        return True
    if isinstance(exc, (TimeoutError, ConnectionError, OSError, asyncio.TimeoutError)):
        return True
    return type(exc).__name__ in {"APIConnectionError", "APITimeoutError", "Timeout", "ConnectError"}


is_retryable_gemini_error = is_retryable_provider_error


def _unavailable(partial: dict[str, Any] | None = None, warning: str = "") -> dict[str, Any]:
    partial = partial or {}
    return {
        **partial,
        "status": "needs_review",
        "answer": "目前 AI 服務暫時無法使用，請稍後重試。",
        "warnings": list(partial.get("warnings", [])) + ([warning] if warning else []),
        "provider": partial.get("provider", "OpenAI"),
        "fallback_used": partial.get("fallback_used", False),
    }


async def run_with_provider_fallback(
    question: str,
    clients: Any,
    openai_client: Any,
    *,
    max_tool_calls: int = 8,
    gemini_client_factory: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """Try OpenAI first; use Gemini only for classified transient OpenAI failures."""
    provider = OpenAIResponsesProvider(openai_client, max_tool_calls=max_tool_calls)
    try:
        result = await provider.run(question, clients)
        result["fallback_used"] = False
        return result
    except OpenAIProviderError as exc:
        partial = exc.partial_result
        if not is_retryable_provider_error(exc.__cause__ or exc):
            return _unavailable(partial, f"OpenAI request failed: {exc.args[0]}.")
    except Exception as exc:
        if not is_retryable_provider_error(exc):
            return _unavailable(warning=f"OpenAI request failed: {type(exc).__name__}.")
        partial = {}

    if gemini_client_factory is None:
        return _unavailable(partial, "OpenAI transient failure; Gemini fallback is unavailable.")

    gemini = None
    try:
        gemini = gemini_client_factory()
        fallback = await OrchestratorAgent(gemini, max_tool_calls=max_tool_calls).run(
            question, clients, propagate_provider_errors=True
        )
        fallback["provider"] = "Gemini"
        fallback["fallback_used"] = True
        fallback["warnings"] = list(fallback.get("warnings", []))
        fallback["warnings"].append("OpenAI temporarily unavailable; Gemini fallback was used.")
        return fallback
    except Exception as exc:
        return _unavailable(partial, f"Both providers failed; Gemini error: {type(exc).__name__}.")
    finally:
        close = getattr(gemini, "close", None)
        if callable(close):
            close()
