"""Offline provider-priority routing checks with fake provider adapters."""

import asyncio
from unittest.mock import patch

from services import provider_router


class HttpError(Exception):
    def __init__(self, status_code):
        self.status_code = status_code


class FakeOpenAIAdapter:
    def __init__(self, outcome):
        self.outcome = outcome

    async def run(self, question, clients):
        if isinstance(self.outcome, Exception):
            raise provider_router.OpenAIProviderError(
                type(self.outcome).__name__, {"evidence": [], "tool_calls": [], "warnings": []}
            ) from self.outcome
        return {"status": "verified", "answer": "OpenAI answer", "warnings": [], "provider": "OpenAI"}


class FakeGemini:
    def close(self):
        self.closed = True


async def check():
    gemini_created = []
    with patch.object(provider_router, "OpenAIResponsesProvider", lambda *a, **k: FakeOpenAIAdapter("ok")):
        result = await provider_router.run_with_provider_fallback(
            "question", object(), object(), gemini_client_factory=lambda: gemini_created.append(True)
        )
    assert result["provider"] == "OpenAI" and result["fallback_used"] is False
    assert not gemini_created
    print("PASS OpenAI succeeds: Gemini not constructed")

    for status in (429, 503):
        gemini = FakeGemini()
        with patch.object(provider_router, "OpenAIResponsesProvider", lambda *a, **k: FakeOpenAIAdapter(HttpError(status))), patch.object(
            provider_router, "OrchestratorAgent", lambda *a, **k: type("Fallback", (), {
                "run": lambda self, *args, **kwargs: asyncio.sleep(0, result={
                    "status": "verified", "answer": "Gemini answer", "warnings": [],
                    "evidence": [], "tool_calls": []
                })
            })()
        ):
            result = await provider_router.run_with_provider_fallback(
                "question", object(), object(), gemini_client_factory=lambda: gemini
            )
        assert result["provider"] == "Gemini" and result["fallback_used"] is True
        assert gemini.closed
        print(f"PASS OpenAI {status}: Gemini fallback and client closed")

    for status in (400, 401, 403):
        made = []
        with patch.object(provider_router, "OpenAIResponsesProvider", lambda *a, **k: FakeOpenAIAdapter(HttpError(status))):
            result = await provider_router.run_with_provider_fallback(
                "question", object(), object(), gemini_client_factory=lambda: made.append(True)
            )
        assert result["status"] == "needs_review" and not made
        assert "暫時無法使用" in result["answer"]
        print(f"PASS OpenAI {status}: no Gemini fallback, no fabricated answer")


if __name__ == "__main__":
    asyncio.run(check())
