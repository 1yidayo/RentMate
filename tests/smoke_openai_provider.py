"""Fake provider tests using real MCP STDIO servers and an isolated SQLite DB."""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from services.mcp_client import RentMateMCPClient
from services.provider_router import is_retryable_gemini_error, run_with_provider_fallback
from utils import db


ROOT = Path(__file__).resolve().parent.parent
FORMAL_DB = Path(db.DB_PATH).resolve()


def _read_count(path: Path) -> int:
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        return int(conn.execute("SELECT COUNT(*) FROM listings").fetchone()[0])
    finally:
        conn.close()


def _test_server_env(test_db: Path) -> dict[str, str]:
    paths = [str(ROOT)]
    paths.extend(item for item in os.environ.get("PYTHONPATH", "").split(os.pathsep) if item)
    return {
        "PYTHONPATH": os.pathsep.join(dict.fromkeys(paths)),
        "RENTMATE_MCP_TEST_DB_PATH": str(test_db.resolve()),
    }


class GeminiFailure(Exception):
    def __init__(self, status: int) -> None:
        super().__init__(f"simulated Gemini status {status}")
        self.code = status


class FakeGemini:
    def __init__(self, *, failure: int | None = None) -> None:
        self.calls = 0
        self.failure = failure
        self.models = SimpleNamespace(generate_content=self.generate_content)

    def generate_content(self, **_: Any) -> Any:
        self.calls += 1
        if self.failure is not None:
            raise GeminiFailure(self.failure)
        content = SimpleNamespace(parts=[SimpleNamespace(text="No tools needed.")])
        return SimpleNamespace(candidates=[SimpleNamespace(content=content)], text="No tools needed.")


class FakeResponse:
    def __init__(self, response_id: str, output: list[Any], output_text: str = "") -> None:
        self.id = response_id
        self.output = output
        self.output_text = output_text
        self.usage = SimpleNamespace(input_tokens=15, output_tokens=5, total_tokens=20)


class FakeOpenAIResponses:
    def __init__(self, scenario: str, *, fail: bool = False, fail_on_request: int = 1) -> None:
        self.scenario = scenario
        self.fail = fail
        self.fail_on_request = fail_on_request
        self.requests: list[dict[str, Any]] = []
        self.tool_outputs: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> FakeResponse:
        self.requests.append(kwargs)
        assert kwargs.get("reasoning") == {"effort": "low"}
        assert kwargs.get("model") == "gpt-6-luna"
        assert kwargs.get("parallel_tool_calls") is False
        if self.fail and len(self.requests) == self.fail_on_request:
            raise RuntimeError("simulated OpenAI outage")
        if len(self.requests) == 1:
            available = {tool["name"] for tool in kwargs["tools"]}
            assert available == {
                "list_listings", "get_listing", "search_knowledge",
                "get_knowledge_document", "list_knowledge_topics",
            }
            call_specs = {
                "data": [("list_listings", {"limit": 100, "offset": 0})],
                "wrong_reference": [("list_listings", {"limit": 100, "offset": 0})],
                "no_reference": [("list_listings", {"limit": 100, "offset": 0})],
                "wrong_number": [("list_listings", {"limit": 100, "offset": 0})],
                "listing": [("get_listing", {"listing_id": 1})],
                "knowledge": [("search_knowledge", {"query": "租屋簽約", "topic": None})],
                "mixed": [
                    ("list_listings", {"limit": 100, "offset": 0}),
                    ("search_knowledge", {"query": "租屋簽約", "topic": None}),
                ],
            }[self.scenario]
            function_calls = [
                SimpleNamespace(
                    type="function_call", name=name, arguments=json.dumps(args),
                    call_id=f"call_{index}",
                )
                for index, (name, args) in enumerate(call_specs, start=1)
            ]
            return FakeResponse("response_1", function_calls)

        assert kwargs.get("previous_response_id") == "response_1"
        self.tool_outputs = kwargs["input"]
        assert all(item["type"] == "function_call_output" for item in self.tool_outputs)
        assert kwargs.get("tool_choice") == "none"  # No additional call after the cap.
        decoded = [json.loads(item["output"]) for item in self.tool_outputs]
        names = {entry.get("tool") for entry in decoded if isinstance(entry, dict)}
        if self.scenario == "data":
            listing = min(decoded[0]["listings"], key=lambda row: row["rent"])
            text = f"目前最低租金是 {listing['rent']:,} 元 [listing:{listing['id']}]."
        elif self.scenario == "wrong_reference":
            listing = min(decoded[0]["listings"], key=lambda row: row["rent"])
            text = f"目前最低租金是 {listing['rent']:,} 元。【listing:999】"
        elif self.scenario == "no_reference":
            listing = min(decoded[0]["listings"], key=lambda row: row["rent"])
            text = f"目前最低租金是 {listing['rent']:,} 元。"
        elif self.scenario == "wrong_number":
            text = "目前最低租金是 6,000 元。【listing:2】"
        elif self.scenario == "listing":
            text = "Listing retrieved.【listing:1】"
        elif self.scenario == "knowledge":
            document = decoded[0]["results"][0]
            text = f"Knowledge document found.【doc:{document['document_id']}】"
        else:
            listing = min(decoded[0]["listings"], key=lambda row: row["rent"])
            document = decoded[1]["results"][0]
            text = (
                f"Lowest rent is {listing['rent']}.【listing:{listing['id']}】 "
                f"Knowledge source found.【doc:{document['document_id']}】"
            )
        return FakeResponse("response_2", [SimpleNamespace(type="message", content=[])], text)


class FakeOpenAI:
    def __init__(self, scenario: str, *, fail: bool = False, fail_on_request: int = 1) -> None:
        self.responses = FakeOpenAIResponses(
            scenario, fail=fail, fail_on_request=fail_on_request
        )
        self.close_count = 0

    def close(self) -> None:
        self.close_count += 1


async def _exercise(test_db: Path) -> None:
    for status in (429, 500, 502, 503, 504):
        assert is_retryable_gemini_error(GeminiFailure(status))
    assert is_retryable_gemini_error(TimeoutError("timeout"))
    assert is_retryable_gemini_error(ConnectionError("offline"))
    assert not is_retryable_gemini_error(GeminiFailure(400))
    assert not is_retryable_gemini_error(GeminiFailure(401))
    print("PASS fallback classifier: transient status/network errors only")

    previous_db_path = db.DB_PATH
    db.DB_PATH = test_db
    db.init_db()
    db.insert_listing({"title": "Test A", "rent": 9000, "has_ac": True})
    db.insert_listing({"title": "Test B", "rent": 7000, "has_ac": None})
    db.insert_listing({"title": "Test C", "rent": 11000, "has_ac": False})

    async with RentMateMCPClient(server_env=_test_server_env(test_db)) as clients:
        # Gemini succeeds: OpenAI must never be constructed.
        gemini_ok = FakeGemini()
        factory_calls: list[bool] = []
        result = await run_with_provider_fallback(
            "Say hello", clients, gemini_ok,
            openai_client_factory=lambda: factory_calls.append(True),
        )
        assert result["provider"] == "Gemini" and not result["fallback_used"]
        assert not factory_calls
        print("PASS Gemini success: OpenAI fallback was not created")

        # Exercise both retryable status codes with real MCP calls.
        for status, scenario in ((503, "data"), (429, "knowledge"), (503, "mixed"), (429, "listing")):
            gemini = FakeGemini(failure=status)
            openai = FakeOpenAI(scenario)
            result = await run_with_provider_fallback(
                "Find the minimum rent and relevant information", clients, gemini,
                max_tool_calls=2 if scenario == "mixed" else 1,
                openai_client_factory=lambda openai=openai: openai,
            )
            assert result["provider"] == "OpenAI" and result["fallback_used"]
            assert result["status"] == "verified", result
            assert result["tool_calls"]
            assert openai.close_count == 1
            assert len(openai.responses.requests) == 2
            assert openai.responses.tool_outputs
            assert openai.responses.requests[1]["previous_response_id"] == "response_1"
            if scenario == "data":
                assert result["tool_calls"][0]["tool"] == "list_listings"
                assert "7,000" in result["answer"]
                assert "【listing:2】" in result["answer"]
                assert result["usage"]["total_tokens"] == 40
                assert result["usage"]["requests"] == 2
            elif scenario == "knowledge":
                assert result["tool_calls"][0]["tool"] == "search_knowledge"
                assert "document" in result["answer"]
            elif scenario == "mixed":
                assert {call["server"] for call in result["tool_calls"]} == {
                    "rental_data", "rental_knowledge"
                }
            elif scenario == "listing":
                assert result["tool_calls"][0]["tool"] == "get_listing"
            print(f"PASS Gemini {status} → OpenAI {scenario}: MCP output returned and final answer verified")

        diagnostics = (
            ("wrong_reference", "Unknown evidence reference"),
            ("no_reference", "Uncited factual statement"),
            ("wrong_number", "Unsupported numeric claim"),
        )
        for scenario, warning_prefix in diagnostics:
            result = await run_with_provider_fallback(
                "目前最低租金是多少？", clients, FakeGemini(failure=503),
                max_tool_calls=1,
                openai_client_factory=lambda scenario=scenario: FakeOpenAI(scenario),
            )
            assert result["status"] == "needs_review", result
            assert any(warning.startswith(warning_prefix) for warning in result["warnings"]), result
            assert result["evidence"][0]["result"]["listings"]
            print(f"PASS AnswerVerification {scenario}: {result['warnings']}")

        # 401 is not a failover condition.
        unauthorized = FakeGemini(failure=401)
        forbidden_factory: list[bool] = []
        result = await run_with_provider_fallback(
            "Find a listing", clients, unauthorized,
            openai_client_factory=lambda: forbidden_factory.append(True),
        )
        assert result["provider"] == "Gemini" and not forbidden_factory
        assert "未產生回答" in result["answer"]
        print("PASS Gemini 401: no OpenAI fallback and no fabricated answer")

        # If both services fail, no success-looking answer may be returned.
        openai_failure = FakeOpenAI("data", fail=True)
        result = await run_with_provider_fallback(
            "Find the minimum rent", clients, FakeGemini(failure=503),
            openai_client_factory=lambda: openai_failure,
        )
        assert result["status"] == "needs_review"
        assert "皆無法使用" in result["answer"]
        assert not result["evidence"] and not result["tool_calls"]
        assert openai_failure.close_count == 1
        print("PASS both providers failed: explicit unavailable result, no fabricated answer")

        late_failure = FakeOpenAI("data", fail=True, fail_on_request=2)
        result = await run_with_provider_fallback(
            "Find the minimum rent", clients, FakeGemini(failure=503),
            openai_client_factory=lambda: late_failure,
        )
        assert result["status"] == "needs_review"
        assert not result["answer"].startswith("Lowest rent")
        assert result["tool_calls"][0]["tool"] == "list_listings"
        assert result["evidence"]
        assert late_failure.close_count == 1
        print("PASS OpenAI failed after MCP: retained actual tool evidence, no final answer")

    assert clients.data.session is None and clients.knowledge.session is None
    db.DB_PATH = previous_db_path


def main() -> None:
    before = _read_count(FORMAL_DB)
    with tempfile.TemporaryDirectory(prefix="rentmate_openai_mcp_") as temp_dir:
        asyncio.run(_exercise(Path(temp_dir) / "provider_test.db"))
    after = _read_count(FORMAL_DB)
    assert before == after == 81, (before, after)
    print(f"PASS formal DB read-only count: before={before}, after={after}")


if __name__ == "__main__":
    main()
