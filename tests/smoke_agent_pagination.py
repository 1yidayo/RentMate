"""Offline OpenAI/Gemini agent tests for automatic Rental Data pagination."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any

from services.openai_provider import OpenAIResponsesProvider
from services.orchestrator import OrchestratorAgent
from services.listing_pagination import call_mcp_tool_with_listing_pages


def _dataset() -> list[dict[str, Any]]:
    rows = [
        {
            "id": identifier,
            "title": f"Rental {identifier}",
            "rent": 15000,
            "has_washing_machine": False,
            "has_ac": None,
            "has_fridge": None,
            "has_internet": None,
            "has_parking": None,
            "pet_friendly": None,
        }
        for identifier in range(2, 84)
    ]
    rows[-1].update({
        "title": "新北市新莊區中正路",
        "rent": 12000,
        "has_washing_machine": True,
    })
    return rows


class FakeDataClient:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows
        self.calls: list[tuple[int, int]] = []
        self.tool = SimpleNamespace(
            name="list_listings",
            description="List saved rental listings",
            inputSchema={
                "type": "object",
                "properties": {
                    "limit": {"type": "integer"},
                    "offset": {"type": "integer"},
                },
            },
        )

    async def list_tools(self):
        return [self.tool]

    async def call_tool(self, name: str, arguments: dict[str, Any]):
        assert name == "list_listings"
        limit, offset = arguments["limit"], arguments["offset"]
        self.calls.append((limit, offset))
        return {
            "listings": self.rows[offset:offset + limit],
            "total": len(self.rows),
            "limit": limit,
            "offset": offset,
        }


class FakeKnowledgeClient:
    async def list_tools(self):
        return []


class FakeClients:
    def __init__(self, data: FakeDataClient) -> None:
        self.data = data
        self.knowledge = FakeKnowledgeClient()


ANSWER = (
    "符合條件的房源共 1 間【listing:83】：\n"
    "新北市新莊區中正路｜月租 12,000 元｜有洗衣機【listing:83】"
)


class FakeOpenAIResponses:
    def __init__(
        self,
        *,
        expected_loaded: int = 82,
        expected_complete: bool = True,
    ) -> None:
        self.calls: list[dict[str, Any]] = []
        self.returned_tool_result: dict[str, Any] | None = None
        self.expected_loaded = expected_loaded
        self.expected_complete = expected_complete

    def create(self, **kwargs: Any):
        self.calls.append(kwargs)
        if len(self.calls) == 1:
            return SimpleNamespace(
                id="response-tools",
                output=[SimpleNamespace(
                    type="function_call",
                    name="list_listings",
                    arguments=json.dumps({"limit": 50, "offset": 0}),
                    call_id="call-list",
                )],
                output_text="",
                usage=None,
            )
        self.returned_tool_result = json.loads(kwargs["input"][0]["output"])
        assert self.returned_tool_result["complete"] is self.expected_complete
        assert len(self.returned_tool_result["listings"]) == self.expected_loaded
        return SimpleNamespace(
            id="response-final",
            output=[SimpleNamespace(type="message", content=[])],
            output_text=ANSWER,
            usage=None,
        )


class FakeOpenAIClient:
    def __init__(self, **kwargs: Any) -> None:
        self.responses = FakeOpenAIResponses(**kwargs)


class FakeGeminiModels:
    def __init__(self) -> None:
        self.calls = 0

    def generate_content(self, **_: Any):
        self.calls += 1
        if self.calls == 1:
            part = SimpleNamespace(function_call=SimpleNamespace(
                name="list_listings",
                args={"limit": 50, "offset": 0},
            ))
            content = SimpleNamespace(parts=[part])
            return SimpleNamespace(
                candidates=[SimpleNamespace(content=content)],
                text=None,
            )
        content = SimpleNamespace(parts=[SimpleNamespace(text=ANSWER)])
        return SimpleNamespace(
            candidates=[SimpleNamespace(content=content)],
            text=ANSWER,
        )


class FakeGeminiClient:
    def __init__(self) -> None:
        self.models = FakeGeminiModels()


async def main_async() -> None:
    rows = _dataset()
    cache_data = FakeDataClient(rows)
    cache: dict[str, dict[str, Any]] = {}
    cached_result, _, _ = await call_mcp_tool_with_listing_pages(
        cache_data,
        "list_listings",
        {"limit": 50, "offset": 0},
        listing_cache=cache,
    )
    initial_read_count = len(cache_data.calls)
    reused, reuse_log, _ = await call_mcp_tool_with_listing_pages(
        cache_data,
        "list_listings",
        {"limit": 50, "offset": 50},
        listing_cache=cache,
    )
    assert len(cached_result["listings"]) == 82
    assert reused["reused_cached_listings"] is True
    assert len(cache_data.calls) == initial_read_count
    assert reuse_log[0]["status"] == "cached"
    print("PASS repeated list request reuses complete data without another MCP read")

    later_offset_data = FakeDataClient(rows)
    reset_result, _, _ = await call_mcp_tool_with_listing_pages(
        later_offset_data,
        "list_listings",
        {"limit": 50, "offset": 50},
    )
    assert later_offset_data.calls == [(50, 0), (32, 50)]
    assert reset_result["complete"] is True and len(reset_result["listings"]) == 82
    print("PASS initial nonzero offset is normalized to a complete corpus read")

    data = FakeDataClient(rows)
    clients = FakeClients(data)

    openai = FakeOpenAIClient(expected_loaded=1)
    openai_result = await OpenAIResponsesProvider(openai, max_tool_calls=1).run(
        "找出月租 12,000 元以下且有洗衣機的房源。", clients
    )
    assert data.calls == [(50, 0), (32, 50)], data.calls
    assert openai_result["status"] == "verified", openai_result
    assert len(openai_result["evidence"][0]["result"]["listings"]) == 82
    assert len(openai.responses.returned_tool_result["listings"]) == 1
    assert openai.responses.returned_tool_result["matching_total"] == 1
    assert len(openai_result["tool_calls"]) == 2
    assert openai_result["tool_calls"][1]["arguments"]["offset"] == 50
    print("PASS OpenAI provider: automatic second page, full evidence, cited summary verified")

    data = FakeDataClient(rows)
    gemini = FakeGeminiClient()
    gemini_result = await OrchestratorAgent(gemini, max_tool_calls=1).run(
        "Find listings at or below 12,000 with a washing machine.",
        FakeClients(data),
    )
    assert data.calls == [(50, 0), (32, 50)], data.calls
    assert gemini_result["status"] == "verified", gemini_result
    assert len(gemini_result["evidence"][0]["result"]["listings"]) == 82
    assert len(gemini_result["tool_calls"]) == 2
    assert gemini_result["tool_calls"][1]["arguments"]["offset"] == 50
    print("PASS Gemini Orchestrator: automatic second page, full evidence, cited summary verified")

    large_rows = rows + [
        {
            "id": identifier,
            "title": f"Rental {identifier}",
            "rent": 20000,
            "has_washing_machine": False,
            "has_ac": None,
            "has_fridge": None,
            "has_internet": None,
            "has_parking": None,
            "pet_friendly": None,
        }
        for identifier in range(84, 252)
    ]
    assert len(large_rows) == 250

    data = FakeDataClient(large_rows)
    partial_openai = FakeOpenAIClient(expected_loaded=10, expected_complete=False)
    partial = await OpenAIResponsesProvider(partial_openai, max_tool_calls=1).run(
        "Find all matching listings.", FakeClients(data)
    )
    assert data.calls == [(50, 0), (50, 50), (50, 100), (50, 150)]
    assert partial["status"] == "needs_review"
    assert len(partial_openai.responses.returned_tool_result["listings"]) == 10
    assert partial_openai.responses.returned_tool_result["matching_total"] == 200
    assert "只讀取了部分頁面" in partial["answer"]
    assert "符合條件的房源共 1 間" not in partial["answer"]
    assert any("incomplete: loaded 200 of 250" in warning for warning in partial["warnings"])
    print("PASS OpenAI pagination cap: incomplete dataset cannot produce an exhaustive answer")

    data = FakeDataClient(large_rows)
    partial_gemini = await OrchestratorAgent(
        FakeGeminiClient(), max_tool_calls=1
    ).run("Find all matching listings.", FakeClients(data))
    assert data.calls == [(50, 0), (50, 50), (50, 100), (50, 150)]
    assert partial_gemini["status"] == "needs_review"
    assert "只讀取了部分頁面" in partial_gemini["answer"]
    assert "符合條件的房源共 1 間" not in partial_gemini["answer"]
    print("PASS Gemini pagination cap: incomplete dataset cannot produce an exhaustive answer")


if __name__ == "__main__":
    asyncio.run(main_async())
