"""End-to-end real-MCP smoke test with local scripted Gemini Function Calls."""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from google.genai import types

from services.mcp_client import PROJECT_ROOT, RentMateMCPClient
from services.orchestrator import OrchestratorAgent, ToolBinding, build_gemini_tools
from services.verification import AnswerVerificationAgent, ExtractionVerificationAgent
from utils.db import DB_PATH


def _server_environment() -> dict[str, str] | None:
    python_path = os.environ.get("PYTHONPATH")
    return {"PYTHONPATH": python_path} if python_path else None


def _readonly_count() -> int:
    path = Path(DB_PATH).resolve()
    connection = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    try:
        return int(connection.execute("SELECT COUNT(*) FROM listings").fetchone()[0])
    finally:
        connection.close()


def _function_response(name: str, args: dict[str, Any]) -> Any:
    content = types.Content(
        role="model",
        parts=[types.Part(function_call=types.FunctionCall(name=name, args=args))],
    )
    return SimpleNamespace(candidates=[SimpleNamespace(content=content)], text=None)


def _text_response(text: str) -> Any:
    content = types.Content(role="model", parts=[types.Part(text=text)])
    return SimpleNamespace(candidates=[SimpleNamespace(content=content)], text=text)


class _ScriptedModels:
    """Small SDK-response script; MCP transport and servers remain real."""

    def __init__(self, replies: list[Any]) -> None:
        self.replies = list(replies)
        self.configs: list[Any] = []

    def generate_content(self, *, model: str, contents: Any, config: Any) -> Any:
        self.configs.append(config)
        if not self.replies:
            raise AssertionError(f"No scripted Gemini response remains for model {model}")
        return self.replies.pop(0)


class _ScriptedGemini:
    def __init__(self, replies: list[Any]) -> None:
        self.models = _ScriptedModels(replies)


def _tool_reply_from_history(contents: list[Any], tool_name: str) -> dict[str, Any]:
    for content in reversed(contents):
        for part in getattr(content, "parts", []) or []:
            function_response = getattr(part, "function_response", None)
            if function_response is not None and function_response.name == tool_name:
                return function_response.response
    raise AssertionError(f"No {tool_name} response in Gemini conversation")


async def _test_cases(clients: RentMateMCPClient) -> None:
    verifier = AnswerVerificationAgent()

    # Confirm the installed Gemini Function Declaration conversion against real MCP schemas.
    mcp_tools = await clients.data.list_tools() + await clients.knowledge.list_tools()
    bindings = [ToolBinding("test", clients.data, tool, tool.name) for tool in mcp_tools]
    function_tools = build_gemini_tools(bindings)
    config = types.GenerateContentConfig(
        tools=function_tools,
        tool_config=types.ToolConfig(
            function_calling_config=types.FunctionCallingConfig(
                mode=types.FunctionCallingConfigMode.AUTO
            )
        ),
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )
    declarations = function_tools[0].function_declarations
    if not declarations or not config.tools:
        raise AssertionError("MCP schemas did not convert to Gemini Function declarations")
    print("PASS Gemini Function Calling schema: MCP tools converted to google-genai declarations")

    # Minimum rent: scripted Gemini requests list_listings; real MCP returns the rows.
    minimum_gemini = _ScriptedGemini([_function_response("list_listings", {"limit": 200, "offset": 0})])

    class _MinimumModels(_ScriptedModels):
        def generate_content(self, *, model: str, contents: Any, config: Any) -> Any:
            self.configs.append(config)
            if self.replies:
                return self.replies.pop(0)
            rows = _tool_reply_from_history(contents, "list_listings")["listings"]
            valid = [row for row in rows if isinstance(row.get("rent"), int) and row["rent"] > 0]
            cheapest = min(valid, key=lambda row: row["rent"])
            return _text_response(f"目前最低租金是 {cheapest['rent']} 元。【listing:{cheapest['id']}】")

    minimum_gemini.models = _MinimumModels(minimum_gemini.models.replies)
    minimum_agent = OrchestratorAgent(minimum_gemini, max_tool_calls=3)
    minimum = await minimum_agent.run("目前最低租金是多少？", clients)
    if not minimum["tool_calls"] or minimum["tool_calls"][0]["server"] != "rental_data":
        raise AssertionError(f"Minimum rent did not call Rental Data MCP: {minimum!r}")
    if minimum["tool_calls"][0]["tool"] != "list_listings":
        raise AssertionError(f"Minimum rent did not call list_listings: {minimum!r}")
    if minimum["status"] == "rejected":
        raise AssertionError(f"Minimum rent answer rejected: {minimum!r}")
    print("PASS minimum rent: Gemini Function Call routed to Rental Data MCP list_listings")
    print("TRACE minimum-rent tool_calls:", json.dumps(minimum["tool_calls"], ensure_ascii=False))
    print("TRACE Verified Result:", json.dumps({
        key: minimum[key] for key in ("status", "answer", "warnings", "tool_calls")
    }, ensure_ascii=False))

    signing_gemini = _ScriptedGemini([
        _function_response("search_knowledge", {"query": "簽約", "topic": "簽約"}),
        _text_response("簽約前應確認租金押金、租期與修繕責任。【doc:lease-signing-checklist-zh-tw】"),
    ])
    signing = await OrchestratorAgent(signing_gemini).run("租屋簽約要注意什麼？", clients)
    if not any(call["server"] == "rental_knowledge" for call in signing["tool_calls"]):
        raise AssertionError(f"Signing question did not call Knowledge MCP: {signing!r}")
    print("PASS signing advice: Gemini Function Call routed to Rental Knowledge MCP")
    print("TRACE signing tool_calls:", json.dumps(signing["tool_calls"], ensure_ascii=False))

    mixed_gemini = _ScriptedGemini([
        _function_response("list_listings", {"limit": 10, "offset": 0}),
        _function_response("search_knowledge", {"query": "管理費", "topic": "租屋常見問題"}),
        _text_response("已查詢房源及租屋費用說明，請核對各筆資料與來源。【doc:rental-faq-zh-tw】"),
    ])
    mixed = await OrchestratorAgent(mixed_gemini, max_tool_calls=4).run(
        "幫我比較房源並說明管理費要確認什麼？", clients
    )
    servers = {call["server"] for call in mixed["tool_calls"]}
    if servers != {"rental_data", "rental_knowledge"}:
        raise AssertionError(f"Mixed question did not use both servers: {mixed!r}")
    print("PASS mixed question: both MCP servers called in one orchestration")
    print("TRACE mixed tool_calls:", json.dumps(mixed["tool_calls"], ensure_ascii=False))

    unsupported = verifier.verify(
        "這間房有免費停車，租金是 999999 元。【listing:999】",
        [{"server": "rental_data", "tool": "get_listing", "result": {
            "found": True,
            "listing": {"id": 12, "rent": 12000, "has_parking": None},
        }}],
    )
    if unsupported["status"] != "needs_review" or not unsupported["warnings"]:
        raise AssertionError(f"Answer verifier missed unsupported claims: {unsupported!r}")
    print("PASS Answer Verification: unsupported evidence and false citation flagged")

    irrelevant_citation = verifier.verify(
        "房屋位於火星基地。【listing:12】",
        [{"server": "rental_data", "tool": "get_listing", "result": {
            "found": True,
            "listing": {"id": 12, "rent": 12000, "has_parking": None},
        }}],
    )
    if irrelevant_citation["status"] != "needs_review" or not any(
        "textually supported" in warning for warning in irrelevant_citation["warnings"]
    ):
        raise AssertionError(f"Answer verifier accepted an irrelevant valid citation: {irrelevant_citation!r}")
    print("PASS Answer Verification: valid but irrelevant citation does not support a claim")

    unknown_device = verifier.verify(
        "房源沒有冷氣。【listing:12】",
        [{"server": "rental_data", "tool": "get_listing", "result": {
            "found": True,
            "listing": {"id": 12, "has_ac": None},
        }}],
    )
    if unknown_device["status"] != "needs_review":
        raise AssertionError("Unknown equipment was treated as explicit absence")
    cautious_unknown = verifier.verify(
        "資料未提及冷氣，狀態未知。【listing:12】",
        [{"server": "rental_data", "tool": "get_listing", "result": {
            "found": True,
            "listing": {"id": 12, "has_ac": None},
        }}],
    )
    if any("tri-state" in warning for warning in cautious_unknown["warnings"]):
        raise AssertionError("A correct unknown-state explanation was flagged as a false claim")
    print("PASS tri-state verification: null stays unknown; explicit negative claim flagged")

    # Invalid function arguments travel through MCP and are recorded as tool failures.
    failure_gemini = _ScriptedGemini([
        _function_response("get_listing", {"listing_id": "not-an-integer"}),
        _text_response("MCP 房源查詢失敗，無法確認資料。"),
    ])
    failure = await OrchestratorAgent(failure_gemini).run("查詢一筆房源", clients)
    if not any(call["status"] == "error" for call in failure["tool_calls"]):
        raise AssertionError(f"MCP tool failure was not logged: {failure!r}")
    print("PASS MCP failure: schema-invalid call is returned as an error and logged")

    loop_gemini = _ScriptedGemini([
        _function_response("list_listings", {"limit": 1, "offset": 0}),
        _function_response("list_listings", {"limit": 1, "offset": 0}),
        _function_response("list_listings", {"limit": 1, "offset": 0}),
    ])
    limited = await OrchestratorAgent(loop_gemini, max_tool_calls=2).run("列出房源", clients)
    if len(limited["tool_calls"]) != 2 or limited["status"] != "needs_review":
        raise AssertionError(f"Tool call cap failed: {limited!r}")
    if loop_gemini.models.configs[-1].tool_config.function_calling_config.mode != types.FunctionCallingConfigMode.NONE:
        raise AssertionError("Function calling was not disabled after reaching the call cap")
    print("PASS maximum tool calls: capped at 2 and function calling disabled")

    extraction = ExtractionVerificationAgent().verify(
        "房內附設冷氣，租金每月 12000 元。",
        {"title": "台北套房", "rent": 12000, "has_ac": True, "has_fridge": False},
    )
    if extraction["listing"].get("has_fridge") is not None or extraction["listing"].get("has_ac") is not True:
        raise AssertionError(f"Extraction verification did not preserve evidence/unknown: {extraction!r}")
    print("PASS Extraction Verification: schema used and unsupported fields kept unknown")


async def _run() -> None:
    before = _readonly_count()
    if before != 81:
        raise AssertionError(f"Expected 81 listings before test, found {before}")
    async with RentMateMCPClient(server_env=_server_environment()) as clients:
        await _test_cases(clients)
    if clients.data.session is not None or clients.knowledge.session is not None:
        raise AssertionError("MCP sessions were not closed")
    print("PASS MCP lifecycle: both sessions closed")
    after = _readonly_count()
    if after != before:
        raise AssertionError(f"Database changed during test: {before} -> {after}")
    print(f"PASS formal DB read-only count: before={before}, after={after}")


if __name__ == "__main__":
    asyncio.run(_run())
