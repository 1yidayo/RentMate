"""Gemini Function Calling orchestrator backed exclusively by RentMate MCP tools."""

from __future__ import annotations

import json
import re
from typing import Any

from google.genai import types

from services.mcp_client import RentMateMCPClient
from services.listing_pagination import call_mcp_tool_with_listing_pages
from services.verification import (
    AnswerVerificationAgent,
    annotate_listing_summary_citations,
    has_incomplete_citation,
)


DEFAULT_MODEL = "gemini-3.6-flash"
DEFAULT_MAX_TOOL_CALLS = 8
SYSTEM_INSTRUCTION = """You are RentMate's rental information assistant. Use only the supplied MCP tools for saved listings and local rental knowledge. Do not invent facts, legal rules, prices, or amenities. A true equipment value means explicitly present, false means explicitly absent, and null means unknown or not mentioned; never translate null to false. For every factual statement cite evidence as 【listing:<id>】 or 【doc:<document_id>】. For a summary count of matching listings, cite every matching listing immediately after the count. If the count is zero, cite the complete Rental Data list result as 【query:rental_data.list_listings】. If a Rental Data result has complete=false, do not claim an exhaustive count or that all matching listings were found; explicitly state that the data is incomplete. Once a complete list result is available, reuse it instead of requesting duplicate pages. For a mixed question, answer both requested parts: list each matching listing and its citation on its own line, then provide the requested viewing/signing guidance in a separate section with document citations and source details. Include enough relevant knowledge from returned documents; do not omit it to save space. Keep both sections concise. Never leave a citation unfinished. If evidence is missing or insufficient, say so. For simple rent comparison, request enough rows (limit up to 200) to compute the answer from the returned data. Reply in Traditional Chinese."""


class ToolBinding:
    def __init__(self, server_name: str, client: Any, tool: Any, function_name: str) -> None:
        self.server_name = server_name
        self.client = client
        self.tool = tool
        self.function_name = function_name


def _tool_schema(tool: Any) -> dict[str, Any]:
    schema = getattr(tool, "inputSchema", None)
    if schema is None:
        schema = getattr(tool, "input_schema", None)
    if not isinstance(schema, dict):
        raise ValueError(f"MCP tool {getattr(tool, 'name', '<unknown>')} has no JSON input schema")
    return schema


def _safe_function_name(name: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9_]", "_", name)
    if not normalized or not normalized[0].isalpha():
        normalized = "tool_" + normalized
    return normalized[:64]


def build_gemini_tools(bindings: list[ToolBinding]) -> list[types.Tool]:
    """Convert MCP list_tools metadata to the installed google-genai schema types."""
    declarations = []
    for binding in bindings:
        declarations.append(
            types.FunctionDeclaration(
                name=binding.function_name,
                description=(getattr(binding.tool, "description", None) or f"MCP tool on {binding.server_name}"),
                parameters_json_schema=_tool_schema(binding.tool),
            )
        )
    return [types.Tool(function_declarations=declarations)] if declarations else []


def _candidate_content(response: Any) -> Any:
    candidates = getattr(response, "candidates", None) or []
    return getattr(candidates[0], "content", None) if candidates else None


def _response_text(response: Any, content: Any) -> str:
    try:
        text = getattr(response, "text", None)
    except Exception:
        text = None
    if isinstance(text, str) and text.strip():
        return text.strip()
    parts = getattr(content, "parts", None) or []
    return "\n".join(part.text for part in parts if isinstance(getattr(part, "text", None), str)).strip()


def _result_summary(result: Any) -> str:
    if not isinstance(result, dict):
        return f"returned {type(result).__name__}"
    if isinstance(result.get("listings"), list):
        rows = result["listings"]
        return f"returned {len(rows)} listing(s), total={result.get('total')}"
    if "listing" in result:
        return f"listing found={result.get('found')} id={result.get('requested_id')}"
    if isinstance(result.get("results"), list):
        docs = result["results"]
        return f"found={result.get('found')} documents={len(docs)} ids={[d.get('document_id') for d in docs if isinstance(d, dict)]}"
    if "document" in result:
        document = result.get("document") or {}
        return f"document found={result.get('found')} id={document.get('document_id', result.get('document_id'))}"
    if isinstance(result.get("topics"), list):
        return f"returned {len(result['topics'])} topic(s)"
    return json.dumps(result, ensure_ascii=False, default=str)[:300]


class OrchestratorAgent:
    """Coordinate Gemini function selection, real MCP calls, and answer verification."""

    def __init__(
        self,
        gemini_client: Any,
        *,
        model: str = DEFAULT_MODEL,
        max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS,
        answer_verifier: AnswerVerificationAgent | None = None,
    ) -> None:
        if isinstance(max_tool_calls, bool) or not isinstance(max_tool_calls, int) or max_tool_calls < 1:
            raise ValueError("max_tool_calls must be a positive integer")
        self.gemini_client = gemini_client
        self.model = model
        self.max_tool_calls = max_tool_calls
        self.answer_verifier = answer_verifier or AnswerVerificationAgent()

    async def run(
        self,
        question: str,
        clients: RentMateMCPClient,
        *,
        propagate_provider_errors: bool = False,
    ) -> dict[str, Any]:
        if not isinstance(question, str) or not question.strip():
            return {
                "status": "rejected",
                "answer": "請提供租屋問題。",
                "evidence": [],
                "warnings": ["Question must be a non-empty string."],
                "tool_calls": [],
            }

        try:
            data_tools = await clients.data.list_tools()
            knowledge_tools = await clients.knowledge.list_tools()
        except Exception as exc:
            return self._failure("Unable to list MCP tools.", exc)

        bindings: list[ToolBinding] = []
        for server_name, client, tools in (
            ("rental_data", clients.data, data_tools),
            ("rental_knowledge", clients.knowledge, knowledge_tools),
        ):
            for tool in tools:
                original = str(tool.name)
                function_name = _safe_function_name(original)
                if any(item.function_name == function_name for item in bindings):
                    function_name = _safe_function_name(f"{server_name}_{original}")
                bindings.append(ToolBinding(server_name, client, tool, function_name))

        by_function = {binding.function_name: binding for binding in bindings}
        gemini_tools = build_gemini_tools(bindings)
        history: list[Any] = [question.strip()]
        evidence: list[dict[str, Any]] = []
        tool_calls: list[dict[str, Any]] = []
        warnings: list[str] = []
        function_call_count = 0
        listing_cache: dict[str, dict[str, Any]] = {}

        for _turn in range(self.max_tool_calls + 2):
            tools_enabled = function_call_count < self.max_tool_calls
            config = types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                tools=gemini_tools if tools_enabled else None,
                tool_config=(
                    types.ToolConfig(
                        function_calling_config=types.FunctionCallingConfig(
                            mode=types.FunctionCallingConfigMode.AUTO
                        )
                    )
                    if tools_enabled
                    else types.ToolConfig(
                        function_calling_config=types.FunctionCallingConfig(
                            mode=types.FunctionCallingConfigMode.NONE
                        )
                    )
                ),
                automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                max_output_tokens=2048,
            )
            try:
                response = self.gemini_client.models.generate_content(
                    model=self.model,
                    contents=history,
                    config=config,
                )
            except Exception as exc:
                if propagate_provider_errors:
                    raise
                return {
                    "status": "needs_review",
                    "answer": "目前無法完成 AI 回答，請稍後再試或直接檢查 MCP 查詢結果。",
                    "evidence": evidence,
                    "warnings": warnings + [f"Gemini request failed: {type(exc).__name__}."],
                    "tool_calls": tool_calls,
                }

            content = _candidate_content(response)
            if content is None:
                return {
                    "status": "needs_review",
                    "answer": "Gemini 沒有回傳可用內容。",
                    "evidence": evidence,
                    "warnings": warnings + ["Gemini response contained no candidate content."],
                    "tool_calls": tool_calls,
                }
            history.append(content)
            parts = getattr(content, "parts", None) or []
            function_calls = [part.function_call for part in parts if getattr(part, "function_call", None)]
            if not function_calls:
                answer = _response_text(response, content)
                if has_incomplete_citation(answer):
                    warnings.append(
                        "Gemini final response ended with a partial citation; the response was withheld."
                    )
                    return {
                        "status": "needs_review",
                        "answer": "回答未完整產生，為避免顯示不完整引用，請縮小查詢範圍後重試。",
                        "evidence": evidence,
                        "warnings": warnings,
                        "tool_calls": tool_calls,
                    }
                if any(
                    warning.startswith("Rental Data pagination")
                    or warning.startswith("Rental Data result is incomplete")
                    for warning in warnings
                ):
                    return {
                        "status": "needs_review",
                        "answer": "房源資料只讀取了部分頁面，無法確認全部符合條件的房源或完整數量。請縮小條件後重試。",
                        "evidence": evidence,
                        "warnings": warnings,
                        "tool_calls": tool_calls,
                    }
                answer = annotate_listing_summary_citations(answer, evidence)
                checked = self.answer_verifier.verify(answer, evidence)
                return {
                    "status": "needs_review" if warnings or checked["warnings"] else checked["status"],
                    "answer": answer,
                    "evidence": evidence,
                    "warnings": warnings + checked["warnings"],
                    "tool_calls": tool_calls,
                }

            responses: list[types.Part] = []
            for function_call in function_calls:
                function_call_count += 1
                name = getattr(function_call, "name", None) or ""
                arguments = getattr(function_call, "args", None) or {}
                binding = by_function.get(name)
                if function_call_count > self.max_tool_calls:
                    warnings.append(f"Maximum MCP tool call limit ({self.max_tool_calls}) reached.")
                    return {
                        "status": "needs_review",
                        "answer": "本次工具呼叫已達上限，結果可能不完整；請縮小問題後再試。",
                        "evidence": evidence,
                        "warnings": warnings,
                        "tool_calls": tool_calls,
                    }
                if binding is None:
                    message = f"Unknown MCP function requested by Gemini: {name}"
                    warnings.append(message)
                    tool_calls.append({
                        "server": "unknown", "tool": name, "arguments": arguments,
                        "status": "error", "result_summary": message,
                    })
                    error_result = {"error": message}
                    responses.append(types.Part.from_function_response(name=name or "unknown", response=error_result))
                    continue

                log_entry = {
                    "server": binding.server_name,
                    "tool": str(binding.tool.name),
                    "arguments": arguments,
                    "status": "ok",
                }
                try:
                    result, page_calls, page_warnings = await call_mcp_tool_with_listing_pages(
                        binding.client,
                        str(binding.tool.name),
                        arguments,
                        listing_cache=listing_cache,
                    )
                    warnings.extend(page_warnings)
                    evidence_item = {
                        "server": binding.server_name,
                        "tool": str(binding.tool.name),
                        "result": result,
                    }
                    evidence.append(evidence_item)
                    for page_call in page_calls:
                        tool_calls.append({
                            "server": binding.server_name,
                            "tool": str(binding.tool.name),
                            "arguments": page_call["arguments"],
                            "status": page_call["status"],
                            "result_summary": page_call["result_summary"],
                        })
                    responses.append(types.Part.from_function_response(name=name, response=result))
                except Exception as exc:
                    log_entry["status"] = "error"
                    log_entry["result_summary"] = f"{type(exc).__name__}: {exc}"[:300]
                    warnings.append(f"MCP tool {binding.server_name}.{binding.tool.name} failed: {type(exc).__name__}.")
                    responses.append(
                        types.Part.from_function_response(
                            name=name,
                            response={"error": "MCP tool call failed", "message": str(exc)[:300]},
                        )
                    )
                    tool_calls.append(log_entry)
            history.extend(types.Content(role="user", parts=[part]) for part in responses)

        warnings.append("Maximum Gemini orchestration turns reached.")
        return {
            "status": "needs_review",
            "answer": "本次查詢超過流程限制，尚未產生可驗證的完整回答。",
            "evidence": evidence,
            "warnings": warnings,
            "tool_calls": tool_calls,
        }

    @staticmethod
    def _failure(message: str, exc: Exception) -> dict[str, Any]:
        return {
            "status": "needs_review",
            "answer": "目前無法連接租屋資料工具，請稍後再試。",
            "evidence": [],
            "warnings": [f"{message} {type(exc).__name__}: {exc}"],
            "tool_calls": [],
        }
