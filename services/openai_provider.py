"""OpenAI Responses API adapter for RentMate MCP tools."""

from __future__ import annotations

import json
import re
import time
from decimal import Decimal
from typing import Any

from services.orchestrator import _result_summary, _safe_function_name, _tool_schema
from services.orchestrator import ToolBinding
from services.listing_pagination import call_mcp_tool_with_listing_pages
from services.listing_answer_context import prepare_listing_answer_context
from services.verification import (
    AnswerVerificationAgent,
    _evidence_indexes,
    annotate_listing_summary_citations,
    has_incomplete_citation,
)


DEFAULT_OPENAI_MODEL = "gpt-6-luna"
MAX_OUTPUT_TOKENS = 1600
OPENAI_INSTRUCTIONS = """You are RentMate's rental information assistant. Use only the supplied MCP tool results for saved listings and local rental knowledge. Do not invent facts, prices, legal rules, or amenities. A true equipment value means explicitly present, false means explicitly absent, and null means unknown or not mentioned; never translate null to false. Cite every factual claim using exactly this format: 【listing:<id>】 for a listing or 【doc:<document_id>】 for a knowledge document. For a summary count of matching listings, use the exact form「符合條件的房源共 N 間」and cite the complete query as 【query:rental_data.list_listings】 only when the tool result includes an exact numeric matching_total. When the count is zero, cite the complete Rental Data list result the same way. If a Rental Data result has complete=false, do not claim an exhaustive count or that all matching listings were found; explicitly state that the data is incomplete. A model-facing result may show only the first 10 matching listings and include matching_total/partial_display: state the total matching count, say that only the displayed first rows are shown, and never imply the displayed rows are all matches. If filter_complete is false, some requested conditions were not applied by code: do not state a total match count or present candidates as confirmed matches; explicitly say that the filter could not be fully verified. Give each shown listing its own line with rent, size when present, and a complete 【listing:<id>】 citation. Once a complete list result is available, reuse it instead of requesting duplicate pages. For a mixed question, answer both requested parts: first give the matching listings, then give viewing guidance and signing guidance in separate sections with document citations and source details. Include enough relevant knowledge from each returned document; do not omit either section to save space. Keep the answer concise enough to fit the response limit. Never leave a citation unfinished. Do not replace these brackets with square brackets. If the tools do not provide evidence, say the information is unavailable. Reply in Traditional Chinese."""
_CITATION_FORMAT_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:\[|\(|（|【)?(listing|doc|query):([A-Za-z0-9][A-Za-z0-9._-]*)(?:\]|\)|）|】)?(?![A-Za-z0-9_])",
    re.IGNORECASE,
)


class OpenAIProviderError(RuntimeError):
    """OpenAI request failure that retains MCP evidence gathered so far."""

    def __init__(self, error_type: str, partial_result: dict[str, Any]) -> None:
        super().__init__(error_type)
        self.partial_result = partial_result


def _value(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _response_function_calls(response: Any) -> list[Any]:
    return [
        item
        for item in (_value(response, "output", []) or [])
        if _value(item, "type") == "function_call"
    ]


def _response_text(response: Any) -> str:
    output_text = _value(response, "output_text")
    if isinstance(output_text, str) and output_text.strip():
        return output_text.strip()
    parts: list[str] = []
    for item in _value(response, "output", []) or []:
        if _value(item, "type") != "message":
            continue
        for content in _value(item, "content", []) or []:
            text = _value(content, "text")
            if isinstance(text, str):
                parts.append(text)
    return "\n".join(parts).strip()


def _canonicalize_citations(answer: str) -> str:
    """Normalize citation punctuation without changing references or claims.

    The verifier remains responsible for checking that every normalized ID
    exists in the MCP evidence and supports the associated claim.
    """
    return _CITATION_FORMAT_RE.sub(
        lambda match: f"【{match.group(1).lower()}:{match.group(2)}】",
        answer,
    )


def _tool_result_summary(result: dict[str, Any]) -> str:
    if isinstance(result.get("results"), list):
        documents = [item for item in result["results"] if isinstance(item, dict)]
        titles = [str(item.get("title") or item.get("document_id") or "") for item in documents]
        if not documents:
            return f"found=False documents=0; no knowledge document content was returned to model (query={result.get('query')!r})"
        return (
            f"found={result.get('found')} documents={len(documents)} "
            f"titles={titles}; document IDs={[item.get('document_id') for item in documents]}; "
            "full content and source metadata returned to model"
        )
    return _result_summary(result)


def _required_knowledge_documents(question: str) -> set[str]:
    required: set[str] = set()
    if any(term in question for term in ("看房", "看屋", "看房子")):
        required.add("viewing-checklist-zh-tw")
    if any(term in question for term in ("簽約", "租約", "租賃契約")):
        required.add("lease-signing-checklist-zh-tw")
    return required


def _response_was_truncated(response: Any) -> bool:
    if _value(response, "status") != "incomplete":
        return False
    details = _value(response, "incomplete_details")
    reason = _value(details, "reason") if details is not None else None
    return reason in {None, "max_output_tokens", "content_filter"} or bool(reason)


def _incomplete_response_warning(response: Any, answer: str) -> str:
    details = _value(response, "incomplete_details")
    reason = _value(details, "reason") if details is not None else None
    return (
        "OpenAI final response was withheld: "
        f"status={_value(response, 'status', 'unknown')}, "
        f"incomplete_reason={reason or 'not_reported'}, "
        f"partial_citation={has_incomplete_citation(answer)}."
    )


def _openai_tool(binding: ToolBinding) -> dict[str, Any]:
    return {
        "type": "function",
        "name": binding.function_name,
        "description": (
            getattr(binding.tool, "description", None)
            or f"MCP tool on {binding.server_name}"
        ),
        "parameters": _tool_schema(binding.tool),
        "strict": False,
    }


def _parse_arguments(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        parsed = value
    elif isinstance(value, str):
        parsed = json.loads(value)
    else:
        raise ValueError("Function arguments must be a JSON object.")
    if not isinstance(parsed, dict):
        raise ValueError("Function arguments must be a JSON object.")
    return parsed


class OpenAIResponsesProvider:
    """Route OpenAI function calls through the active, real MCP sessions."""

    def __init__(
        self,
        client: Any,
        *,
        model: str = DEFAULT_OPENAI_MODEL,
        max_tool_calls: int = 8,
        answer_verifier: AnswerVerificationAgent | None = None,
    ) -> None:
        if isinstance(max_tool_calls, bool) or not isinstance(max_tool_calls, int) or max_tool_calls < 1:
            raise ValueError("max_tool_calls must be a positive integer")
        self.client = client
        self.model = model
        self.max_tool_calls = max_tool_calls
        self.answer_verifier = answer_verifier or AnswerVerificationAgent()

    async def run(self, question: str, clients: Any) -> dict[str, Any]:
        started = time.monotonic()
        if not isinstance(question, str) or not question.strip():
            return self._result(
                "rejected", "請輸入問題。", [], ["Question must be a non-empty string."], [], {}, started
            )

        data_tools = await clients.data.list_tools()
        knowledge_tools = await clients.knowledge.list_tools()
        bindings: list[ToolBinding] = []
        for server_name, server_client, tools in (
            ("rental_data", clients.data, data_tools),
            ("rental_knowledge", clients.knowledge, knowledge_tools),
        ):
            for tool in tools:
                original_name = str(tool.name)
                function_name = _safe_function_name(original_name)
                if any(item.function_name == function_name for item in bindings):
                    function_name = _safe_function_name(f"{server_name}_{original_name}")
                bindings.append(ToolBinding(server_name, server_client, tool, function_name))

        by_function = {binding.function_name: binding for binding in bindings}
        tools = [_openai_tool(binding) for binding in bindings]
        tool_calls: list[dict[str, Any]] = []
        function_call_count = 0
        evidence: list[dict[str, Any]] = []
        warnings: list[str] = []
        listing_cache: dict[str, dict[str, Any]] = {}
        usage = {
            "input_tokens": 0,
            "cached_input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "requests": 0,
        }

        try:
            response = self.client.responses.create(
                model=self.model,
                input=question.strip(),
                instructions=OPENAI_INSTRUCTIONS,
                tools=tools,
                tool_choice="auto",
                parallel_tool_calls=False,
                reasoning={"effort": "low"},
                max_output_tokens=MAX_OUTPUT_TOKENS,
            )
        except Exception as exc:
            raise OpenAIProviderError(
                type(exc).__name__,
                self._result(
                    "needs_review", "OpenAI 服務目前無法使用，未產生回答。", evidence,
                    warnings + [f"OpenAI request failed: {type(exc).__name__}."],
                    tool_calls, usage, started,
                ),
            ) from exc
        self._accumulate_usage(usage, response)

        while True:
            calls = _response_function_calls(response)
            if not calls:
                answer = _canonicalize_citations(_response_text(response))
                if _response_was_truncated(response) or has_incomplete_citation(answer):
                    warnings.append(_incomplete_response_warning(response, answer))
                    return self._result(
                        "needs_review",
                        "回答未完整產生，為避免顯示不完整引用，請縮小查詢範圍後重試。",
                        evidence,
                        warnings,
                        tool_calls,
                        usage,
                        started,
                    )
                if any(
                    warning.startswith("Rental Data pagination")
                    or warning.startswith("Rental Data result is incomplete")
                    for warning in warnings
                ):
                    return self._result(
                        "needs_review",
                        "房源資料只讀取了部分頁面，無法確認全部符合條件的房源或完整數量。請縮小條件後重試。",
                        evidence,
                        warnings,
                        tool_calls,
                        usage,
                        started,
                    )
                required_documents = _required_knowledge_documents(question)
                if required_documents:
                    _, available_documents, _ = _evidence_indexes(evidence)
                    missing_documents = required_documents - set(available_documents)
                    if missing_documents:
                        warnings.append(
                            "Required Knowledge MCP documents were not returned: "
                            + ", ".join(sorted(missing_documents))
                        )
                        return self._result(
                            "needs_review",
                            "房源資料已查詢，但尚未取得所需的看房或簽約知識文件，因此不提供未經文件支持的提醒。請稍後重試。",
                            evidence,
                            warnings,
                            tool_calls,
                            usage,
                            started,
                        )
                answer = annotate_listing_summary_citations(answer, evidence)
                if not answer:
                    return self._result(
                        "needs_review",
                        "OpenAI 未提供可用回答。",
                        evidence,
                        warnings + ["OpenAI response contained no final text."],
                        tool_calls,
                        usage,
                        started,
                    )
                verified = self.answer_verifier.verify(answer, evidence)
                return self._result(
                    "needs_review" if warnings or verified["warnings"] else verified["status"],
                    answer, evidence, warnings + verified["warnings"],
                    tool_calls, usage, started,
                )

            if function_call_count + len(calls) > self.max_tool_calls:
                warnings.append(f"Maximum MCP tool call limit ({self.max_tool_calls}) reached.")
                return self._result(
                    "needs_review", "已達工具呼叫上限，未產生最終回答。", evidence, warnings,
                    tool_calls, usage, started,
                )

            outputs: list[dict[str, str]] = []
            for call in calls:
                function_call_count += 1
                function_name = str(_value(call, "name", ""))
                call_id = str(_value(call, "call_id", ""))
                binding = None
                model_result: Any = None
                log = {
                    "server": "unknown",
                    "tool": function_name,
                    "arguments": {},
                    "status": "error",
                    "result_summary": "Unknown function requested.",
                }
                try:
                    arguments = _parse_arguments(_value(call, "arguments"))
                    log["arguments"] = arguments
                    binding = by_function.get(function_name)
                    if binding is None:
                        raise ValueError(f"Unknown MCP function: {function_name}")
                    log["server"] = binding.server_name
                    log["tool"] = str(binding.tool.name)
                    result, page_calls, page_warnings = await call_mcp_tool_with_listing_pages(
                        binding.client,
                        str(binding.tool.name),
                        arguments,
                        listing_cache=listing_cache,
                    )
                    evidence_item = {
                        "server": binding.server_name,
                        "tool": str(binding.tool.name),
                        "result": result,
                    }
                    model_result = result
                    if binding.server_name == "rental_data" and str(binding.tool.name) == "list_listings":
                        model_result = prepare_listing_answer_context(question, result)
                        evidence_item["answer_context"] = {
                            key: model_result[key]
                            for key in (
                                "matching_total", "displayed_count", "display_limit",
                                "matching_ids", "displayed_ids", "partial_display", "filter",
                                "filter_complete", "unresolved_filters", "complete",
                            )
                            if key in model_result
                        }
                    evidence.append(evidence_item)
                    warnings.extend(page_warnings)
                    if (
                        binding.server_name == "rental_data"
                        and str(binding.tool.name) == "list_listings"
                        and isinstance(model_result, dict)
                        and model_result.get("filter_complete") is False
                    ):
                        warnings.append(
                            "Rental Data filter was only partially applied; unresolved conditions: "
                            + ", ".join(model_result.get("unresolved_filters", []))
                        )
                    for page_call in page_calls:
                        page_log = {
                            "server": binding.server_name,
                            "tool": str(binding.tool.name),
                            "arguments": page_call["arguments"],
                            "status": page_call["status"],
                            "result_summary": (
                                _tool_result_summary(result)
                                if binding.server_name == "rental_knowledge"
                                and str(binding.tool.name) == "search_knowledge"
                                else (
                                    f"matched {model_result.get('matching_total')} listing(s); "
                                    f"showing {model_result.get('displayed_count')} of up to "
                                    f"{model_result.get('display_limit')}; complete dataset="
                                    f"{model_result.get('complete', result.get('complete', True))}"
                                    if binding.server_name == "rental_data"
                                    and str(binding.tool.name) == "list_listings"
                                    and isinstance(model_result, dict)
                                    else page_call["result_summary"]
                                )
                            ),
                        }
                        tool_calls.append(page_log)
                    output = result
                except Exception as exc:
                    warnings.append(f"MCP tool call failed: {type(exc).__name__}.")
                    log["result_summary"] = f"{type(exc).__name__}: MCP call failed."
                    tool_calls.append(log)
                    output = {"error": "MCP tool call failed", "error_type": type(exc).__name__}
                    model_result = output
                outputs.append({
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": json.dumps(
                        model_result if binding and binding.server_name == "rental_data"
                        and str(binding.tool.name) == "list_listings" else output,
                        ensure_ascii=False,
                        default=str,
                    ),
                })

            remaining = function_call_count < self.max_tool_calls
            try:
                response = self.client.responses.create(
                    model=self.model,
                    previous_response_id=_value(response, "id"),
                    input=outputs,
                    instructions=OPENAI_INSTRUCTIONS,
                    tools=tools if remaining else [],
                    tool_choice="auto" if remaining else "none",
                    parallel_tool_calls=False,
                    reasoning={"effort": "low"},
                    max_output_tokens=MAX_OUTPUT_TOKENS,
                )
            except Exception as exc:
                raise OpenAIProviderError(
                    type(exc).__name__,
                    self._result(
                        "needs_review", "OpenAI 服務目前無法使用，未產生回答。", evidence,
                        warnings + [f"OpenAI request failed: {type(exc).__name__}."],
                        tool_calls, usage, started,
                    ),
                ) from exc
            self._accumulate_usage(usage, response)

    @staticmethod
    def _accumulate_usage(total: dict[str, int], response: Any) -> None:
        total["requests"] += 1
        usage = _value(response, "usage")
        if usage is None:
            return
        total["input_tokens"] += int(_value(usage, "input_tokens", 0) or 0)
        input_details = _value(usage, "input_tokens_details")
        total["cached_input_tokens"] += int(
            _value(input_details, "cached_tokens", 0) or 0
        )
        total["output_tokens"] += int(_value(usage, "output_tokens", 0) or 0)
        total["total_tokens"] += int(_value(usage, "total_tokens", 0) or 0)

    def _result(
        self,
        status: str,
        answer: str,
        evidence: list[dict[str, Any]],
        warnings: list[str],
        tool_calls: list[dict[str, Any]],
        usage: dict[str, int],
        started: float,
    ) -> dict[str, Any]:
        cached_input = min(
            usage.get("cached_input_tokens", 0), usage.get("input_tokens", 0)
        )
        uncached_input = usage.get("input_tokens", 0) - cached_input
        input_cost = (
            Decimal(uncached_input) * Decimal("0.10")
            + Decimal(cached_input) * Decimal("0.01")
        ) / Decimal(1_000_000)
        output_cost = Decimal(usage.get("output_tokens", 0)) * Decimal("0.50") / Decimal(1_000_000)
        return {
            "status": status,
            "answer": answer,
            "evidence": evidence,
            "warnings": warnings,
            "tool_calls": tool_calls,
            "provider": "OpenAI",
            "fallback_used": True,
            "model": self.model,
            "usage": usage,
            "estimated_cost_usd": float(input_cost + output_cost),
            "duration_seconds": round(time.monotonic() - started, 3),
        }
