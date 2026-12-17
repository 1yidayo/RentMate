"""Offline regression for mixed listing/knowledge answers and citation integrity."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from services.openai_provider import MAX_OUTPUT_TOKENS, OpenAIResponsesProvider
from services.knowledge_search import search_documents
from services.listing_answer_context import MAX_DISPLAY_LISTINGS, prepare_listing_answer_context
from services.verification import AnswerVerificationAgent


def _tool(name: str) -> Any:
    return SimpleNamespace(name=name, description=f"fake {name}", inputSchema={"type": "object"})


def _listing(identifier: int, rent: int, size: float) -> dict[str, Any]:
    return {
        "id": identifier,
        "title": f"新莊套房 {identifier}",
        "address": "新北市新莊區中正路",
        "district": "新莊區",
        "location": "新北市新莊區中正路",
        "rent": rent,
        "size_ping": size,
        "building_type": "獨立套房",
        "has_ac": None,
        "has_washing_machine": True,
        "has_fridge": None,
        "has_internet": None,
        "has_parking": None,
        "pet_friendly": None,
    }


class _FakeServerClient:
    def __init__(self, name: str) -> None:
        self.name = name
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.rows = [
            _listing(index, 12000 if index <= 13 else 18000, 10.0 if index % 2 else 8.0)
            for index in range(1, 83)
        ]
        self.rows[13:20] = [
            {**row, "district": "板橋區", "location": "新北市板橋區"}
            for row in self.rows[13:20]
        ]
        self.documents = _read_documents()

    async def list_tools(self) -> list[Any]:
        if self.name == "rental_data":
            return [_tool("list_listings"), _tool("get_listing")]
        return [_tool("search_knowledge"), _tool("get_knowledge_document"), _tool("list_knowledge_topics")]

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((name, arguments))
        if self.name == "rental_data":
            return {
                "listings": self.rows[arguments["offset"]:arguments["offset"] + arguments["limit"]],
                "total": len(self.rows),
                "limit": arguments["limit"],
                "offset": arguments["offset"],
            }
        if name == "search_knowledge":
            results = search_documents(self.documents, arguments["query"], arguments.get("topic"))
            return {"found": bool(results), "query": arguments["query"], "topic": arguments.get("topic"), "results": results}
        return {"found": False, "query": arguments.get("query"), "topic": None, "results": []}


def _read_documents() -> list[dict[str, Any]]:
    root = Path(__file__).resolve().parent.parent / "data" / "knowledge" / "documents"
    docs = []
    for path in root.glob("*.md"):
        text = path.read_text(encoding="utf-8")
        _, front, body = text.split("---", 2)
        fields: dict[str, str] = {}
        content_lines: list[str] = []
        in_content = False
        for line in front.splitlines():
            if line.startswith("content:"):
                in_content = True
                continue
            if in_content:
                content_lines.append(line.strip())
            elif ": " in line:
                key, value = line.split(": ", 1)
                fields[key] = value.strip(" '")
        fields["content"] = " ".join(content_lines)
        docs.append(fields)
    return docs


class _FakeResponses:
    def __init__(self, *, partial: bool = False, allow_missing_knowledge: bool = False) -> None:
        self.calls: list[dict[str, Any]] = []
        self.partial = partial
        self.allow_missing_knowledge = allow_missing_knowledge

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if len(self.calls) == 1:
            return SimpleNamespace(
                id="resp_tools",
                status="completed",
                output=[
                    SimpleNamespace(type="function_call", name="list_listings", arguments='{"limit":50,"offset":0}', call_id="d1"),
                    SimpleNamespace(type="function_call", name="search_knowledge", arguments='{"query":"看房 簽約 注意事項","topic":null}', call_id="k1"),
                ],
                usage=None,
            )
        outputs = [json.loads(item["output"]) for item in kwargs["input"]]
        assert len(outputs) == 2
        assert outputs[0]["total"] == 82
        assert outputs[0]["matching_total"] == 13
        assert len(outputs[0]["listings"]) == MAX_DISPLAY_LISTINGS
        assert outputs[0]["partial_display"] is True
        docs = {doc["document_id"]: doc for doc in outputs[1]["results"]}
        required = {"viewing-checklist-zh-tw", "lease-signing-checklist-zh-tw"}
        if not self.allow_missing_knowledge:
            assert required <= set(docs)
        assert all(doc["content"] for doc in docs.values())
        assert all(doc["source_url"].startswith("https://") for doc in docs.values())
        assert all(doc["source_name"] and doc["checked_date"] for doc in docs.values())
        if self.partial:
            return SimpleNamespace(
                id="resp_partial", status="incomplete",
                incomplete_details=SimpleNamespace(reason="max_output_tokens"),
                output_text="符合條件房源 2 間\n最後一筆【listing:", output=[], usage=None,
            )
        shown_rows = outputs[0]["listings"]
        listing_lines = "\n".join(
            f"新莊區｜月租 {row['rent']:,} 元｜室內 {int(row['size_ping'])} 坪【listing:{row['id']}】"
            for row in shown_rows
        )
        answer = (
            "符合條件的房源共 13 間：\n" + listing_lines + "\n"
            "以下列出前 10 筆。\n"
            "看房注意事項：看房時檢查房屋設備、確認水電與網路。【doc:viewing-checklist-zh-tw】\n"
            "簽約注意事項：核對租金、支付日期及押金返還方式。【doc:lease-signing-checklist-zh-tw】"
        )
        return SimpleNamespace(id="resp_final", status="completed", output_text=answer, output=[], usage=None)


class _FakeOpenAI:
    def __init__(self, *, partial: bool = False, allow_missing_knowledge: bool = False) -> None:
        self.responses = _FakeResponses(
            partial=partial, allow_missing_knowledge=allow_missing_knowledge
        )


class _FakeClients:
    def __init__(self) -> None:
        self.data = _FakeServerClient("rental_data")
        self.knowledge = _FakeServerClient("rental_knowledge")


async def _run() -> None:
    assert MAX_OUTPUT_TOKENS >= 1400
    local_client = _FakeServerClient("rental_knowledge")
    found = search_documents(local_client.documents, "看房 簽約 注意事項")
    found_ids = {doc["document_id"] for doc in found}
    assert {"viewing-checklist-zh-tw", "lease-signing-checklist-zh-tw"} <= found_ids
    assert {doc["document_id"] for doc in search_documents(local_client.documents, "看房 注意事項", "看房")} == {"viewing-checklist-zh-tw"}
    assert {doc["document_id"] for doc in search_documents(local_client.documents, "租屋 契約", "簽約")} == {"lease-signing-checklist-zh-tw"}
    print("PASS keyword knowledge search: both real catalog documents returned with content and sources")

    unsupported_filter = prepare_listing_answer_context(
        "找出室內 10 坪以上的房源", {"listings": local_client.rows, "total": 82, "offset": 0, "limit": 82, "complete": True}
    )
    assert unsupported_filter["filter_complete"] is False
    assert unsupported_filter["matching_total"] is None
    print("PASS unparsed filter: no unsupported exhaustive match count is exposed")
    tri_state_rows = [
        {"id": 1, "rent": 10000, "district": "新莊區", "has_washing_machine": True},
        {"id": 2, "rent": 10000, "district": "新莊區", "has_washing_machine": False},
        {"id": 3, "rent": 10000, "district": "新莊區", "has_washing_machine": None},
    ]
    washer_filter = prepare_listing_answer_context(
        "找出有洗衣機的房源", {"listings": tri_state_rows, "total": 3, "offset": 0, "limit": 3, "complete": True}
    )
    assert washer_filter["matching_total"] == 1
    assert [row["id"] for row in washer_filter["listings"]] == [1]
    assert washer_filter["filter_complete"] is True
    print("PASS tri-state filter: only explicit True matches '有洗衣機'; False/None do not")

    clients = _FakeClients()
    openai = _FakeOpenAI()
    result = await OpenAIResponsesProvider(openai, max_tool_calls=2).run(
        "請找出新莊區月租 15,000 元以下的房源，並根據租屋知識提醒我看房及簽約時需要注意什麼。", clients
    )
    assert result["status"] == "verified", result
    assert "符合條件的房源共 13 間【query:rental_data.list_listings】" in result["answer"]
    assert "10 坪【listing:1】" in result["answer"]
    assert "8 坪【listing:2】" in result["answer"]
    assert "前 10 筆" in result["answer"]
    assert "看房時檢查房屋設備" in result["answer"]
    assert "核對租金、支付日期及押金返還方式" in result["answer"]
    assert "【doc:viewing-checklist-zh-tw】" in result["answer"]
    assert "【doc:lease-signing-checklist-zh-tw】" in result["answer"]
    assert any(call["tool"] == "search_knowledge" and "viewing-checklist-zh-tw" in call["result_summary"] and "full content" in call["result_summary"] for call in result["tool_calls"])
    assert len(result["evidence"][0]["result"]["listings"]) == 82
    assert result["evidence"][0]["answer_context"]["matching_ids"] == list(range(1, 14))
    assert result["evidence"][0]["answer_context"]["displayed_ids"] == list(range(1, 11))
    print("PASS mixed response: 82 rows filtered, only 10 shown, total is correct, both docs returned, citations verify")

    # Each listing's decimal DB representation supports the equivalent integer display,
    # but a value from a different row cannot be borrowed as support.
    evidence = [{"server": "rental_data", "tool": "list_listings", "result": {
        "listings": [_listing(83, 12000, 10.0), _listing(84, 9000, 8.0)],
        "total": 2, "limit": 2, "offset": 0, "complete": True,
    }, "answer_context": {"matching_total": 2}}]
    verifier = AnswerVerificationAgent()
    correct = verifier.verify(
        "新莊房源室內 10 坪【listing:83】\n另一間室內 8 坪【listing:84】", evidence
    )
    assert correct["status"] == "verified", correct
    wrong_rent = verifier.verify("月租 13,000 元【listing:83】", evidence)
    assert wrong_rent["status"] == "needs_review", wrong_rent
    wrong_area = verifier.verify("新莊房源室內 8 坪【listing:83】", evidence)
    assert wrong_area["status"] == "needs_review", wrong_area
    out_of_filter = verifier.verify("月租 18,000 元【listing:85】", [{
        "server": "rental_data", "tool": "list_listings", "result": {
            "listings": [_listing(83, 12000, 10.0), _listing(84, 9000, 8.0), _listing(85, 18000, 10.0)],
            "total": 3, "limit": 3, "offset": 0, "complete": True,
        },
        "answer_context": {"matching_total": 2, "displayed_ids": [83, 84]},
    }])
    assert out_of_filter["status"] == "needs_review", out_of_filter
    print("PASS numeric verification: 10.0 equals 10; wrong rent and cross-listing area remain rejected")

    partial = await OpenAIResponsesProvider(_FakeOpenAI(partial=True), max_tool_calls=2).run(
        "請找出新莊區月租 15,000 元以下的房源，並根據租屋知識提醒我看房及簽約時需要注意什麼。", _FakeClients()
    )
    assert partial["status"] == "needs_review", partial
    assert "【listing:" not in partial["answer"]
    assert any("incomplete_reason=max_output_tokens" in warning and "partial_citation=True" in warning for warning in partial["warnings"])
    print("PASS truncated output: partial citation is withheld and marked needs_review")

    no_knowledge = _FakeClients()
    no_knowledge.knowledge.documents = []
    no_docs_result = await OpenAIResponsesProvider(
        _FakeOpenAI(allow_missing_knowledge=True), max_tool_calls=2
    ).run("請找出新莊區月租 15,000 元以下的房源，並提醒我看房及簽約注意事項。", no_knowledge)
    assert no_docs_result["status"] == "needs_review"
    assert "尚未取得" in no_docs_result["answer"]
    assert any("no knowledge document content was returned" in call["result_summary"] for call in no_docs_result["tool_calls"] if call["tool"] == "search_knowledge")
    print("PASS missing knowledge: provider refuses to pretend documents were retrieved")


def main() -> None:
    asyncio.run(_run())


if __name__ == "__main__":
    main()
