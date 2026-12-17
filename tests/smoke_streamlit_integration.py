"""Isolated integration checks for Streamlit's Agent and confirmed intake flows."""

from __future__ import annotations

import asyncio
import json
import os
import re
import sqlite3
import sys
import tempfile
import traceback
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from google.genai import types
from dotenv import load_dotenv

from services.listing_intake import (
    UserConfirmationRequired,
    insert_confirmed_listing,
    prepare_listing_preview,
)
from services.mcp_client import RentMateMCPClient
from services.orchestrator import OrchestratorAgent
from services.verification import AnswerVerificationAgent
from utils import db


PROJECT_ROOT = Path(__file__).resolve().parent.parent
FORMAL_DB_PATH = Path(db.DB_PATH).resolve()


def _redact_traceback(value: str) -> str:
    value = re.sub(r"\bAIza[0-9A-Za-z_-]{20,}\b", "[REDACTED_API_KEY]", value)
    value = re.sub(
        r"(?i)(x-goog-api-key\s*[:=]\s*)[^\s,;]+",
        r"\1[REDACTED]",
        value,
    )
    value = re.sub(
        r"(?i)(authorization\s*[:=]\s*bearer\s+)[^\s,;]+",
        r"\1[REDACTED]",
        value,
    )
    return value


def _ro_count(path: Path) -> int:
    connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        return int(connection.execute("SELECT COUNT(*) FROM listings").fetchone()[0])
    finally:
        connection.close()


def _server_env(test_db_path: Path) -> dict[str, str]:
    python_path = os.environ.get("PYTHONPATH", "")
    parts = [str(PROJECT_ROOT), *[part for part in python_path.split(os.pathsep) if part]]
    return {
        "PYTHONPATH": os.pathsep.join(dict.fromkeys(parts)),
        "RENTMATE_MCP_TEST_DB_PATH": str(test_db_path.resolve()),
    }


def _function_reply(name: str, args: dict[str, Any]) -> Any:
    content = types.Content(role="model", parts=[types.Part(function_call=types.FunctionCall(name=name, args=args))])
    return SimpleNamespace(candidates=[SimpleNamespace(content=content)], text=None)


def _text_reply(text: str) -> Any:
    content = types.Content(role="model", parts=[types.Part(text=text)])
    return SimpleNamespace(candidates=[SimpleNamespace(content=content)], text=text)


def _function_result(contents: list[Any], name: str) -> dict[str, Any]:
    for content in reversed(contents):
        for part in getattr(content, "parts", []) or []:
            result = getattr(part, "function_response", None)
            if result is not None and result.name == name:
                return result.response
    raise AssertionError(f"No MCP response for {name}")


class _ScriptedModels:
    def __init__(self, replies: list[Any], finalizer=None) -> None:
        self.replies = list(replies)
        self.finalizer = finalizer
        self.configs: list[Any] = []

    def generate_content(self, *, model: str, contents: Any, config: Any) -> Any:
        self.configs.append(config)
        if self.replies:
            return self.replies.pop(0)
        if self.finalizer:
            return self.finalizer(contents)
        raise AssertionError("Scripted Gemini response list exhausted")


class _ScriptedGemini:
    def __init__(self, replies: list[Any], finalizer=None) -> None:
        self.models = _ScriptedModels(replies, finalizer)


class _TracingGeminiClient:
    """Capture only a redacted traceback if the live SDK call fails."""

    def __init__(self, client: Any) -> None:
        self._client = client
        self.failures: list[str] = []
        self.models = SimpleNamespace(generate_content=self._generate_content)

    def _generate_content(self, **kwargs: Any) -> Any:
        try:
            return self._client.models.generate_content(**kwargs)
        except Exception:
            self.failures.append(_redact_traceback(traceback.format_exc()))
            raise

    def close(self) -> None:
        self._client.close()


def _seed_isolated_db(path: Path) -> list[int]:
    db.DB_PATH = path
    db.init_db()  # Only initializes the temporary test database.
    samples = [
        {"title": "測試套房 A", "rent": 9000, "location": "台北市測試區", "has_ac": True},
        {"title": "測試套房 B", "rent": 7000, "location": "台北市測試區", "has_ac": False},
        {"title": "測試套房 C", "rent": 11000, "location": "新北市測試區", "has_ac": None},
    ]
    return [db.insert_listing(sample) for sample in samples]


async def _test_real_mcp_and_ui_services(test_db_path: Path) -> None:
    ids = _seed_isolated_db(test_db_path)
    clients = RentMateMCPClient(server_env=_server_env(test_db_path))
    async with clients:
        # Minimum rent uses a real STDIO Data Server; only the Gemini response is scripted.
        def finalize_minimum(contents: list[Any]) -> Any:
            rows = _function_result(contents, "list_listings")["listings"]
            cheapest = min(rows, key=lambda row: row["rent"])
            return _text_reply(f"最低租金為 {cheapest['rent']} 元。【listing:{cheapest['id']}】")

        minimum_gemini = _ScriptedGemini(
            [_function_reply("list_listings", {"limit": 200, "offset": 0})],
            finalize_minimum,
        )
        minimum = await OrchestratorAgent(minimum_gemini).run("請查詢最低租金", clients)
        assert minimum["status"] == "verified", minimum
        assert "7000" in minimum["answer"]
        assert minimum["tool_calls"][0]["server"] == "rental_data"
        print("PASS isolated MCP minimum rent: 7000 via Rental Data Server")

        signing = await OrchestratorAgent(_ScriptedGemini([
            _function_reply("search_knowledge", {"query": "簽約", "topic": "簽約"}),
            _text_reply("簽約前確認租金押金、租期與修繕責任。【doc:lease-signing-checklist-zh-tw】"),
        ])).run("租屋簽約要注意什麼", clients)
        assert signing["tool_calls"][0]["server"] == "rental_knowledge"
        assert signing["status"] == "verified", signing
        print("PASS knowledge question: Knowledge Server evidence verified")

        mixed = await OrchestratorAgent(_ScriptedGemini([
            _function_reply("list_listings", {"limit": 10, "offset": 0}),
            _function_reply("search_knowledge", {"query": "水電費", "topic": "租屋常見問題"}),
            _text_reply("已查詢房源和租屋常見問題。【doc:rental-faq-zh-tw】"),
        ])).run("比較房源並查看水電注意事項", clients)
        assert {call["server"] for call in mixed["tool_calls"]} == {
            "rental_data", "rental_knowledge"
        }
        assert set(mixed) >= {"status", "answer", "evidence", "warnings", "tool_calls"}
        print("PASS mixed question and Verified Result shape: both Servers returned evidence")

        unsupported = AnswerVerificationAgent().verify(
            "房屋位於火星基地。【listing:12】",
            [{"result": {"listing": {"id": 12, "rent": 9000, "has_ac": None}}}],
        )
        assert unsupported["status"] == "needs_review", unsupported
        print("PASS unsupported response displayed as needs_review")

        data_rows = db.get_all_listings()
        filtered = [row for row in data_rows if row["rent"] <= 9000 and row["has_ac"] in (True, 1)]
        assert len(filtered) == 1 and filtered[0]["id"] == ids[0]
        # Delete behavior is checked only against the isolated database.
        db.delete_listing(ids[1])
        assert db.get_listing_by_id(ids[1]) is None
        assert len(db.get_all_listings()) == 2
        print("PASS isolated compare/filter/delete DB functions")

    assert clients.data.session is None and clients.knowledge.session is None
    print("PASS MCP sessions and subprocesses close after each Streamlit operation")


def _test_preview_confirmation_and_null(test_db_path: Path) -> None:
    db.DB_PATH = test_db_path
    db.init_db()  # Separate temporary database; the formal DB is never initialized.
    before = _ro_count(test_db_path)
    source = "測試房源租金 4500 元，房內未提及冷氣。"
    candidate = {
        "title": "測試房源",
        "rent": 4500,
        "has_ac": None,
    }
    preview = prepare_listing_preview(source, extractor=lambda _text: dict(candidate))
    assert preview["listing"]["has_ac"] is None
    assert _ro_count(test_db_path) == before  # Preview itself never writes.
    try:
        insert_confirmed_listing(preview, confirmed=False)
    except UserConfirmationRequired:
        pass
    else:
        raise AssertionError("Listing was allowed to save without explicit confirmation")
    assert _ro_count(test_db_path) == before
    print("PASS intake preview: no write before user confirmation")

    listing_id = insert_confirmed_listing(preview, confirmed=True)
    assert _ro_count(test_db_path) == before + 1
    connection = sqlite3.connect(test_db_path)
    try:
        saved_value = connection.execute(
            "SELECT has_ac FROM listings WHERE id = ?", (listing_id,)
        ).fetchone()[0]
    finally:
        connection.close()
    assert saved_value is None
    print("PASS confirmed save: row inserted and equipment None persisted as SQL NULL")


def _check_chat_is_mcp_only() -> None:
    source = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")
    chat_section = source.split('elif page == "chat":', 1)[1]
    assert "get_all_listings" not in chat_section
    assert "answer_question" not in chat_section
    assert "RentMateMCPClient" in chat_section and "run_with_provider_fallback" in chat_section
    print("PASS Streamlit chat source: no direct DB/legacy answer bypass")


def _test_conditional_db_initialization(path: Path) -> None:
    original_path = db.DB_PATH
    original_init = db.init_db
    try:
        db.DB_PATH = path
        assert db.ensure_db_initialized() is True
        assert path.is_file()
        calls = []
        db.init_db = lambda: calls.append(True)
        assert db.ensure_db_initialized() is False
        assert calls == []
        print("PASS DB initialization: missing temp DB initialized once; existing DB checked without init_db")
    finally:
        db.DB_PATH = original_path
        db.init_db = original_init


def main() -> None:
    formal_before = _ro_count(FORMAL_DB_PATH)
    with tempfile.TemporaryDirectory(prefix="rentmate_ui_test_") as temp_dir:
        temp_root = Path(temp_dir)
        _test_conditional_db_initialization(temp_root / "init_lifecycle.db")
        _test_preview_confirmation_and_null(temp_root / "preview_test.db")
        asyncio.run(_test_real_mcp_and_ui_services(temp_root / "mcp_integration.db"))
    formal_after = _ro_count(FORMAL_DB_PATH)
    assert formal_before == formal_after == 81, (formal_before, formal_after)
    _check_chat_is_mcp_only()
    print(f"PASS formal database unchanged: before={formal_before}, after={formal_after}")


if __name__ == "__main__":
    if "--live-gemini" in sys.argv:
        from google import genai

        # Load through python-dotenv at a stable path; never inspect or print values.
        load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)
        formal_before = _ro_count(FORMAL_DB_PATH)
        with tempfile.TemporaryDirectory(prefix="rentmate_live_gemini_") as temp_dir:
            test_db_path = Path(temp_dir) / "isolated_live.db"
            _seed_isolated_db(test_db_path)
            try:
                gemini_client = _TracingGeminiClient(genai.Client())
            except Exception as exc:
                print(f"LIVE GEMINI BLOCKED: client setup failed ({type(exc).__name__}).")
                print("Redacted initialization traceback:")
                print(_redact_traceback(traceback.format_exc()))
            else:
                print("LIVE GEMINI CLIENT INITIALIZED; credential values redacted.")
                async def _live_call():
                    async with RentMateMCPClient(server_env=_server_env(test_db_path)) as clients:
                        return await OrchestratorAgent(gemini_client, max_tool_calls=2).run(
                            "請務必使用房源查詢工具列出資料並回答最低租金與房源 ID。", clients
                        )

                try:
                    result = asyncio.run(_live_call())
                except Exception:
                    print("LIVE GEMINI TEST FAILED; redacted traceback:")
                    print(_redact_traceback(traceback.format_exc()))
                    result = None
                finally:
                    gemini_client.close()

                if result is not None:
                    calls = result.get("tool_calls", [])
                    print("LIVE GEMINI API REQUEST SENT: yes (Orchestrator called generate_content).")
                    print("LIVE GEMINI RESULT:", json.dumps({
                        "status": result.get("status"),
                        "answer": result.get("answer"),
                        "tool_calls": calls,
                        "warning_types": [warning.split(":", 1)[0] for warning in result.get("warnings", [])],
                    }, ensure_ascii=False))
                    if gemini_client.failures:
                        print("Redacted Gemini request traceback:")
                        print(gemini_client.failures[-1])
                    if not any(call.get("server") == "rental_data" for call in calls):
                        print("LIVE GEMINI CHECK: no Rental Data function call was returned.")
                    elif not result.get("answer"):
                        print("LIVE GEMINI CHECK: MCP was called, but no final answer was returned.")
                    else:
                        print("LIVE GEMINI CHECK: MCP result was returned and a final answer was produced.")
        formal_after = _ro_count(FORMAL_DB_PATH)
        assert formal_before == formal_after == 81, (formal_before, formal_after)
        print(f"LIVE GEMINI formal DB unchanged: before={formal_before}, after={formal_after}")
    else:
        main()
