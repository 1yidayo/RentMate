"""Run the actual Streamlit script with AppTest and a temporary SQLite database."""

from __future__ import annotations

import os
import sqlite3
import sys
import tempfile
import types as pytypes
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import dotenv
import openai
from google import genai
from streamlit.testing.v1 import AppTest

from services import mcp_client as mcp_client_module
from utils import db


PROJECT_ROOT = Path(__file__).resolve().parent.parent
FORMAL_DB_PATH = Path(db.DB_PATH).resolve()


def _count(path: Path) -> int:
    connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        return int(connection.execute("SELECT COUNT(*) FROM listings").fetchone()[0])
    finally:
        connection.close()


class _FakeResponses:
    def __init__(self) -> None:
        self.calls = 0

    def create(self, **kwargs: Any) -> Any:
        self.calls += 1
        if self.calls == 1:
            assert kwargs.get("tool_choice") == "auto"
            assert any(tool.get("name") == "list_listings" for tool in kwargs.get("tools", []))
            return SimpleNamespace(
                id="resp_ui_tool_call",
                output=[SimpleNamespace(
                    type="function_call",
                    call_id="call_ui_listings",
                    name="list_listings",
                    arguments='{"limit": 200, "offset": 0}',
                )],
                usage=None,
            )

        function_outputs = kwargs.get("input", [])
        assert any(item.get("type") == "function_call_output" for item in function_outputs)
        return SimpleNamespace(
            id="resp_ui_final",
            output_text="????? 4500 ??listing:1?",
            output=[],
            status="completed",
            usage=None,
        )


class _FakeOpenAIClient:
    def __init__(self) -> None:
        self.responses = _FakeResponses()
        self.close_count = 0

    def close(self) -> None:
        self.close_count += 1


def main() -> None:
    formal_before = _count(FORMAL_DB_PATH)
    dotenv.load_dotenv = lambda *args, **kwargs: False
    previous_openai_factory = openai.OpenAI
    previous_gemini_factory = genai.Client

    with tempfile.TemporaryDirectory(prefix="rentmate_streamlit_ui_") as temp_dir:
        test_db = Path(temp_dir) / "ui_test.db"
        db.DB_PATH = test_db
        db.init_db()  # Temporary database only.
        os.environ["RENTMATE_MCP_TEST_DB_PATH"] = str(test_db)

        base_client = mcp_client_module.RentMateMCPClient

        class _TestEnvMCPClient(base_client):
            def __init__(self, *args, **kwargs):
                kwargs["server_env"] = {
                    "PYTHONPATH": os.environ.get("PYTHONPATH", ""),
                    "RENTMATE_MCP_TEST_DB_PATH": str(test_db),
                }
                super().__init__(*args, **kwargs)

        mcp_client_module.RentMateMCPClient = _TestEnvMCPClient

        fake_llm = pytypes.ModuleType("utils.llm")
        fake_llm.extract_listing = lambda _text: {
            "title": "UI test room",
            "rent": 4500,
            "has_ac": None,
        }
        sys.modules["utils.llm"] = fake_llm
        fake_openai = _FakeOpenAIClient()
        openai.OpenAI = lambda *args, **kwargs: fake_openai
        gemini_factory_calls = []

        def unexpected_gemini_fallback(*args, **kwargs):
            gemini_factory_calls.append(True)
            raise AssertionError("Gemini fallback must not run when OpenAI succeeds")

        genai.Client = unexpected_gemini_fallback
        real_init_db = db.init_db
        init_calls = []
        db.init_db = lambda: (init_calls.append(True), real_init_db())[1]

        try:
            app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30)
            app.session_state["page"] = "add"
            app.run()
            if app.exception:
                raise AssertionError("Streamlit add page raised an exception")
            text_area = app.text_area[0]
            text_area.set_value("UI test room monthly rent 4500")
            app.run()
            analyze = next(item for item in app.button if item.key == "btn_text")
            analyze.click()
            app.run()
            preview = app.session_state["pending_listing_preview"]
            assert preview["listing"]["rent"] == 4500
            assert preview["listing"]["has_ac"] is None
            assert _count(test_db) == 0
            print("PASS Streamlit add UI: preview displayed, no insert before confirmation")

            confirm = next(item for item in app.button if item.key == "btn_confirm_listing")
            confirm.click()
            app.run()
            assert _count(test_db) == 1
            saved = sqlite3.connect(test_db)
            try:
                has_ac = saved.execute("SELECT has_ac FROM listings").fetchone()[0]
            finally:
                saved.close()
            assert has_ac is None
            print("PASS Streamlit confirm UI: saves only after click and preserves SQL NULL")

            def fail_extraction(_text):
                raise RuntimeError("scripted extraction failure")

            fake_llm.extract_listing = fail_extraction
            text_area = app.text_area[0]
            text_area.set_value("A different listing that fails extraction")
            app.run()
            app.button(key="btn_text").click()
            app.run()
            assert app.session_state["pending_listing_preview"] is None
            assert _count(test_db) == 1
            print("PASS failed re-extraction: stale preview cleared and cannot be saved")

            fake_llm.extract_listing = lambda _text: {
                "title": "Cancel preview", "rent": 5000, "has_ac": None
            }
            app.button(key="btn_text").click()
            app.run()
            assert app.session_state["pending_listing_preview"] is not None
            app.button(key="btn_cancel_listing").click()
            app.run()
            assert app.session_state["pending_listing_preview"] is None
            assert _count(test_db) == 1
            print("PASS cancelled preview: pending data cleared without a database write")

            app.session_state["page"] = "chat"
            app.run()
            chat_input = app.chat_input[0]
            chat_input.set_value("Find minimum rent")
            app.run()
            assert not app.exception
            captions = [item.value for item in app.caption]
            assert any("verified" in str(value) for value in captions)
            assert fake_openai.responses.calls == 2
            assert fake_openai.close_count == 1
            assert not gemini_factory_calls, "Gemini must remain unused on OpenAI success"
            assert "list_listings" in str([item.value for item in app.markdown])
            assert not init_calls, "existing DB must not be initialized on Streamlit reruns"
            print("PASS Streamlit chat UI: mocked OpenAI called MCP tool and returned answer")
            print("PASS OpenAI primary: client closed and Gemini fallback was not called")
            print("PASS Streamlit reruns: existing isolated DB did not invoke init_db")

            app.session_state["page"] = "compare"
            app.run()
            app.button(key="btn_delete").click()
            app.run()
            assert app.session_state["pending_delete_id"] == 1
            assert _count(test_db) == 1
            app.button(key="btn_cancel_delete").click()
            app.run()
            assert app.session_state["pending_delete_id"] is None
            assert _count(test_db) == 1
            print("PASS delete cancellation: first click did not delete and cancel preserved row")

            app.button(key="btn_delete").click()
            app.run()
            assert _count(test_db) == 1
            app.button(key="btn_confirm_delete").click()
            app.run()
            assert _count(test_db) == 0
            print("PASS delete confirmation: row deleted only after second confirmation")
        finally:
            openai.OpenAI = previous_openai_factory
            genai.Client = previous_gemini_factory
            db.init_db = real_init_db
            mcp_client_module.RentMateMCPClient = base_client
            sys.modules.pop("utils.llm", None)
            os.environ.pop("RENTMATE_MCP_TEST_DB_PATH", None)

    formal_after = _count(FORMAL_DB_PATH)
    assert formal_before == formal_after == 81
    print("PASS formal DB unchanged: before=81, after=81")


if __name__ == "__main__":
    main()
