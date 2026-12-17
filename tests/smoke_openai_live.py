"""One-shot low-token OpenAI Responses -> real MCP smoke test.

This script is intentionally opt-in and makes no request unless run directly.
It disables SDK retries and writes only to a disposable SQLite database.
"""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import tempfile
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from services.mcp_client import RentMateMCPClient
from services.openai_provider import OpenAIResponsesProvider
from utils import db


ROOT = Path(__file__).resolve().parent.parent
FORMAL_DB = Path(db.DB_PATH).resolve()


def _read_count(path: Path) -> int:
    connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        return int(connection.execute("SELECT COUNT(*) FROM listings").fetchone()[0])
    finally:
        connection.close()


def _server_env(test_db: Path) -> dict[str, str]:
    paths = [str(ROOT)]
    paths.extend(item for item in os.environ.get("PYTHONPATH", "").split(os.pathsep) if item)
    return {
        "PYTHONPATH": os.pathsep.join(dict.fromkeys(paths)),
        "RENTMATE_MCP_TEST_DB_PATH": str(test_db.resolve()),
    }


def _seed_temp_db(path: Path) -> None:
    db.DB_PATH = path
    db.init_db()
    db.insert_listing({"title": "API smoke A", "rent": 9000, "has_ac": True})
    db.insert_listing({"title": "API smoke B", "rent": 7000, "has_ac": None})
    db.insert_listing({"title": "API smoke C", "rent": 11000, "has_ac": False})


async def _real_test(test_db: Path) -> dict:
    client = OpenAI(max_retries=0, timeout=30.0)
    try:
        async with RentMateMCPClient(server_env=_server_env(test_db)) as clients:
            result = await OpenAIResponsesProvider(
                client, model="gpt-6-luna", max_tool_calls=1
            ).run("目前最低租金是多少？", clients)
            assert clients.data.session is not None
            assert clients.knowledge.session is not None
            return result
    finally:
        client.close()


def main() -> int:
    # Load only into this process. Never print, log, or serialize the key.
    load_dotenv(dotenv_path=ROOT / ".env", override=False)
    is_configured = bool(os.environ.get("OPENAI_API_KEY", "").strip())
    print("OPENAI_API_KEY:", "已設定" if is_configured else "未設定")
    before = _read_count(FORMAL_DB)
    if not is_configured:
        print(f"LIVE TEST NOT RUN: missing key; formal DB count={before}.")
        return 2

    try:
        with tempfile.TemporaryDirectory(prefix="rentmate_openai_live_") as temp_dir:
            test_db = Path(temp_dir) / "isolated_live.db"
            _seed_temp_db(test_db)
            result = asyncio.run(_real_test(test_db))
    except Exception as exc:
        status = getattr(exc, "status_code", None)
        print("LIVE TEST FAILED:", type(exc).__name__, "status=" + str(status))
        after = _read_count(FORMAL_DB)
        print(f"Formal DB read-only count: before={before}, after={after}.")
        return 1

    after = _read_count(FORMAL_DB)
    calls = [
        {"server": call.get("server"), "tool": call.get("tool"), "status": call.get("status")}
        for call in result.get("tool_calls", [])
    ]
    print("provider:", result.get("provider"))
    print("model:", result.get("model"))
    print("fallback_used:", result.get("fallback_used"))
    print("status:", result.get("status"))
    print("tool_calls:", json.dumps(calls, ensure_ascii=False))
    print("answer:", result.get("answer"))
    print("usage:", json.dumps(result.get("usage"), ensure_ascii=False))
    print("estimated_cost_usd:", result.get("estimated_cost_usd"))
    print("duration_seconds:", result.get("duration_seconds"))
    print("warnings:", json.dumps(result.get("warnings", []), ensure_ascii=False))
    print(f"Formal DB read-only count: before={before}, after={after}.")

    if after != before or result.get("provider") != "OpenAI":
        return 1
    if len(calls) != 1 or calls[0] != {
        "server": "rental_data", "tool": "list_listings", "status": "ok"
    }:
        return 1
    if not result.get("answer") or not result.get("usage", {}).get("total_tokens"):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
