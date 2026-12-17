"""Read-only end-to-end smoke test for the Rental Data MCP Server."""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
from pathlib import Path
import sys
from typing import Any

from utils.db import DB_PATH
from services.mcp_client import PROJECT_ROOT, RentalDataMCPClient


def _read_only_listing_count() -> int:
    database_path = Path(DB_PATH).resolve()
    if not database_path.is_file():
        raise FileNotFoundError(f"Formal database is missing: {database_path}")
    connection = sqlite3.connect(database_path.as_uri() + "?mode=ro", uri=True)
    try:
        return int(connection.execute("SELECT COUNT(*) FROM listings").fetchone()[0])
    finally:
        connection.close()


def _test_server_environment() -> dict[str, str] | None:
    """Pass only PYTHONPATH when testing via a system Python outside the venv."""
    python_path = os.environ.get("PYTHONPATH")
    return {"PYTHONPATH": python_path} if python_path else None


def _resource_text(contents: list[Any]) -> str:
    for item in contents:
        if getattr(item, "text", None) is not None:
            return item.text
    raise AssertionError("Resource returned no text content")


async def _run_smoke() -> None:
    before = _read_only_listing_count()
    if before != 81:
        raise AssertionError(f"Expected 81 formal listings before test, found {before}")

    server_env = _test_server_environment()
    async with RentalDataMCPClient(server_env=server_env) as client:
        if client.initialize_result is None:
            raise AssertionError("MCP initialize did not complete")
        print("PASS connection: MCP initialize completed")

        tools = await client.list_tools()
        tool_names = sorted(tool.name for tool in tools)
        if not {"list_listings", "get_listing"}.issubset(tool_names):
            raise AssertionError(f"Expected tools missing from {tool_names}")
        print("PASS tools/list:", ", ".join(tool_names))

        resources = await client.list_resources()
        resource_uris = sorted(str(resource.uri) for resource in resources)
        expected_resources = {
            "rentmate://schema/listing",
            "rentmate://listings/summary",
        }
        if not expected_resources.issubset(set(resource_uris)):
            raise AssertionError(f"Expected resources missing from {resource_uris}")
        print("PASS resources/list:", ", ".join(resource_uris))

        schema_text = _resource_text(await client.read_resource("rentmate://schema/listing"))
        schema = json.loads(schema_text)
        if "has_ac" not in schema.get("properties", {}):
            raise AssertionError("Listing schema resource omitted has_ac")

        summary_text = _resource_text(await client.read_resource("rentmate://listings/summary"))
        summary = json.loads(summary_text)
        if summary.get("total_listings") != before:
            raise AssertionError(f"Summary count differs: {summary.get('total_listings')}")
        print("PASS resources/read: schema and summary are readable")

        page = await client.list_listings(limit=3, offset=0)
        listings = page.get("listings")
        if not isinstance(listings, list) or not listings:
            raise AssertionError(f"list_listings returned no rows: {page!r}")
        if page.get("total") != before or len(listings) > 3:
            raise AssertionError(f"Unexpected list result metadata: {page!r}")
        if any("contact" in row or "raw_text" in row or "source_url" in row for row in listings):
            raise AssertionError("A listing response included excluded private/raw fields")
        print(f"PASS list_listings: {len(listings)} public listing(s), total={page['total']}")

        listing_id = listings[0]["id"]
        fetched = await client.get_listing(listing_id)
        if not fetched.get("found") or fetched.get("listing", {}).get("id") != listing_id:
            raise AssertionError(f"get_listing failed for existing ID {listing_id}: {fetched!r}")
        print(f"PASS get_listing: existing ID {listing_id} returned")

        missing = await client.get_listing(2**63 - 1)
        if missing.get("found") is not False or missing.get("listing") is not None:
            raise AssertionError(f"Nonexistent ID was not handled: {missing!r}")
        print("PASS get_listing: nonexistent ID returns found=false")

    after = _read_only_listing_count()
    if after != before:
        raise AssertionError(f"Formal DB count changed during read-only test: {before} -> {after}")
    print(f"PASS shutdown: MCP session, STDIO transport, and server process closed")
    print(f"PASS formal DB read-only count: before={before}, after={after}")


if __name__ == "__main__":
    asyncio.run(_run_smoke())
