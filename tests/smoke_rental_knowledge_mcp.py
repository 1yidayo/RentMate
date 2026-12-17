"""Read-only end-to-end smoke test for both RentMate MCP servers."""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
from pathlib import Path
from typing import Any

from utils.db import DB_PATH
from services.mcp_client import PROJECT_ROOT, RentMateMCPClient


def _read_only_listing_count() -> int:
    database_path = Path(DB_PATH).resolve()
    if not database_path.is_file():
        raise FileNotFoundError(f"Formal database is missing: {database_path}")
    connection = sqlite3.connect(database_path.as_uri() + "?mode=ro", uri=True)
    try:
        return int(connection.execute("SELECT COUNT(*) FROM listings").fetchone()[0])
    finally:
        connection.close()


def _server_environment() -> dict[str, str] | None:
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

    async with RentMateMCPClient(server_env=_server_environment()) as clients:
        data_client = clients.data
        knowledge_client = clients.knowledge
        if data_client.initialize_result is None or knowledge_client.initialize_result is None:
            raise AssertionError("Both MCP sessions must initialize")
        print("PASS simultaneous startup: Rental Data and Rental Knowledge sessions initialized")

        data_tools = {tool.name for tool in await data_client.list_tools()}
        if not {"list_listings", "get_listing"}.issubset(data_tools):
            raise AssertionError(f"Rental Data tools missing: {sorted(data_tools)}")
        data_resources = {str(item.uri) for item in await data_client.list_resources()}
        if not {"rentmate://schema/listing", "rentmate://listings/summary"}.issubset(data_resources):
            raise AssertionError(f"Rental Data resources missing: {sorted(data_resources)}")

        knowledge_tools = {tool.name for tool in await knowledge_client.list_tools()}
        expected_tools = {"search_knowledge", "get_knowledge_document", "list_knowledge_topics"}
        if not expected_tools.issubset(knowledge_tools):
            raise AssertionError(f"Knowledge tools missing: {sorted(knowledge_tools)}")
        print("PASS tools/list: " + ", ".join(sorted(knowledge_tools)))

        knowledge_resources = {str(item.uri) for item in await knowledge_client.list_resources()}
        if "rentmate-knowledge://catalog" not in knowledge_resources:
            raise AssertionError(f"Knowledge catalog resource missing: {sorted(knowledge_resources)}")
        templates = await knowledge_client.list_resource_templates()
        templates_by_uri = {template.uri_template: template for template in templates}
        document_template_uri = "rentmate-knowledge://documents/{document_id}"
        if document_template_uri not in templates_by_uri:
            raise AssertionError(f"Knowledge document resource template missing: {sorted(templates_by_uri)}")
        print("PASS resources/list and templates/list: catalog and document URI template")

        search = await knowledge_client.search_knowledge("押金")
        if not search.get("found") or not search.get("results"):
            raise AssertionError(f"Knowledge search returned no matches: {search!r}")
        required_metadata = {"document_id", "title", "topic", "content", "source_name", "source_url", "checked_date"}
        if not required_metadata.issubset(search["results"][0]):
            raise AssertionError("Search result omitted document content or source metadata")
        print(f"PASS search_knowledge: found {len(search['results'])} sourced document(s)")

        document_id = search["results"][0]["document_id"]
        fetched = await knowledge_client.get_knowledge_document(document_id)
        if not fetched.get("found") or not fetched.get("document", {}).get("content"):
            raise AssertionError(f"get_knowledge_document failed: {fetched!r}")
        print("PASS get_knowledge_document: complete document and source metadata returned")

        topics = await knowledge_client.list_knowledge_topics()
        if topics.get("count", 0) < 3 or not topics.get("topics"):
            raise AssertionError(f"Expected at least three knowledge topics: {topics!r}")
        print("PASS list_knowledge_topics: " + ", ".join(topics["topics"]))

        catalog = json.loads(_resource_text(await knowledge_client.read_resource("rentmate-knowledge://catalog")))
        if len(catalog.get("documents", [])) < 3:
            raise AssertionError("Knowledge catalog resource omitted documents")
        document_uri = f"rentmate-knowledge://documents/{document_id}"
        resource_document = json.loads(_resource_text(await knowledge_client.read_resource(document_uri)))
        if resource_document.get("document_id") != document_id:
            raise AssertionError("Knowledge document Resource returned the wrong document")
        print("PASS resources/read: catalog and document template returned JSON")

        missing = await knowledge_client.get_knowledge_document("does-not-exist")
        if missing.get("found") is not False or missing.get("document") is not None:
            raise AssertionError(f"Missing document was not handled explicitly: {missing!r}")
        print("PASS get_knowledge_document: missing ID returns found=false")

        data_page = await data_client.list_listings(limit=2)
        if data_page.get("total") != before or not data_page.get("listings"):
            raise AssertionError("Rental Data list_listings behavior changed")
        listing_id = data_page["listings"][0]["id"]
        data_item = await data_client.get_listing(listing_id)
        if not data_item.get("found"):
            raise AssertionError("Rental Data get_listing behavior changed")
        print(f"PASS Rental Data regression: list_listings and get_listing (ID {listing_id})")

    after = _read_only_listing_count()
    if after != before:
        raise AssertionError(f"Formal DB count changed: {before} -> {after}")
    print("PASS shutdown: both MCP sessions, transports, and subprocesses closed")
    print(f"PASS formal DB read-only count: before={before}, after={after}")


if __name__ == "__main__":
    asyncio.run(_run_smoke())
