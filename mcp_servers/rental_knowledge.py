"""Keyword-search MCP Server for RentMate's local rental knowledge base."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing_extensions import TypedDict

import yaml
from mcp.server import MCPServer
from services.knowledge_search import search_documents


PROJECT_ROOT = Path(__file__).resolve().parent.parent
KNOWLEDGE_ROOT = PROJECT_ROOT / "data" / "knowledge"
CATALOG_PATH = KNOWLEDGE_ROOT / "catalog.yaml"
REQUIRED_DOCUMENT_FIELDS = {
    "document_id",
    "title",
    "topic",
    "content",
    "source_name",
    "source_url",
    "checked_date",
}

logging.basicConfig(stream=sys.stderr, level=logging.WARNING)
logger = logging.getLogger("rentmate.mcp.rental_knowledge")


class KnowledgeDocument(TypedDict):
    document_id: str
    title: str
    topic: str
    content: str
    source_name: str
    source_url: str
    checked_date: str


class SearchKnowledgeResult(TypedDict):
    found: bool
    query: str
    topic: str | None
    results: list[KnowledgeDocument]


class GetKnowledgeDocumentResult(TypedDict):
    found: bool
    document_id: str
    document: KnowledgeDocument | None


class KnowledgeTopicsResult(TypedDict):
    topics: list[str]
    count: int


server = MCPServer(
    name="RentMate Rental Knowledge",
    version="1.0.0",
    description="Searches local, source-attributed rental knowledge documents.",
    instructions=(
        "Answer only from returned knowledge documents. Preserve source_name, source_url, "
        "and checked_date. If no document matches, state that no source was found; do not infer law."
    ),
    log_level="WARNING",
)


def _catalog() -> list[dict[str, str]]:
    if not CATALOG_PATH.is_file():
        raise FileNotFoundError(f"Knowledge catalog not found: {CATALOG_PATH}")
    parsed = yaml.safe_load(CATALOG_PATH.read_text(encoding="utf-8"))
    if not isinstance(parsed, dict) or not isinstance(parsed.get("documents"), list):
        raise ValueError("Knowledge catalog must contain a documents list")
    documents: list[dict[str, str]] = []
    seen: set[str] = set()
    for entry in parsed["documents"]:
        if not isinstance(entry, dict) or not all(
            isinstance(entry.get(field), str) for field in ("document_id", "file", "topic")
        ):
            raise ValueError("Each catalog entry requires string document_id, file, and topic")
        document_id = entry["document_id"]
        if document_id in seen:
            raise ValueError(f"Duplicate knowledge document ID: {document_id}")
        seen.add(document_id)
        documents.append(entry)
    return documents


def _load_document(document_id: str) -> KnowledgeDocument | None:
    entry = next((item for item in _catalog() if item["document_id"] == document_id), None)
    if entry is None:
        return None

    relative_path = Path(entry["file"])
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise ValueError(f"Unsafe knowledge document path for {document_id}")
    document_path = (KNOWLEDGE_ROOT / relative_path).resolve()
    documents_root = (KNOWLEDGE_ROOT / "documents").resolve()
    if documents_root not in document_path.parents or not document_path.is_file():
        raise FileNotFoundError(f"Knowledge document file missing for {document_id}")

    text = document_path.read_text(encoding="utf-8")
    if not text.startswith("---\n"):
        raise ValueError(f"Knowledge document has no YAML front matter: {document_id}")
    try:
        _, front_matter, _body = text.split("---", 2)
    except ValueError as exc:
        raise ValueError(f"Malformed YAML front matter: {document_id}") from exc

    data = yaml.safe_load(front_matter)
    if not isinstance(data, dict) or set(data) != REQUIRED_DOCUMENT_FIELDS:
        raise ValueError(f"Knowledge document fields do not match schema: {document_id}")
    if any(not isinstance(data[field], str) or not data[field].strip() for field in REQUIRED_DOCUMENT_FIELDS):
        raise ValueError(f"Knowledge document contains an empty or non-text field: {document_id}")
    if data["document_id"] != document_id or data["topic"] != entry["topic"]:
        raise ValueError(f"Catalog metadata does not match document {document_id}")
    return {field: data[field].strip() for field in REQUIRED_DOCUMENT_FIELDS}  # type: ignore[return-value]


def _all_documents() -> list[KnowledgeDocument]:
    documents = [_load_document(entry["document_id"]) for entry in _catalog()]
    return [document for document in documents if document is not None]


@server.tool(
    description="Search local rental knowledge by keyword and optional topic; results include full source metadata.",
    structured_output=True,
)
def search_knowledge(query: str, topic: str | None = None) -> SearchKnowledgeResult:
    normalized_query = query.strip().casefold() if isinstance(query, str) else ""
    if not normalized_query:
        return {"found": False, "query": "", "topic": topic, "results": []}
    if topic is not None and not isinstance(topic, str):
        raise ValueError("topic must be a string or null")

    results = search_documents(_all_documents(), query, topic)
    return {"found": bool(results), "query": query, "topic": topic, "results": results}


@server.tool(
    description="Return a complete knowledge document, including source and checked date.",
    structured_output=True,
)
def get_knowledge_document(document_id: str) -> GetKnowledgeDocumentResult:
    if not isinstance(document_id, str) or not document_id.strip():
        raise ValueError("document_id must be a non-empty string")
    document = _load_document(document_id)
    return {"found": document is not None, "document_id": document_id, "document": document}


@server.tool(
    description="List the available rental knowledge topics.",
    structured_output=True,
)
def list_knowledge_topics() -> KnowledgeTopicsResult:
    topics = sorted({entry["topic"] for entry in _catalog()})
    return {"topics": topics, "count": len(topics)}


@server.resource(
    "rentmate-knowledge://catalog",
    name="knowledge-catalog",
    title="RentMate Rental Knowledge Catalog",
    description="Available document IDs, topics, titles, and source metadata.",
    mime_type="application/json",
)
def knowledge_catalog_resource() -> str:
    import json

    entries = []
    for item in _catalog():
        document = _load_document(item["document_id"])
        if document is not None:
            entries.append({key: value for key, value in document.items() if key != "content"})
    return json.dumps({"documents": entries}, ensure_ascii=False, indent=2)


@server.resource(
    "rentmate-knowledge://documents/{document_id}",
    name="knowledge-document",
    title="RentMate Rental Knowledge Document",
    description="Read a complete document by its catalog ID.",
    mime_type="application/json",
)
def knowledge_document_resource(document_id: str) -> str:
    import json

    document = _load_document(document_id)
    if document is None:
        raise ValueError(f"Knowledge document not found: {document_id}")
    return json.dumps(document, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    logger.warning("Starting Rental Knowledge MCP Server from %s", KNOWLEDGE_ROOT)
    server.run(transport="stdio")
