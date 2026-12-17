"""Small deterministic keyword matching for local rental knowledge documents."""

from __future__ import annotations

from typing import Any


def search_documents(
    documents: list[dict[str, Any]], query: str, topic: str | None = None
) -> list[dict[str, Any]]:
    """Match any whitespace-delimited query term against document text/metadata.

    MCP clients commonly submit several keywords in one query. Requiring the
    whole query string to be a literal substring caused all such searches to
    miss otherwise relevant documents.
    """
    terms = list(dict.fromkeys(part.casefold() for part in query.split() if part.strip()))
    if not terms:
        return []
    matches: list[tuple[int, str, dict[str, Any]]] = []
    for document in documents:
        if topic and document.get("topic") != topic:
            continue
        searchable = "\n".join(
            str(document.get(field) or "") for field in ("title", "topic", "content")
        ).casefold()
        score = sum(searchable.count(term) for term in terms if term in searchable)
        if score:
            matches.append((score, str(document.get("document_id") or ""), document))
    matches.sort(key=lambda item: (-item[0], item[1]))
    return [document for _, _, document in matches]
