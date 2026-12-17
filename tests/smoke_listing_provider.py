"""Offline OpenAI-first listing extraction tests; no API or DB writes."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory

from services.listing_intake import (
    ListingIntakeError,
    _openai_extract_listing,
    prepare_listing_preview,
)
from utils.db import DB_PATH


SOURCE = "月租 12,000 元，有洗衣機、附網路，不提供車位，不可養寵物。"


def valid_listing(_text: str) -> dict:
    return {
        "rent": 12000,
        "has_washing_machine": True,
        "has_internet": True,
        "has_parking": False,
        "pet_friendly": False,
        "notes": "月租 12,000 元",
    }


class ProviderError(Exception):
    def __init__(self, status: int) -> None:
        self.status_code = status
        super().__init__(f"simulated {status}")


class FakeOpenAIClient:
    def __init__(self) -> None:
        import json

        self.closed = False
        self.request = None
        self.responses = self
        self.output = json.dumps(valid_listing(SOURCE), ensure_ascii=False)

    def create(self, **kwargs):
        self.request = kwargs
        return type("Response", (), {"output_text": self.output})()

    def close(self) -> None:
        self.closed = True


def read_only_db_snapshot(path: Path) -> tuple[int, int, int]:
    stat = path.stat()
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        rows = int(conn.execute("SELECT COUNT(*) FROM listings").fetchone()[0])
    finally:
        conn.close()
    return rows, stat.st_size, stat.st_mtime_ns


def main() -> None:
    formal_path = Path(DB_PATH).resolve()
    before = read_only_db_snapshot(formal_path)

    # Exercise the concrete Responses adapter without network access.
    fake_client = FakeOpenAIClient()
    adapted = _openai_extract_listing(SOURCE, client_factory=lambda: fake_client)
    assert adapted["rent"] == 12000
    assert fake_client.request["model"] == "gpt-6-luna"
    assert fake_client.request["text"]["format"]["type"] == "json_schema"
    assert fake_client.request["text"]["format"]["schema"]["additionalProperties"] is False
    assert fake_client.closed
    print("PASS OpenAI Responses adapter: structured schema request, parsed result, client closed")

    # OpenAI success uses Schema and Extraction Verification; Gemini is untouched.
    gemini_calls: list[str] = []
    result = prepare_listing_preview(
        SOURCE,
        openai_extractor=valid_listing,
        gemini_extractor=lambda text: gemini_calls.append(text),
    )
    assert not gemini_calls
    assert result["status"] == "verified", result["warnings"]
    assert result["listing"]["has_washing_machine"] is True
    assert result["listing"]["has_internet"] is True
    assert result["listing"]["has_parking"] is False
    assert result["listing"]["pet_friendly"] is False
    assert result["listing"]["source_url"] == ""
    print("PASS OpenAI success: no Gemini, schema + extraction verification, tri-state retained")

    for status in (429, 503):
        fallback_calls: list[str] = []

        def openai_failure(_text: str, status: int = status) -> dict:
            raise ProviderError(status)

        def gemini_success(text: str) -> dict:
            fallback_calls.append(text)
            return valid_listing(text)

        result = prepare_listing_preview(
            SOURCE,
            openai_extractor=openai_failure,
            gemini_extractor=gemini_success,
        )
        assert fallback_calls == [SOURCE]
        assert result["status"] == "verified", result["warnings"]
        print(f"PASS OpenAI {status}: Gemini fallback and verification succeeded")

    for status in (400, 401, 403):
        fallback_calls: list[str] = []

        def openai_failure(_text: str, status: int = status) -> dict:
            raise ProviderError(status)

        try:
            prepare_listing_preview(
                SOURCE,
                openai_extractor=openai_failure,
                gemini_extractor=lambda text: fallback_calls.append(text),
            )
        except ListingIntakeError as exc:
            assert exc.stage == "extraction"
        else:
            raise AssertionError(f"OpenAI {status} unexpectedly succeeded")
        assert not fallback_calls
        print(f"PASS OpenAI {status}: no Gemini fallback")

    calls: list[str] = []

    def primary_failure(text: str) -> dict:
        calls.append("openai")
        raise ProviderError(503)

    def fallback_failure(text: str) -> dict:
        calls.append("gemini")
        raise TimeoutError("simulated timeout")

    try:
        prepare_listing_preview(
            SOURCE,
            openai_extractor=primary_failure,
            gemini_extractor=fallback_failure,
        )
    except ListingIntakeError as exc:
        assert exc.stage == "extraction"
        assert exc.cause_type == "TimeoutError"
    else:
        raise AssertionError("both-provider failure was not returned as an intake error")
    assert calls == ["openai", "gemini"]
    print("PASS both providers fail: sanitized extraction-stage error returned")

    def unknown_field(_text: str) -> dict:
        candidate = valid_listing(SOURCE)
        candidate["has_tv"] = True
        return candidate

    try:
        prepare_listing_preview(SOURCE, openai_extractor=unknown_field, gemini_extractor=lambda _: (_ for _ in ()).throw(AssertionError("must not fallback")))
    except ListingIntakeError:
        pass
    else:
        raise AssertionError("unknown field was accepted")
    print("PASS unknown schema field rejected without fallback")

    after = read_only_db_snapshot(formal_path)
    assert before == after, (before, after)
    print(f"PASS formal DB read-only snapshot unchanged: rows={before[0]}, size={before[1]}")


if __name__ == "__main__":
    main()
