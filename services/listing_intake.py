"""Prepare human-reviewable listing previews and save only after confirmation."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from services.verification import ExtractionVerificationAgent
from utils.listing_schema import CONFIDENCE_FIELDS, CONFIDENCE_LEVELS, LISTING_FIELDS, validate_listing


OPENAI_EXTRACTION_MODEL = "gpt-6-luna"


def is_retryable_extraction_error(exc: BaseException) -> bool:
    """Only transient provider/network errors qualify for Gemini fallback."""
    status = getattr(exc, "status_code", getattr(exc, "code", None))
    if isinstance(status, str) and status.isdigit():
        status = int(status)
    if status in {429, 500, 502, 503, 504}:
        return True
    if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
        return True
    return type(exc).__name__ in {
        "APIConnectionError", "APITimeoutError", "Timeout", "ConnectError"
    }


def _listing_response_schema() -> dict[str, Any]:
    """Strict Responses API JSON schema matching the shared listing schema."""
    string_or_null = {"type": ["string", "null"]}
    integer_or_null = {"type": ["integer", "null"]}
    properties: dict[str, Any] = {}
    for field in LISTING_FIELDS:
        if field == "confidence":
            properties[field] = {
                "anyOf": [
                    {"type": "null"},
                    {
                        "type": "object",
                        "properties": {
                            name: {"type": "string", "enum": sorted(CONFIDENCE_LEVELS)}
                            for name in sorted(CONFIDENCE_FIELDS)
                        },
                        "required": sorted(CONFIDENCE_FIELDS),
                        "additionalProperties": False,
                    },
                ]
            }
        elif field in {"rent", "bedrooms", "bathrooms"}:
            properties[field] = integer_or_null
        elif field == "size_ping":
            properties[field] = {"type": ["number", "null"]}
        elif field in {"has_ac", "has_washing_machine", "has_fridge", "has_internet", "has_parking", "pet_friendly"}:
            properties[field] = {"type": ["boolean", "null"]}
        else:
            properties[field] = string_or_null
    return {
        "type": "object",
        "properties": properties,
        "required": sorted(LISTING_FIELDS),
        "additionalProperties": False,
    }


def _openai_extract_listing(raw_text: str, client_factory: Callable[[], Any] | None = None) -> dict[str, Any]:
    """Extract one listing through OpenAI Responses API; never logs prompt/content."""
    if client_factory is None:
        from openai import OpenAI

        client_factory = lambda: OpenAI(max_retries=0, timeout=30.0)
    client = client_factory()
    try:
        response = client.responses.create(
            model=OPENAI_EXTRACTION_MODEL,
            input=(
                "Extract only explicit facts from this rental listing. Return null for unknown values. "
                "Keep equipment and pet fields (has_ac, has_washing_machine, has_fridge, has_internet, has_parking, pet_friendly) "
                "strictly tri-state (true, false, null); never infer missing equipment or infer pet_friendly from tenant rules such as 可接受學生入住. "
                "For district, extract an explicitly stated administrative district (e.g., 中山區). "
                "For location, extract any explicitly stated road, section, alley, or landmark phrase (e.g., 民權東路二段附近) "
                "even without a house number, without adding unmentioned city or district names. "
                "For notes, preserve all explicit rental facts lacking dedicated schema fields (such as 電視, furniture, "
                "lighting, nearby amenities/transit, tenant eligibility, and shared bathroom details) as exact verbatim "
                "source clauses joined by ；; do not add labels (e.g., 家具：), paraphrase, or omit words, and keep null if none exist. "
                "Example valid notes: 附床、衣櫃及書桌；採光不錯；附近有超商及公車站；可接受學生入住；公共衛浴與其他房客共用. "
                "Example invalid notes (do not do this): 床、衣櫃、書桌；採光良好；附近生活機能方便；共用公共衛浴. "
                "If the source mentions 電視, notes must preserve the exact source phrase 電視 and must not be null. Do not add fields.\n\n"
                + raw_text[:5000]
            ),
            text={
                "format": {
                    "type": "json_schema",
                    "name": "rental_listing",
                    "strict": True,
                    "schema": _listing_response_schema(),
                }
            },
            reasoning={"effort": "low"},
            max_output_tokens=900,
        )
        raw = getattr(response, "output_text", None)
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError("OpenAI returned no structured listing data.")
        parsed = json.loads(raw)
        return validate_listing(parsed)
    finally:
        close = getattr(client, "close", None)
        if callable(close):
            close()


def extract_listing_with_fallback(
    raw_text: str,
    *,
    openai_extractor: Callable[[str], dict[str, Any]] | None = None,
    gemini_extractor: Callable[[str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """OpenAI-first extraction with narrowly classified Gemini fallback."""
    primary = openai_extractor or _openai_extract_listing
    try:
        return validate_listing(primary(raw_text))
    except Exception as exc:
        if not is_retryable_extraction_error(exc):
            raise
        if gemini_extractor is None:
            from utils.llm import extract_listing as gemini_extractor
        try:
            return validate_listing(gemini_extractor(raw_text))
        except Exception as fallback_exc:
            raise ListingIntakeError("extraction", fallback_exc) from fallback_exc


class UserConfirmationRequired(RuntimeError):
    """Raised when code attempts to save a preview without explicit consent."""


class ListingIntakeError(RuntimeError):
    """Sanitized intake failure metadata for logs and friendly UI errors."""

    def __init__(self, stage: str, cause: Exception) -> None:
        self.stage = stage
        self.cause_type = type(cause).__name__
        super().__init__(f"Listing intake failed during {stage} ({self.cause_type}).")


def generate_listing_title(listing: dict[str, Any]) -> str:
    """Keep an existing title or compose one from already verified fields."""
    current = listing.get("title")
    if isinstance(current, str) and current.strip():
        return current.strip()

    district = listing.get("district")
    location = listing.get("location")
    district = district.strip() if isinstance(district, str) else ""
    location = location.strip() if isinstance(location, str) else ""

    place = location or district
    if district and location:
        location_folded = location.casefold()
        district_folded = district.casefold()
        if district_folded in location_folded:
            index = location_folded.find(district_folded)
            tail = location[index + len(district):].strip(" \t,，、。-－")
            place = district + tail
        else:
            place = f"{district}{location}"

    building_type = listing.get("building_type")
    building_type = building_type.strip() if isinstance(building_type, str) else ""
    parts = [part for part in (place, building_type) if part]
    return "｜".join(parts) if parts else "未命名房源"


def prepare_listing_preview(
    raw_text: str,
    source_url: str = "",
    *,
    extractor: Callable[[str], dict[str, Any]] | None = None,
    openai_extractor: Callable[[str], dict[str, Any]] | None = None,
    gemini_extractor: Callable[[str], dict[str, Any]] | None = None,
    verifier: ExtractionVerificationAgent | None = None,
) -> dict[str, Any]:
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("房源原文不可為空。")
    try:
        if extractor is not None:
            # Explicit extractor remains available for deterministic offline tests.
            candidate = extractor(raw_text)
        else:
            candidate = extract_listing_with_fallback(
                raw_text,
                openai_extractor=openai_extractor,
                gemini_extractor=gemini_extractor,
            )
    except Exception as exc:
        if isinstance(exc, ListingIntakeError):
            raise
        raise ListingIntakeError("extraction", exc) from exc
    if not isinstance(candidate, dict):
        raise ListingIntakeError("extraction", TypeError("Extractor must return an object."))
    candidate = dict(candidate)
    candidate["raw_text"] = raw_text
    candidate["source_url"] = source_url.strip() if isinstance(source_url, str) else ""
    try:
        result = (verifier or ExtractionVerificationAgent()).verify(raw_text, candidate)
    except Exception as exc:
        raise ListingIntakeError("verification", exc) from exc
    if result["status"] != "rejected":
        result["listing"]["title"] = generate_listing_title(result["listing"])
    return {
        "status": result["status"],
        "listing": result["listing"],
        "evidence": result["evidence"],
        "warnings": result["warnings"],
    }


def insert_confirmed_listing(preview: dict[str, Any], *, confirmed: bool = False) -> int:
    """Call the existing insert function only after an explicit UI confirmation."""
    if confirmed is not True:
        raise UserConfirmationRequired("新增房源前必須取得使用者明確確認。")
    if not isinstance(preview, dict) or preview.get("status") == "rejected":
        raise ValueError("Schema 驗證失敗的候選資料不可儲存。")
    from utils.db import insert_listing

    return insert_listing(preview["listing"])
