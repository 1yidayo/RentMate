"""Shared validation and presentation helpers for rental listings."""

from __future__ import annotations

import math
from numbers import Real


BOOLEAN_FIELDS = (
    "has_ac",
    "has_washing_machine",
    "has_fridge",
    "has_internet",
    "has_parking",
    "pet_friendly",
)

TEXT_FIELDS = (
    "title",
    "location",
    "district",
    "floor",
    "building_type",
    "gender_restriction",
    "deposit",
    "utilities",
    "near_mrt",
    "near_school",
    "contact",
    "notes",
    "raw_text",
    "source_url",
)

LISTING_FIELDS = frozenset(
    TEXT_FIELDS
    + (
        "rent",
        "size_ping",
        "bedrooms",
        "bathrooms",
        *BOOLEAN_FIELDS,
        "confidence",
    )
)

CONFIDENCE_FIELDS = frozenset(
    field for field in LISTING_FIELDS if field not in {"confidence", "raw_text", "source_url"}
)
CONFIDENCE_LEVELS = frozenset({"high", "medium", "low", "not_mentioned"})

EQUIPMENT_LABELS = {
    "has_ac": "冷氣",
    "has_washing_machine": "洗衣機",
    "has_fridge": "冰箱",
    "has_internet": "網路",
    "has_parking": "停車",
    "pet_friendly": "寵物",
}


class ListingValidationError(ValueError):
    """Raised when a listing does not match the shared schema."""


def validate_listing(data: object) -> dict:
    """Validate and normalize a listing without inferring or coercing values.

    Missing nullable fields become ``None``. Unknown fields and invalid values
    are rejected with a field-specific error.
    """
    if not isinstance(data, dict):
        raise ListingValidationError("房源資料必須是 JSON 物件。")

    unknown = set(data) - LISTING_FIELDS
    if unknown:
        names = ", ".join(sorted(str(name) for name in unknown))
        raise ListingValidationError(f"包含未定義欄位：{names}。")

    listing = {field: data.get(field) for field in LISTING_FIELDS}

    for field in TEXT_FIELDS:
        value = listing[field]
        if value is not None and not isinstance(value, str):
            raise ListingValidationError(f"{field} 必須是字串或 null。")

    rent = listing["rent"]
    if rent is not None and (isinstance(rent, bool) or not isinstance(rent, int) or rent <= 0):
        raise ListingValidationError("rent 必須是正整數或 null。")

    size_ping = listing["size_ping"]
    if size_ping is not None:
        if isinstance(size_ping, bool) or not isinstance(size_ping, Real):
            raise ListingValidationError("size_ping 必須是正數或 null。")
        if not math.isfinite(size_ping) or size_ping <= 0:
            raise ListingValidationError("size_ping 必須是有限的正數或 null。")

    for field in ("bedrooms", "bathrooms"):
        value = listing[field]
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value < 0
        ):
            raise ListingValidationError(f"{field} 必須是非負整數或 null。")

    for field in BOOLEAN_FIELDS:
        value = listing[field]
        if value is not None and not isinstance(value, bool):
            raise ListingValidationError(f"{field} 只能是 true、false 或 null。")

    confidence = listing["confidence"]
    if confidence is not None:
        if not isinstance(confidence, dict):
            raise ListingValidationError("confidence 必須是欄位名稱對信心等級的物件或 null。")
        unknown_confidence = set(confidence) - CONFIDENCE_FIELDS
        if unknown_confidence:
            names = ", ".join(sorted(str(name) for name in unknown_confidence))
            raise ListingValidationError(f"confidence 包含未定義欄位：{names}。")
        for field, level in confidence.items():
            if not isinstance(level, str) or level not in CONFIDENCE_LEVELS:
                allowed = ", ".join(sorted(CONFIDENCE_LEVELS))
                raise ListingValidationError(
                    f"confidence.{field} 必須是以下值之一：{allowed}。"
                )

    return listing


def equipment_display(value: object) -> str:
    """Format a tri-state equipment value, including SQLite's 0/1 values."""
    if value is None:
        return "未提及"
    if value is True or value == 1:
        return "有"
    if value is False or value == 0:
        return "沒有"
    return "未提及"


def comparison_context(listing: dict) -> dict:
    """Return fields for LLM comparison without collapsing unknown booleans."""
    fields = (
        "id",
        "title",
        "rent",
        "size_ping",
        "location",
        "district",
        "bedrooms",
        "bathrooms",
        "deposit",
        "utilities",
        "near_mrt",
        "near_school",
        "notes",
        *BOOLEAN_FIELDS,
    )
    return {field: listing.get(field) for field in fields}
