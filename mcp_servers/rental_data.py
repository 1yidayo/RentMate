"""Read-only Rental Data MCP Server backed by the existing RentMate database."""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

from typing_extensions import TypedDict

from mcp.server import MCPServer

from utils import db
from utils.listing_schema import (
    BOOLEAN_FIELDS,
    CONFIDENCE_FIELDS,
    CONFIDENCE_LEVELS,
    LISTING_FIELDS,
    TEXT_FIELDS,
)


logger = logging.getLogger("rentmate.mcp.rental_data")
logging.basicConfig(stream=sys.stderr, level=logging.WARNING)

SCHEMA_URI = "rentmate://schema/listing"
SUMMARY_URI = "rentmate://listings/summary"
DEFAULT_LIMIT = 50
MAX_LIMIT = 200

# These are the only listing values sent through MCP. Raw posts, source URLs,
# notes, confidence details, and contact information remain in the database.
PUBLIC_LISTING_FIELDS = (
    "id",
    "title",
    "rent",
    "size_ping",
    "location",
    "district",
    "floor",
    "building_type",
    "bedrooms",
    "bathrooms",
    *BOOLEAN_FIELDS,
    "gender_restriction",
    "deposit",
    "utilities",
    "near_mrt",
    "near_school",
)


class PublicListing(TypedDict):
    id: int
    title: str | None
    rent: int | None
    size_ping: int | float | None
    location: str | None
    district: str | None
    floor: str | None
    building_type: str | None
    bedrooms: int | None
    bathrooms: int | None
    has_ac: bool | None
    has_washing_machine: bool | None
    has_fridge: bool | None
    has_internet: bool | None
    has_parking: bool | None
    pet_friendly: bool | None
    gender_restriction: str | None
    deposit: str | None
    utilities: str | None
    near_mrt: str | None
    near_school: str | None


class ListListingsResult(TypedDict):
    listings: list[PublicListing]
    total: int
    limit: int
    offset: int
    complete: bool


class GetListingResult(TypedDict):
    found: bool
    requested_id: int
    listing: PublicListing | None


server = MCPServer(
    name="RentMate Rental Data",
    version="1.0.0",
    description="Read-only access to RentMate rental listings.",
    instructions=(
        "Use these tools to read saved rental listings. Equipment values use three states: "
        "true means explicitly present, false means explicitly absent, and null means unknown. "
        "Contact details and raw source text are intentionally excluded."
    ),
    log_level="WARNING",
)


def _ensure_database_exists() -> None:
    """Prevent sqlite3.connect in the shared read functions creating a new DB."""
    # Explicit test-only override lets integration tests use an isolated DB.
    # Normal launches continue using the absolute path from utils.db unchanged.
    test_database_path = os.environ.get("RENTMATE_MCP_TEST_DB_PATH")
    if test_database_path:
        db.DB_PATH = Path(test_database_path).resolve()
    database_path = Path(db.DB_PATH)
    if not database_path.is_file():
        raise FileNotFoundError(f"RentMate database does not exist: {database_path}")


def _equipment_state(value: object, field: str) -> bool | None:
    if value is None:
        return None
    if value == 1 or value is True:
        return True
    if value == 0 or value is False:
        return False
    raise ValueError(f"Unexpected stored value for {field}: {value!r}")


def _public_listing(row: dict[str, Any]) -> PublicListing:
    listing: dict[str, Any] = {field: row.get(field) for field in PUBLIC_LISTING_FIELDS}
    for field in BOOLEAN_FIELDS:
        listing[field] = _equipment_state(row.get(field), field)
    return listing  # type: ignore[return-value]


def _nullable_type(type_name: str) -> dict[str, Any]:
    return {"type": [type_name, "null"]}


def _listing_json_schema() -> dict[str, Any]:
    properties: dict[str, Any] = {}
    for field in sorted(LISTING_FIELDS):
        if field in BOOLEAN_FIELDS:
            properties[field] = {
                "description": "true=明確有、false=明確沒有、null=未提及或不確定",
                "type": ["boolean", "null"],
            }
        elif field in TEXT_FIELDS:
            properties[field] = _nullable_type("string")
        elif field == "rent":
            properties[field] = {"exclusiveMinimum": 0, "type": ["integer", "null"]}
        elif field == "size_ping":
            properties[field] = {"exclusiveMinimum": 0, "type": ["number", "null"]}
        elif field in ("bedrooms", "bathrooms"):
            properties[field] = {"minimum": 0, "type": ["integer", "null"]}
        elif field == "confidence":
            properties[field] = {
                "type": ["object", "null"],
                "properties": {
                    name: {"enum": sorted(CONFIDENCE_LEVELS), "type": "string"}
                    for name in sorted(CONFIDENCE_FIELDS)
                },
                "additionalProperties": False,
            }

    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "RentMate Listing",
        "type": "object",
        "properties": properties,
        "additionalProperties": False,
    }


@server.tool(
    description=(
        "Read rental listings with optional district, rent, equipment filters and rent sorting. "
        "Contact details and raw source text are excluded."
    ),
    structured_output=True,
)
def list_listings(
    limit: int = DEFAULT_LIMIT,
    offset: int = 0,
    district: str | None = None,
    rent_min: int | None = None,
    rent_max: int | None = None,
    has_ac: bool | None = None,
    has_washing_machine: bool | None = None,
    has_fridge: bool | None = None,
    has_internet: bool | None = None,
    has_parking: bool | None = None,
    pet_friendly: bool | None = None,
    sort_by: str | None = None,
    sort_order: str = "asc",
) -> ListListingsResult:
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_LIMIT:
        raise ValueError(f"limit must be an integer from 1 to {MAX_LIMIT}")
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise ValueError("offset must be a non-negative integer")
    if rent_min is not None and (isinstance(rent_min, bool) or not isinstance(rent_min, int) or rent_min < 0):
        raise ValueError("rent_min must be a non-negative integer or null")
    if rent_max is not None and (isinstance(rent_max, bool) or not isinstance(rent_max, int) or rent_max < 0):
        raise ValueError("rent_max must be a non-negative integer or null")
    if rent_min is not None and rent_max is not None and rent_min > rent_max:
        raise ValueError("rent_min cannot exceed rent_max")
    if district is not None and (not isinstance(district, str) or not district.strip()):
        raise ValueError("district must be a non-empty string or null")
    if sort_by not in (None, "rent"):
        raise ValueError("sort_by must be 'rent' or null")
    if sort_order not in ("asc", "desc"):
        raise ValueError("sort_order must be 'asc' or 'desc'")

    _ensure_database_exists()
    rows = [_public_listing(row) for row in db.get_all_listings()]
    filters = {
        "has_ac": has_ac,
        "has_washing_machine": has_washing_machine,
        "has_fridge": has_fridge,
        "has_internet": has_internet,
        "has_parking": has_parking,
        "pet_friendly": pet_friendly,
    }
    filtered: list[PublicListing] = []
    district_value = district.strip() if isinstance(district, str) else None
    for row in rows:
        if district_value and district_value not in " ".join(
            str(row.get(field) or "") for field in ("district", "location", "title")
        ):
            continue
        rent = row.get("rent")
        if rent_min is not None and (not isinstance(rent, int) or isinstance(rent, bool) or rent < rent_min):
            continue
        if rent_max is not None and (not isinstance(rent, int) or isinstance(rent, bool) or rent > rent_max):
            continue
        if any(expected is not None and row.get(field) is not expected for field, expected in filters.items()):
            continue
        filtered.append(row)

    if sort_by == "rent":
        with_rent = [
            row for row in filtered
            if isinstance(row.get("rent"), int) and not isinstance(row.get("rent"), bool)
        ]
        without_rent = [row for row in filtered if row not in with_rent]
        with_rent.sort(key=lambda row: row["rent"], reverse=sort_order == "desc")
        filtered = with_rent + without_rent

    total = len(filtered)
    page = filtered[offset : offset + limit]
    return {
        "listings": page,
        "total": total,
        "limit": limit,
        "offset": offset,
        "complete": offset + len(page) >= total,
    }


@server.tool(
    description="Read one rental listing by ID. Contact details and raw source text are excluded.",
    structured_output=True,
)
def get_listing(listing_id: int) -> GetListingResult:
    if isinstance(listing_id, bool) or not isinstance(listing_id, int):
        raise ValueError("listing_id must be an integer")

    _ensure_database_exists()
    row = db.get_listing_by_id(listing_id)
    return {
        "found": row is not None,
        "requested_id": listing_id,
        "listing": _public_listing(row) if row is not None else None,
    }


@server.resource(
    SCHEMA_URI,
    name="listing-schema",
    title="RentMate Listing Schema",
    description="The shared RentMate listing fields, value types, and tri-state equipment rules.",
    mime_type="application/json",
)
def listing_schema_resource() -> str:
    return json.dumps(_listing_json_schema(), ensure_ascii=False, indent=2)


@server.resource(
    SUMMARY_URI,
    name="listings-summary",
    title="RentMate Listings Summary",
    description="Aggregate counts and rent range without listing text or personal contact data.",
    mime_type="application/json",
)
def listings_summary_resource() -> str:
    _ensure_database_exists()
    rows = [_public_listing(row) for row in db.get_all_listings()]
    rents = [row["rent"] for row in rows if row["rent"] is not None]
    equipment_counts = {
        field: {
            "yes": sum(row[field] is True for row in rows),
            "no": sum(row[field] is False for row in rows),
            "unknown": sum(row[field] is None for row in rows),
        }
        for field in BOOLEAN_FIELDS
    }
    summary = {
        "total_listings": len(rows),
        "listings_with_rent": len(rents),
        "minimum_rent": min(rents) if rents else None,
        "maximum_rent": max(rents) if rents else None,
        "equipment_counts": equipment_counts,
    }
    return json.dumps(summary, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    server_database_path = os.environ.get("RENTMATE_MCP_TEST_DB_PATH") or db.DB_PATH
    logger.warning("Starting read-only Rental Data MCP Server using %s", server_database_path)
    server.run(transport="stdio")
