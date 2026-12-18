"""Complete paged Rental Data list results with a bounded number of MCP reads."""

from __future__ import annotations

from typing import Any


MAX_AUTO_LISTINGS = 200


def _valid_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _page_summary(result: object) -> str:
    if not isinstance(result, dict) or not isinstance(result.get("listings"), list):
        return f"returned {type(result).__name__}"
    return (
        f"returned {len(result['listings'])} listing(s), "
        f"total={result.get('total')}, offset={result.get('offset')}"
    )


async def call_mcp_tool_with_listing_pages(
    client: Any,
    tool_name: str,
    arguments: dict[str, Any],
    *,
    listing_cache: dict[str, dict[str, Any]] | None = None,
) -> tuple[dict[str, Any] | Any, list[dict[str, Any]], list[str]]:
    """Call an MCP tool and automatically complete list_listings page zero.

    The aggregate result preserves the Rental Data fields and adds completion
    metadata so providers can avoid claiming an exhaustive result when the
    bounded fetch cannot retrieve the full dataset.
    """
    first_args = dict(arguments)
    cache_key = "rental_data.list_listings"
    if tool_name == "list_listings" and _valid_int(first_args.get("offset")) and first_args["offset"] > 0:
        first_args["offset"] = 0

    filter_keys = {
        "district", "rent_min", "rent_max", "has_ac", "has_washing_machine",
        "has_fridge", "has_internet", "has_parking", "pet_friendly", "sort_by",
        "sort_order",
    }
    has_listing_filters = any(
        key in first_args and first_args[key] not in (None, "asc")
        for key in filter_keys
    )

    if (
        tool_name == "list_listings"
        and not has_listing_filters
        and listing_cache
        and cache_key in listing_cache
    ):
        cached_result = listing_cache[cache_key]
        reuse_result = dict(cached_result)
        reuse_result.update({
            "reused_cached_listings": True,
            "complete": True,
            "message": "The complete listing set was returned in an earlier list_listings result; reuse that result.",
        })
        return reuse_result, [{
            "arguments": first_args,
            "status": "cached",
            "result_summary": (
                f"reused prior complete listing set: {len(cached_result['listings'])} "
                "listing(s); no new MCP read"
            ),
        }], []

    first_result = await client.call_tool(tool_name, first_args)
    call_records: list[dict[str, Any]] = [{
        "arguments": first_args,
        "status": "ok",
        "result_summary": _page_summary(first_result),
    }]
    warnings: list[str] = []

    if tool_name != "list_listings" or not isinstance(first_result, dict):
        return first_result, call_records, warnings

    rows = first_result.get("listings")
    total = first_result.get("total")
    limit = first_result.get("limit")
    offset = first_result.get("offset")
    if (
        not isinstance(rows, list)
        or not _valid_int(total)
        or not _valid_int(limit)
        or not _valid_int(offset)
    ):
        return first_result, call_records, warnings

    all_rows = list(rows)
    complete = offset == 0 and len(all_rows) >= total
    page_size = max(1, limit)

    while not complete and offset == 0 and len(all_rows) < total and len(all_rows) < MAX_AUTO_LISTINGS:
        next_offset = len(all_rows)
        next_limit = min(page_size, MAX_AUTO_LISTINGS - len(all_rows), total - len(all_rows))
        if next_limit <= 0:
            break
        page_args = dict(first_args)
        page_args.update({"limit": next_limit, "offset": next_offset})
        try:
            page = await client.call_tool(tool_name, page_args)
        except Exception as exc:
            call_records.append({
                "arguments": page_args,
                "status": "error",
                "result_summary": f"{type(exc).__name__}: page request failed",
            })
            warnings.append(
                f"Rental Data pagination failed at offset {next_offset} ({type(exc).__name__})."
            )
            break

        call_records.append({
            "arguments": page_args,
            "status": "ok",
            "result_summary": _page_summary(page),
        })
        if (
            not isinstance(page, dict)
            or not isinstance(page.get("listings"), list)
            or page.get("total") != total
            or page.get("offset") != next_offset
            or not page["listings"]
        ):
            warnings.append(
                f"Rental Data pagination returned inconsistent or empty data at offset {next_offset}."
            )
            break
        all_rows.extend(page["listings"])
        complete = len(all_rows) >= total

    unique_ids = [
        row.get("id") for row in all_rows
        if isinstance(row, dict) and row.get("id") is not None
    ]
    if len(unique_ids) != len(all_rows) or len(unique_ids) != len(set(unique_ids)):
        complete = False
        warnings.append("Rental Data pagination contained missing or duplicate listing IDs.")
    if len(all_rows) > total:
        complete = False
        warnings.append("Rental Data pagination returned more rows than its reported total.")
    complete = complete and len(all_rows) == total

    aggregate = dict(first_result)
    aggregate.update({
        "listings": all_rows,
        "total": total,
        "limit": len(all_rows),
        "offset": 0,
        "complete": complete,
        "loaded_count": len(all_rows),
    })
    if not complete:
        warnings.append(
            f"Rental Data result is incomplete: loaded {len(all_rows)} of {total} listings "
            f"(automatic cap {MAX_AUTO_LISTINGS})."
        )
    elif listing_cache is not None and not has_listing_filters:
        listing_cache[cache_key] = aggregate
    return aggregate, call_records, list(dict.fromkeys(warnings))
