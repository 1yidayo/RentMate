"""Compact complete listing results for answer generation without losing evidence."""

from __future__ import annotations

import re
from typing import Any


MAX_DISPLAY_LISTINGS = 10
_RENT_LIMIT_RE = re.compile(
    r"(?:月租|租金)?\s*([0-9][0-9,]*)\s*(?:元)?\s*(以下|以內|以内|不超過|低於|小於)"
)
_UNSUPPORTED_FILTER_TERMS = (
    "套房", "雅房", "坪", "房間數", "衛浴", "樓層",
)
_BOOLEAN_FILTER_TERMS = {
    "has_ac": ("冷氣", "冷房", "空調"),
    "has_washing_machine": ("洗衣機",),
    "has_fridge": ("冰箱", "電冰箱"),
    "has_internet": ("網路", "網際網路"),
    "has_parking": ("車位", "停車位"),
    "pet_friendly": ("寵物",),
}
_POSITIVE_CUES = ("有", "附", "含", "提供", "配備", "允許", "可養", "友善")
_NEGATIVE_CUES = ("沒有", "無", "不提供", "不附", "不含", "禁止", "不可", "不允許")


def _parse_boolean_filters(question: str) -> tuple[dict[str, bool], list[str]]:
    parsed: dict[str, bool] = {}
    unresolved: list[str] = []
    for field, terms in _BOOLEAN_FILTER_TERMS.items():
        if not any(term in question for term in terms):
            continue
        states: set[bool] = set()
        for term in terms:
            term_negative = False
            term_positive = False
            for cue in _NEGATIVE_CUES:
                if re.search(re.escape(cue) + r".{0,3}" + re.escape(term), question):
                    term_negative = True
                if re.search(re.escape(term) + r".{0,3}" + re.escape(cue), question):
                    term_negative = True
            for cue in _POSITIVE_CUES:
                if re.search(re.escape(cue) + r".{0,3}" + re.escape(term), question):
                    term_positive = True
                if re.search(re.escape(term) + r".{0,3}" + re.escape(cue), question):
                    term_positive = True
            if term_negative:
                states.add(False)
            elif term_positive:
                states.add(True)
        if len(states) == 1:
            parsed[field] = states.pop()
        else:
            unresolved.append(field)
    return parsed, unresolved


def prepare_listing_answer_context(
    question: str,
    result: dict[str, Any],
    *,
    display_limit: int = MAX_DISPLAY_LISTINGS,
) -> dict[str, Any]:
    """Filter a complete list in Python and cap model-facing rows.

    The original complete result must still be retained as verifier evidence by
    the caller. This compact object is only the function_call_output sent back
    to the model.
    """
    rows = result.get("listings")
    if not isinstance(rows, list):
        return result
    if isinstance(display_limit, bool) or not isinstance(display_limit, int) or display_limit < 1:
        raise ValueError("display_limit must be a positive integer")

    known_districts = sorted(
        {
            str(row.get("district"))
            for row in rows
            if isinstance(row, dict) and isinstance(row.get("district"), str) and row["district"]
        },
        key=len,
        reverse=True,
    )
    district = next((item for item in known_districts if item in question), None)
    rent_match = _RENT_LIMIT_RE.search(question)
    rent_limit = int(rent_match.group(1).replace(",", "")) if rent_match else None
    rent_operator = rent_match.group(2) if rent_match else None
    boolean_filters, unresolved_boolean_filters = _parse_boolean_filters(question)
    unresolved_filters = [term for term in _UNSUPPORTED_FILTER_TERMS if term in question]
    unresolved_filters.extend(unresolved_boolean_filters)
    if any(term in question for term in ("月租", "租金")) and rent_match is None:
        unresolved_filters.append("租金條件")
    if re.search(r"[\u4e00-\u9fff]{2,5}區", question) and district is None:
        unresolved_filters.append("行政區")
    unresolved_filters = list(dict.fromkeys(unresolved_filters))

    matches: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        if district and district not in " ".join(
            str(row.get(field) or "") for field in ("district", "location", "title")
        ):
            continue
        if rent_limit is not None:
            rent = row.get("rent")
            if isinstance(rent, bool) or not isinstance(rent, (int, float)):
                continue
            if rent_operator in {"低於", "小於"} and rent >= rent_limit:
                continue
            if rent_operator not in {"低於", "小於"} and rent > rent_limit:
                continue
        if any(row.get(field) is not expected for field, expected in boolean_filters.items()):
            continue
        matches.append(row)

    prepared = dict(result)
    prepared.update({
        "listings": matches[:display_limit],
        "matching_total": len(matches) if not unresolved_filters else None,
        "candidate_count": len(matches),
        "matching_ids": [row.get("id") for row in matches if row.get("id") is not None],
        "displayed_ids": [row.get("id") for row in matches[:display_limit] if row.get("id") is not None],
        "displayed_count": min(len(matches), display_limit),
        "display_limit": display_limit,
        "partial_display": len(matches) > display_limit,
        "filter": {
            "district": district,
            "rent_limit": rent_limit,
            "rent_operator": rent_operator,
            "boolean_filters": boolean_filters,
        },
        "filter_complete": not unresolved_filters,
        "unresolved_filters": unresolved_filters,
    })
    return prepared
