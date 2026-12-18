"""Compact complete listing results for answer generation without losing evidence."""

from __future__ import annotations

import re
from typing import Any


MAX_DISPLAY_LISTINGS = 10
_RENT_LIMIT_PATTERNS = (
    re.compile(r"(?:月租|租金)?\s*([0-9][0-9,]*)\s*(?:元)?\s*(以下|以內|以内|不超過|低於|小於)"),
    re.compile(r"(?:月租|租金)?\s*(低於|小於|不超過)\s*([0-9][0-9,]*)\s*(?:元)?"),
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
_CHINESE_NUMBERS = {
    "一": 1,
    "二": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
    "十": 10,
}


def _ranking_request(question: str) -> tuple[str | None, int | None]:
    direction = "asc" if "最低" in question else "desc" if "最高" in question else None
    if direction is None:
        return None, None

    count_match = re.search(r"(?:哪|列出|找出)?([0-9一二三四五六七八九十]{1,2})\s*間", question)
    count = None
    if count_match:
        value = count_match.group(1)
        if value.isdigit():
            count = int(value)
        elif value in _CHINESE_NUMBERS:
            count = _CHINESE_NUMBERS[value]
    if count is None:
        reverse_count_match = re.search(r"[0-9一二三四五六七八九十]{1,2}\s*間.*(?:最低|最高)", question)
        if reverse_count_match:
            value = re.search(r"[0-9一二三四五六七八九十]{1,2}", reverse_count_match.group(0)).group(0)
            if value.isdigit():
                count = int(value)
            elif value in _CHINESE_NUMBERS:
                count = _CHINESE_NUMBERS[value]
    if count is not None:
        count = max(1, min(count, MAX_DISPLAY_LISTINGS))
    return direction, count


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
    rent_match = None
    rent_limit = None
    rent_operator = None
    for pattern in _RENT_LIMIT_PATTERNS:
        rent_match = pattern.search(question)
        if rent_match:
            if pattern is _RENT_LIMIT_PATTERNS[0]:
                rent_limit = int(rent_match.group(1).replace(",", ""))
                rent_operator = rent_match.group(2)
            else:
                rent_operator = rent_match.group(1)
                rent_limit = int(rent_match.group(2).replace(",", ""))
            break
    ranking_direction, ranking_count = _ranking_request(question)
    boolean_filters, unresolved_boolean_filters = _parse_boolean_filters(question)
    unresolved_filters = [term for term in _UNSUPPORTED_FILTER_TERMS if term in question]
    unresolved_filters.extend(unresolved_boolean_filters)
    if (
        rent_match is None
        and ranking_direction is None
        and any(term in question for term in ("以下", "以內", "以内", "不超過", "低於", "小於"))
        and any(term in question for term in ("月租", "租金"))
    ):
        unresolved_filters.append("租金條件")
    if (
        re.search(r"[\u4e00-\u9fff]{2,5}區", question)
        and district is None
        and "指定行政區" in question
    ):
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

    if ranking_direction is not None:
        with_rent = [
            row for row in matches
            if isinstance(row.get("rent"), (int, float))
            and not isinstance(row.get("rent"), bool)
        ]
        without_rent = [row for row in matches if row not in with_rent]
        with_rent.sort(
            key=lambda row: row["rent"],
            reverse=ranking_direction == "desc",
        )
        matches = with_rent + without_rent

    effective_display_limit = ranking_count or display_limit
    prepared = dict(result)
    prepared.update({
        "listings": matches[:effective_display_limit],
        "matching_total": len(matches) if not unresolved_filters else None,
        "candidate_count": len(matches),
        "matching_ids": [row.get("id") for row in matches if row.get("id") is not None],
        "displayed_ids": [row.get("id") for row in matches[:effective_display_limit] if row.get("id") is not None],
        "displayed_count": min(len(matches), effective_display_limit),
        "display_limit": effective_display_limit,
        "partial_display": len(matches) > effective_display_limit,
        "filter": {
            "district": district,
            "rent_limit": rent_limit,
            "rent_operator": rent_operator,
            "boolean_filters": boolean_filters,
            "ranking": ranking_direction,
            "ranking_count": ranking_count,
        },
        "filter_complete": not unresolved_filters,
        "unresolved_filters": unresolved_filters,
    })
    return prepared
