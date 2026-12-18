"""Rule-first verification agents for RentMate extraction and answers."""

from __future__ import annotations

import json
import re
from decimal import Decimal, InvalidOperation
from typing_extensions import TypedDict

from utils.listing_schema import BOOLEAN_FIELDS, validate_listing


class ExtractionVerificationResult(TypedDict):
    status: str
    listing: dict
    evidence: list[dict[str, str]]
    warnings: list[str]


class AnswerVerificationResult(TypedDict):
    status: str
    warnings: list[str]


_EQUIPMENT_TERMS = {
    "has_ac": ("冷氣", "冷房", "空調", "has_ac"),
    "has_washing_machine": ("洗衣機", "has_washing_machine"),
    "has_fridge": ("冰箱", "電冰箱", "has_fridge"),
    "has_internet": ("網路", "網際網路", "internet", "has_internet"),
    "has_parking": ("車位", "停車位", "停車", "parking", "has_parking"),
    "pet_friendly": ("寵物", "寵物友善", "可養", "pet_friendly"),
}
_POSITIVE_CUES = ("有", "附", "含", "提供", "配備", "包含", "允許", "可養", "可停", "友善")
_NEGATIVE_CUES = ("沒有", "無", "不附", "不含", "不提供", "禁止", "不可", "不允許", "不友善")
_UNCERTAIN_CUES = (
    "未提及", "未知", "不確定", "無法確認", "未說明", "沒有資料", "資料未提",
    "未提供資訊", "另計", "需自備", "需另付", "故障", "待修", "不明",
)
_NUMBER_RE = re.compile(r"(?<!\d)\d[\d,]*(?:\.\d+)?(?!\d)")
_REFERENCE_RE = re.compile(
    r"(?:【|\[|\()(?P<kind>listing|doc|query):(?P<reference>[A-Za-z0-9._-]+)(?:】|\]|\))",
    re.IGNORECASE,
)
_LISTING_COUNT_SUMMARY_RE = re.compile(
    r"符合條件的房源\s*(?:有|共有|共計|共)\s*(?P<count>\d+)\s*間"
)
_DISPLAY_SUMMARY_RE = re.compile(r"(?:以下)?(?:僅)?(?:顯示|列出)(?:前)?\s*(?P<count>\d+)\s*筆")
_DISPLAY_SCOPE_RE = re.compile(
    r"(?:只|僅)?(?:列出|展示|顯示).{0,40}?前\s*(?P<count>\d+)\s*(?:筆|間).{0,40}(?:非全部|並非全部|不是全部|不代表全部)"
)
_INCOMPLETE_REFERENCE_RE = re.compile(
    r"(?:【|\[|\()\s*(?:listing|doc|query)\s*:\s*[^】\]\)\r\n]*$",
    re.IGNORECASE,
)
_RENTAL_DATA_PUBLIC_FIELDS = frozenset({
    "id", "title", "rent", "size_ping", "location", "district", "floor",
    "building_type", "bedrooms", "bathrooms", *BOOLEAN_FIELDS,
    "gender_restriction", "deposit", "utilities", "near_mrt", "near_school",
})


def _query_total(result: dict) -> int | None:
    for key in ("total", "total_count"):
        value = result.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
    return None


def has_incomplete_citation(answer: str) -> bool:
    """Detect a truncated citation-like suffix that must not be shown as valid."""
    return bool(_INCOMPLETE_REFERENCE_RE.search(answer.rstrip()))


def _normalize_number(value: str) -> str:
    """Normalize equivalent numeric spellings such as 10, 10.0 and 10,000."""
    try:
        number = Decimal(value.replace(",", ""))
    except InvalidOperation:
        return value.replace(",", "")
    normalized = format(number.normalize(), "f")
    return "0" if normalized in {"-0", ""} else normalized


def _normal_text(value: str) -> str:
    return re.sub(r"[\s，。；：、,.!?！？()（）「」『』\[\]【】]", "", value).casefold()


def _equipment_clause(source: str, term_start: int, term_length: int) -> str:
    """Return punctuation- and contrast-bounded context for one equipment mention."""
    start = 0
    end = len(source)
    for index, char in enumerate(source):
        if char in "\uFF0C,\u3002\uFF1B;\uFF01!\uFF1F?\r\n":
            if index < term_start:
                start = index + 1
            elif index >= term_start + term_length:
                end = index
                break

    clause = source[start:end]
    relative_start = term_start - start
    relative_end = relative_start + term_length
    for match in re.finditer(r"\u4F46(?:\u662F)?|\u4E0D\u904E|\u7136\u800C|\u60DF", clause):
        if match.end() <= relative_start:
            clause = clause[match.end():]
            relative_start -= match.end()
            relative_end -= match.end()
        elif match.start() >= relative_end:
            clause = clause[:match.start()]
            break
    return clause.strip()


_QUOTE_DELIMITERS = "\uFF0C,\u3002\uFF1B;\uFF01!\uFF1F?\r\n"


def _short_clause(source: str, start: int, length: int) -> str:
    """Return the punctuation-bounded phrase containing one proven value."""
    left = max((source.rfind(mark, 0, start) for mark in _QUOTE_DELIMITERS), default=-1) + 1
    ends = [source.find(mark, start + length) for mark in _QUOTE_DELIMITERS]
    ends = [index for index in ends if index >= 0]
    right = min(ends) if ends else len(source)
    return source[left:right].strip()


def _precise_equipment_quote(clause: str, term: str) -> str:
    """Compact a verified equipment list item to its own inherited assertion."""
    term_index = clause.casefold().find(term.casefold())
    if term_index < 0:
        return clause
    prior_mentions = [
        clause.casefold().find(other.casefold())
        for terms in _EQUIPMENT_TERMS.values()
        for other in terms
        if clause.casefold().find(other.casefold()) >= 0
        and clause.casefold().find(other.casefold()) < term_index
    ]
    first_item = min(prior_mentions) if prior_mentions else term_index
    negative_matches = [
        (clause.casefold().rfind(cue.casefold(), 0, first_item), cue)
        for cue in sorted(_NEGATIVE_CUES, key=len, reverse=True)
        if clause.casefold().rfind(cue.casefold(), 0, first_item) >= 0
    ]
    cue_matches = negative_matches or [
        (clause.casefold().rfind(cue.casefold(), 0, first_item), cue)
        for cue in sorted(_POSITIVE_CUES, key=len, reverse=True)
        if clause.casefold().rfind(cue.casefold(), 0, first_item) >= 0
    ]
    if cue_matches:
        cue_start, cue = max(cue_matches, key=lambda item: item[0])
        return clause[cue_start:cue_start + len(cue)] + term
    # A cue may follow the equipment name, such as "洗衣機有附".
    after = clause[term_index + len(term):]
    cues = sorted(_NEGATIVE_CUES + _POSITIVE_CUES, key=len, reverse=True)
    cue = next((item for item in cues if item.casefold() in after.casefold()), None)
    if cue:
        return term + cue
    return clause.strip()


def _notes_quote(source: str, source_normal: str, value: str) -> str | None:
    """Verify multi-clause notes strictly: every clause must appear in the source."""
    segments = [part.strip() for part in re.split(r"[;；\n，,。]+", value) if part.strip()]
    if not segments:
        return None
    matched_quotes: list[str] = []
    source_folded = source.casefold()
    for segment in segments:
        segment_normal = _normal_text(segment)
        if not segment_normal or segment_normal not in source_normal:
            return None
        raw_index = source_folded.find(segment.casefold())
        if raw_index >= 0:
            matched_quotes.append(source[raw_index:raw_index + len(segment)])
        else:
            matched_quotes.append(segment)
    return "；".join(matched_quotes)


def _field_quote(source: str, value: str, field: str) -> str | None:
    if field in BOOLEAN_FIELDS:
        matches = [
            (source.casefold().find(term.casefold()), term)
            for term in _EQUIPMENT_TERMS[field]
            if term.casefold() in source.casefold()
        ]
        if not matches:
            return None
        term_index, term = min(matches, key=lambda item: (item[0], -len(item[1])))
        quote = _equipment_clause(source, term_index, len(term))
        compact = _normal_text(quote)

        if any(_normal_text(cue) in compact for cue in _UNCERTAIN_CUES):
            return None
        negative = any(_normal_text(cue) in compact for cue in _NEGATIVE_CUES)
        # Negation takes precedence: e.g. "不提供車位" contains the positive
        # substring "提供", but its meaning is explicitly negative.
        positive = not negative and any(_normal_text(cue) in compact for cue in _POSITIVE_CUES)
        if negative == positive:
            return None
        if (value is True and positive) or (value is False and negative):
            return _precise_equipment_quote(quote, term)
        return None

    if isinstance(value, str):
        source_normal = _normal_text(source)
        value_normal = _normal_text(value)
        index = source_normal.find(value_normal)
        if value_normal and index >= 0:
            raw_index = source.casefold().find(value.casefold())
            if raw_index >= 0:
                if field == "notes":
                    return source[raw_index:raw_index + len(value)]
                return _short_clause(source, raw_index, len(value))
            return value
        if field == "notes":
            return _notes_quote(source, source_normal, value)
        return None

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        expected = str(value).replace(",", "")
        for match in _NUMBER_RE.finditer(source):
            if match.group(0).replace(",", "") == expected:
                return _short_clause(source, match.start(), len(match.group(0)))
    return None


class ExtractionVerificationAgent:
    """Validate candidate fields against the shared schema and supplied source."""

    def verify(self, raw_text: str, candidate: object) -> ExtractionVerificationResult:
        if not isinstance(raw_text, str) or not raw_text.strip():
            return {
                "status": "rejected",
                "listing": {},
                "evidence": [],
                "warnings": ["Source text is required to verify extracted listing fields."],
            }
        try:
            listing = validate_listing(candidate)
        except (TypeError, ValueError) as exc:
            return {
                "status": "rejected",
                "listing": {},
                "evidence": [],
                "warnings": [f"Schema validation failed: {exc}"],
            }

        warnings: list[str] = []
        evidence: list[dict[str, str]] = []
        confidence = listing.get("confidence")
        for field, value in list(listing.items()):
            if field in {"confidence", "source_url"} or value is None:
                continue
            quote = _field_quote(raw_text, value, field)
            if quote is None:
                listing[field] = None
                warnings.append(f"{field}: source text does not explicitly support the candidate; kept unknown.")
                if isinstance(confidence, dict) and field in confidence and confidence[field] != "not_mentioned":
                    confidence[field] = "not_mentioned"
                    warnings.append(f"confidence.{field}: changed to not_mentioned because evidence was insufficient.")
            else:
                evidence.append({"field": field, "source_quote": quote})

        status = "needs_review" if warnings else "verified"
        return {"status": status, "listing": listing, "evidence": evidence, "warnings": warnings}


def _evidence_indexes(
    evidence: object,
) -> tuple[dict[str, dict], dict[str, dict], dict[str, dict]]:
    """Index actual listing/document records by their citation identifiers."""
    listings: dict[str, dict] = {}
    documents: dict[str, dict] = {}
    queries: dict[str, dict] = {}

    def visit(value: object) -> None:
        if isinstance(value, dict):
            server = value.get("server")
            tool = value.get("tool")
            result = value.get("result")
            if (
                server == "rental_data"
                and tool == "list_listings"
                and isinstance(result, dict)
                and isinstance(result.get("listings"), list)
                and _query_total(result) is not None
                and result.get("offset") == 0
                and result.get("complete") is not False
                and len(result["listings"]) >= _query_total(result)
            ):
                queries["rental_data.list_listings"] = value
            listing_id = value.get("id")
            if (
                isinstance(listing_id, (int, str))
                and not isinstance(listing_id, bool)
                and any(field in value for field in BOOLEAN_FIELDS)
            ):
                listings[str(listing_id)] = value
            document_id = value.get("document_id")
            if isinstance(document_id, str) and document_id:
                documents[document_id] = value
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    visit(evidence)
    return listings, documents, queries


def _referenced_payloads(
    references: list[tuple[str, str]],
    listing_index: dict[str, dict],
    document_index: dict[str, dict],
    query_index: dict[str, dict],
) -> list[str]:
    payloads: list[str] = []
    for kind, reference in references:
        if kind == "listing":
            record = listing_index.get(reference)
        elif kind == "doc":
            record = document_index.get(reference)
        else:
            record = query_index.get(reference)
        if record is not None:
            payloads.append(json.dumps(record, ensure_ascii=False, default=str))
    return payloads


def annotate_listing_summary_citations(answer: str, evidence: object) -> str:
    """Attach the matching listing citations to a derived result-count sentence.

    Positive counts are annotated only when the answer itself cites exactly that
    many valid listing records. A zero count may cite a complete list_listings
    result, which is the evidence used to establish that no rows matched.
    """
    if not isinstance(answer, str) or not answer:
        return answer
    listing_index, _, query_index = _evidence_indexes(evidence)
    listing_refs = list(dict.fromkeys(
        reference
        for kind, reference in _REFERENCE_RE.findall(answer)
        if kind.casefold() == "listing" and reference in listing_index
    ))
    query_reference = "rental_data.list_listings"

    def replace(match: re.Match[str]) -> str:
        end = match.end()
        if _REFERENCE_RE.match(answer, end):
            return match.group(0)
        count = int(match.group("count"))
        query_record = query_index.get(query_reference)
        answer_context = (
            query_record.get("answer_context")
            if isinstance(query_record, dict)
            else None
        )
        if (
            count > 0
            and isinstance(answer_context, dict)
            and answer_context.get("matching_total") == count
        ):
            refs = f"【query:{query_reference}】"
        elif count > 0 and len(listing_refs) == count:
            refs = "".join(f"【listing:{reference}】" for reference in listing_refs)
        elif count == 0 and query_reference in query_index:
            refs = f"【query:{query_reference}】"
        else:
            return match.group(0)
        return match.group(0) + refs

    answer = _LISTING_COUNT_SUMMARY_RE.sub(replace, answer)

    def annotate_display(match: re.Match[str]) -> str:
        if _REFERENCE_RE.match(answer, match.end()):
            return match.group(0)
        query_record = query_index.get(query_reference, {})
        context = query_record.get("answer_context", {}) if isinstance(query_record, dict) else {}
        if (
            isinstance(context, dict)
            and context.get("partial_display") is True
            and context.get("displayed_count") == int(match.group("count"))
        ):
            return match.group(0) + f"【query:{query_reference}】"
        return match.group(0)

    return _DISPLAY_SUMMARY_RE.sub(annotate_display, answer)


def _sentence_chunks(answer: str) -> list[str]:
    """Split claims while keeping citations attached to preceding punctuation."""
    lines = [line.strip() for line in answer.splitlines()]
    chunks: list[str] = []
    citation_only = re.compile(
        r"^\s*(?:(?:【(?:listing|doc|query):[A-Za-z0-9._-]+】|\[(?:listing|doc|query):[A-Za-z0-9._-]+\])\s*)+$",
        re.IGNORECASE,
    )
    for line in lines:
        if not line:
            continue
        if citation_only.fullmatch(line) and chunks:
            chunks[-1] = f"{chunks[-1]}{line}"
            continue
        split_lines = re.split(
            r"(?<=[。！!？?])(?!(?:\s*)(?:【(?:listing|doc|query):|\[(?:listing|doc|query):))",
            line,
            flags=re.IGNORECASE,
        )
        chunks.extend(piece.strip() for piece in split_lines if piece.strip())
    return chunks


def _equipment_claim_state(claim: str, terms: tuple[str, ...]) -> bool | None:
    """Return true/false for an explicit equipment claim, otherwise unknown."""
    compact_claim = _REFERENCE_RE.sub("", claim)
    delimiters = "|｜,，;；。!！?？\n"
    clauses = re.split(f"[{re.escape(delimiters)}]", compact_claim)
    clause = next(
        (part for part in clauses if any(term.casefold() in part.casefold() for term in terms)),
        compact_claim,
    )
    compact = _normal_text(clause)
    if any(_normal_text(cue) in compact for cue in _UNCERTAIN_CUES):
        return None
    negative = any(_normal_text(cue) in compact for cue in _NEGATIVE_CUES)
    positive = not negative and any(_normal_text(cue) in compact for cue in _POSITIVE_CUES)
    if negative == positive:
        return None
    return not negative


def _chinese_bigram_coverage(claim: str, payload: str) -> float:
    """Return conservative evidence overlap for Chinese text without a tokenizer."""
    plain_claim = _REFERENCE_RE.sub("", claim)
    runs = re.findall(r"[\u4e00-\u9fff]{2,}", plain_claim)
    bigrams = {run[index : index + 2] for run in runs for index in range(len(run) - 1)}
    if not bigrams:
        return 0.0
    normalized_payload = _normal_text(payload)
    matched = sum(bigram in normalized_payload for bigram in bigrams)
    return matched / len(bigrams)


_CONTACT_TERMS = ("房東姓名", "房東", "手機號碼", "手機", "電話", "line", "聯絡方式", "聯絡資料")
_ABSENCE_CUES = ("未提供", "沒有", "不包含", "未包含", "無法提供", "查無", "沒有資料")
_CONTACT_FIELD_KEYS = {
    "owner_name", "landlord_name", "contact_name", "phone", "phone_number",
    "owner_phone", "landlord_phone", "contact_phone", "mobile", "mobile_number",
    "line", "line_id", "line_contact", "contact", "contact_info", "contact_details",
    "房東", "房東姓名", "房東電話", "手機", "手機號碼", "聯絡方式", "聯絡資料",
}


def _is_complete_contact_scope_denial(
    claim_text: str,
    answer_references: list[tuple[str, str]],
    query_index: dict[str, dict],
) -> bool:
    """Allow only a data-scope denial backed by a complete listing-list result."""
    folded = claim_text.casefold()
    if not any(term.casefold() in folded for term in _CONTACT_TERMS):
        return False
    if not any(cue in claim_text for cue in _ABSENCE_CUES):
        return False
    if not any(kind == "query" and reference == "rental_data.list_listings" for kind, reference in answer_references):
        return False
    query_record = query_index.get("rental_data.list_listings")
    result = query_record.get("result") if isinstance(query_record, dict) else None
    if not isinstance(result, dict) or result.get("complete") is not True:
        return False
    rows = result.get("listings")
    total = _query_total(result)
    if (
        not isinstance(rows, list)
        or total is None
        or len(rows) != total
    ):
        return False
    for row in rows:
        if not isinstance(row, dict):
            return False
        keys = {str(key).casefold() for key in row}
        if keys != {field.casefold() for field in _RENTAL_DATA_PUBLIC_FIELDS}:
            return False
        if keys & _CONTACT_FIELD_KEYS:
            return False
    return True


def _is_structural_label(text: str) -> bool:
    """Recognize Markdown headings and short labels without exempting factual text."""
    value = text.strip()
    heading = re.match(r"^#{1,6}\s+(.+?)\s*#*\s*$", value)
    bullet = re.match(r"^\s*[-*+]\s+(.+)$", value)
    label = heading.group(1).strip() if heading else bullet.group(1).strip() if bullet else value
    if re.fullmatch(
        r".{0,24}(?:租金|月租)(?:最低|最高).{0,12}(?:間|筆|名)?[：:]",
        label,
    ):
        return True
    if not (heading or bullet or re.fullmatch(r"[^：:]{1,32}[：:]", label)):
        return False
    label = re.sub(r"[*_`~]", "", label).strip(" ：:")
    if _NUMBER_RE.search(label):
        return False
    if any(term.casefold() in label.casefold() for terms in _EQUIPMENT_TERMS.values() for term in terms):
        return False
    factual_markers = (
        "租金", "月租", "坪", "位於", "地址", "姓名", "手機", "電話", "聯絡",
        "沒有", "未提供", "不提供", "共有", "符合條件的房源共",
    )
    return not any(marker in label for marker in factual_markers)


def _query_metadata_numbers(query_record: dict) -> set[str]:
    """Return only named count fields from a verified complete list query."""
    result = query_record.get("result")
    if not isinstance(result, dict):
        return set()
    values: set[str] = set()
    for key in ("total", "total_count", "matched_count"):
        number = result.get(key)
        if isinstance(number, int) and not isinstance(number, bool) and number >= 0:
            values.add(_normalize_number(str(number)))
    context = query_record.get("answer_context")
    if isinstance(context, dict):
        for key in ("matching_total", "matched_count", "displayed_count", "display_limit"):
            number = context.get(key)
            if isinstance(number, int) and not isinstance(number, bool) and number >= 0:
                if key not in {"matching_total", "matched_count"} or context.get("filter_complete") is not False:
                    values.add(_normalize_number(str(number)))
    return values


def _is_supported_display_scope_statement(claim_text: str, query_index: dict[str, dict]) -> bool:
    match = _DISPLAY_SCOPE_RE.search(claim_text)
    if not match:
        return False
    displayed = int(match.group("count"))
    for query_record in query_index.values():
        context = query_record.get("answer_context") if isinstance(query_record, dict) else None
        result = query_record.get("result") if isinstance(query_record, dict) else None
        if (
            isinstance(context, dict)
            and isinstance(result, dict)
            and result.get("complete") is True
            and context.get("filter_complete") is True
            and context.get("partial_display") is True
            and context.get("displayed_count") == displayed
            and context.get("display_limit") == displayed
            and isinstance(context.get("matching_total"), int)
            and context["matching_total"] > displayed
        ):
            return True
    return False


class AnswerVerificationAgent:
    """Conservatively check answer references, numeric claims, and tri-state facts."""

    def verify(self, answer: str, evidence: object) -> AnswerVerificationResult:
        if not isinstance(answer, str) or not answer.strip():
            return {"status": "rejected", "warnings": ["Answer is empty or not text."]}

        warnings: list[str] = []
        listing_index, document_index, query_index = _evidence_indexes(evidence)
        answer_references = [
            (kind.casefold(), reference) for kind, reference in _REFERENCE_RE.findall(answer)
        ]

        for kind, reference in _REFERENCE_RE.findall(answer):
            normalized_kind = kind.casefold()
            if normalized_kind == "listing":
                available = listing_index
            elif normalized_kind == "doc":
                available = document_index
            else:
                available = query_index
            if reference not in available:
                warnings.append(f"Unknown evidence reference: {kind}:{reference}.")

        for chunk in _sentence_chunks(answer):
            references = [(kind.casefold(), reference) for kind, reference in _REFERENCE_RE.findall(chunk)]
            claim_text = _REFERENCE_RE.sub("", chunk).strip()
            if not claim_text:
                continue
            if not references:
                if (
                    _is_structural_label(claim_text)
                    or _is_supported_display_scope_statement(claim_text, query_index)
                    or _is_complete_contact_scope_denial(claim_text, answer_references, query_index)
                ):
                    continue
                mentions_equipment = any(
                    term.casefold() in claim_text.casefold()
                    for terms in _EQUIPMENT_TERMS.values()
                    for term in terms
                )
                if len(claim_text) >= 6 or _NUMBER_RE.search(claim_text) or mentions_equipment:
                    warnings.append(f"Uncited factual statement: {claim_text[:100]}.")
                continue

            valid_listing_refs = list(dict.fromkeys(
                reference for kind, reference in references if kind == "listing" and reference in listing_index
            ))
            for query_record in query_index.values():
                context = query_record.get("answer_context") if isinstance(query_record, dict) else None
                if not isinstance(context, dict) or not isinstance(context.get("displayed_ids"), list):
                    continue
                allowed_ids = {str(identifier) for identifier in context["displayed_ids"]}
                if any(reference not in allowed_ids for reference in valid_listing_refs):
                    warnings.append(
                        "Listing citation is outside the locally filtered and displayed result set."
                    )
            referenced_payloads = _referenced_payloads(
                references, listing_index, document_index, query_index
            )
            if not referenced_payloads:
                continue

            number_claim_text = re.sub(r"^\s*\d+\s*[.、)\]]\s*", "", claim_text)
            claim_numbers = {
                _normalize_number(number) for number in _NUMBER_RE.findall(number_claim_text)
            }
            count_summary = _LISTING_COUNT_SUMMARY_RE.search(claim_text)
            display_summary = _DISPLAY_SUMMARY_RE.search(claim_text)
            supported_numbers: set[str] = set()
            for reference in references:
                kind, identifier = reference
                if kind == "listing":
                    record = listing_index.get(identifier)
                elif kind == "doc":
                    record = document_index.get(identifier)
                elif kind == "query":
                    record = query_index.get(identifier)
                    if record is not None:
                        supported_numbers.update(_query_metadata_numbers(record))
                    continue
                else:
                    record = None
                if record is None:
                    continue
                numeric_record = dict(record)
                if kind == "listing":
                    numeric_record.pop("id", None)
                supported_numbers.update(
                    _normalize_number(number)
                    for number in _NUMBER_RE.findall(
                        json.dumps(numeric_record, ensure_ascii=False, default=str)
                    )
                )
            if count_summary:
                summary_count = int(count_summary.group("count"))
                valid_query_refs = [
                    reference for kind, reference in references
                    if kind == "query" and reference in query_index
                ]
                query_count_supported = any(
                    isinstance(query_index[reference].get("answer_context"), dict)
                    and query_index[reference]["answer_context"].get("matching_total") == summary_count
                    for reference in valid_query_refs
                )
                has_filter_context = any(
                    isinstance(query_index[reference].get("answer_context"), dict)
                    for reference in valid_query_refs
                )
                if (
                    summary_count > 0
                    and (
                        query_count_supported
                        or (
                            not has_filter_context
                            and len(valid_listing_refs) == summary_count
                            and query_index
                        )
                    )
                ):
                    supported_numbers.add(_normalize_number(str(summary_count)))
                elif summary_count == 0 and valid_query_refs:
                    if has_filter_context:
                        if any(
                            isinstance(query_index[reference].get("answer_context"), dict)
                            and query_index[reference]["answer_context"].get("filter_complete") is True
                            and query_index[reference]["answer_context"].get("matching_total") == 0
                            for reference in valid_query_refs
                        ):
                            supported_numbers.add(_normalize_number("0"))
                        else:
                            warnings.append("Summary count does not match a fully applied filter.")
                    else:
                        supported_numbers.add(_normalize_number("0"))
                else:
                    supported_numbers.discard(_normalize_number(str(summary_count)))
                    warnings.append(
                        "Summary count does not match its cited listing results or complete dataset."
                    )
            if display_summary:
                display_count = int(display_summary.group("count"))
                display_query_refs = [
                    reference for kind, reference in references
                    if kind == "query" and reference in query_index
                ]
                display_supported = any(
                    isinstance(query_index[reference].get("answer_context"), dict)
                    and query_index[reference]["answer_context"].get("partial_display") is True
                    and query_index[reference]["answer_context"].get("displayed_count") == display_count
                    for reference in display_query_refs
                )
                if display_supported:
                    supported_numbers.add(_normalize_number(str(display_count)))
                else:
                    warnings.append("Displayed listing count does not match its query evidence.")
            unsupported_numbers = claim_numbers - supported_numbers
            if unsupported_numbers:
                warnings.append(
                    "Claim cites evidence that does not contain numeric value(s): "
                    f"{', '.join(sorted(unsupported_numbers))}."
                )

            if (
                len(claim_text) >= 6
                and not claim_numbers
                and not count_summary
                and not display_summary
                and not _is_complete_contact_scope_denial(claim_text, answer_references, query_index)
                and re.search(r"[\u4e00-\u9fff]", claim_text)
            ):
                overlap = max(
                    _chinese_bigram_coverage(claim_text, payload)
                    for payload in referenced_payloads
                )
                if overlap < 0.2:
                    warnings.append(
                        f"Claim is not textually supported by its cited evidence: {claim_text[:100]}."
                    )

            for field, terms in _EQUIPMENT_TERMS.items():
                if not any(term.casefold() in claim_text.casefold() for term in terms):
                    continue
                claimed_state = _equipment_claim_state(chunk, terms)
                if claimed_state is None:
                    continue
                for reference in valid_listing_refs:
                    state = listing_index[reference].get(field)
                    if state is None:
                        conflict = True
                    elif state is True or state == 1:
                        conflict = claimed_state is not True
                    elif state is False or state == 0:
                        conflict = claimed_state is not False
                    else:
                        continue
                    if conflict:
                        warnings.append(
                            f"Equipment claim about {field} conflicts with or overstates "
                            "the cited MCP tri-state evidence."
                        )

        if not evidence and any(len(sentence.strip()) >= 8 for sentence in answer.splitlines()):
            warnings.append("No MCP evidence is available to support the answer.")

        warnings = list(dict.fromkeys(warnings))
        return {"status": "needs_review" if warnings else "verified", "warnings": warnings}
