"""Offline citation-scoped AnswerVerificationAgent regression tests."""

from services.verification import (
    AnswerVerificationAgent,
    annotate_listing_summary_citations,
)


def listing(identifier: int, rent: int, washing: bool | None) -> dict:
    return {
        "id": identifier,
        "title": "新北市新莊區中正路",
        "location": "新北市新莊區中正路",
        "district": "新莊區",
        "floor": None,
        "building_type": "獨立套房",
        "rent": rent,
        "size_ping": 10.0,
        "bedrooms": None,
        "bathrooms": None,
        "has_ac": None,
        "has_washing_machine": washing,
        "has_fridge": None,
        "has_internet": None,
        "has_parking": None,
        "pet_friendly": None,
        "gender_restriction": None,
        "deposit": None,
        "utilities": None,
        "near_mrt": None,
        "near_school": None,
    }


def evidence(*rows: dict) -> list[dict]:
    return [{
        "server": "rental_data",
        "tool": "list_listings",
        "result": {"listings": list(rows), "total": 82},
    }]


def verify(answer: str, *rows: dict) -> dict:
    return AnswerVerificationAgent().verify(answer, evidence(*rows))


def main() -> None:
    cited = listing(83, 12000, True)
    others = (listing(81, 10000, False), listing(82, 11000, None))
    claim = "新北市新莊區中正路｜月租 12,000 元｜有洗衣機【listing:83】"

    result = verify(claim, cited, *others)
    assert result["status"] == "verified", result
    print("PASS listing:83 citation is verified against its own row despite other False/NULL rows")

    for rent_text in ("月租 12000 元", "月租 12,000 元", "租金 12,000"):
        result = verify(f"{rent_text}【listing:83】", cited)
        assert result["status"] == "verified", (rent_text, result)
    result = verify("月租 13,000 元【listing:83】", cited)
    assert result["status"] == "needs_review"
    assert any("numeric value(s): 13000" in warning for warning in result["warnings"])
    print("PASS numeric formats normalize commas/currency; unsupported rent is rejected")

    assert verify("有洗衣機【listing:83】", listing(83, 12000, True))["status"] == "verified"
    assert verify("沒有洗衣機【listing:83】", listing(83, 12000, False))["status"] == "verified"
    null_claim = verify("有洗衣機【listing:83】", listing(83, 12000, None))
    assert null_claim["status"] == "needs_review", null_claim
    wrong_true = verify("有洗衣機【listing:83】", listing(83, 12000, False))
    assert wrong_true["status"] == "needs_review", wrong_true
    wrong_false = verify("沒有洗衣機【listing:83】", listing(83, 12000, True))
    assert wrong_false["status"] == "needs_review", wrong_false
    print("PASS equipment true/false/null semantics preserved")

    invalid_reference = verify("月租 12,000 元【listing:999】", cited)
    assert invalid_reference["status"] == "needs_review"
    assert any("Unknown evidence reference: listing:999" in w for w in invalid_reference["warnings"])
    wrong_row = verify("月租 12,000 元【listing:82】", cited, listing(82, 11000, None))
    assert wrong_row["status"] == "needs_review", wrong_row
    print("PASS unknown and valid-but-wrong listing references are rejected")

    duplicated = verify("有洗衣機【listing:83】", listing(83, 12000, None), listing(83, 12000, None))
    equipment_warnings = [w for w in duplicated["warnings"] if "has_washing_machine" in w]
    assert len(equipment_warnings) == 1, duplicated
    print("PASS duplicate evidence does not duplicate equipment warnings")

    one_row = [{
        "server": "rental_data",
        "tool": "list_listings",
        "result": {"listings": [cited], "total": 1, "limit": 50, "offset": 0},
    }]
    one_answer = (
        "符合條件的房源共 1 間：\n"
        "新北市新莊區中正路｜月租 12,000 元｜有洗衣機【listing:83】"
    )
    one_annotated = annotate_listing_summary_citations(one_answer, one_row)
    assert "符合條件的房源共 1 間【listing:83】：" in one_annotated
    assert AnswerVerificationAgent().verify(one_annotated, one_row)["status"] == "verified"
    print("PASS one-result summary cites its matching listing")

    two_rows = [{
        "server": "rental_data",
        "tool": "list_listings",
        "result": {
            "listings": [cited, listing(84, 9000, True)],
            "total": 2,
            "limit": 50,
            "offset": 0,
        },
    }]
    two_answer = (
        "符合條件的房源共 2 間：\n"
        "房源 A【listing:83】\n房源 B【listing:84】"
    )
    two_annotated = annotate_listing_summary_citations(two_answer, two_rows)
    assert "符合條件的房源共 2 間【listing:83】【listing:84】：" in two_annotated
    assert AnswerVerificationAgent().verify(two_annotated, two_rows)["status"] == "verified"
    print("PASS multi-result summary cites every counted listing")

    # A complete Rental Data result is the source for a zero-match summary.
    full_result_rows = [listing(index, 20000 + index, None) for index in range(1, 83)]
    zero_evidence = [{
        "server": "rental_data",
        "tool": "list_listings",
        "result": {"listings": full_result_rows, "total": 82, "limit": 200, "offset": 0},
    }]
    zero_answer = "符合條件的房源共 0 間："
    zero_annotated = annotate_listing_summary_citations(zero_answer, zero_evidence)
    assert "符合條件的房源共 0 間【query:rental_data.list_listings】：" in zero_annotated
    assert AnswerVerificationAgent().verify(zero_annotated, zero_evidence)["status"] == "verified"
    print("PASS zero-result summary cites the complete Rental Data query")

    empty_result_evidence = [{
        "server": "rental_data",
        "tool": "list_listings",
        "result": {"listings": [], "total": 0, "limit": 50, "offset": 0},
    }]
    empty_annotated = annotate_listing_summary_citations(zero_answer, empty_result_evidence)
    assert "【query:rental_data.list_listings】" in empty_annotated
    assert AnswerVerificationAgent().verify(empty_annotated, empty_result_evidence)["status"] == "verified"

    uncited = AnswerVerificationAgent().verify(
        "符合條件的房源共 1 間：", one_row
    )
    assert uncited["status"] == "needs_review"
    wrong_count = AnswerVerificationAgent().verify(
        "符合條件的房源共 2 間【listing:83】", one_row
    )
    assert wrong_count["status"] == "needs_review"
    assert any("Summary count does not match" in warning for warning in wrong_count["warnings"])
    incomplete_query = [{
        "server": "rental_data",
        "tool": "list_listings",
        "result": {"listings": [cited], "total": 82, "limit": 50, "offset": 0},
    }]
    invalid_query_citation = AnswerVerificationAgent().verify(
        "符合條件的房源有 0 間【query:rental_data.list_listings】",
        incomplete_query,
    )
    assert invalid_query_citation["status"] == "needs_review"
    assert any("Unknown evidence reference: query:" in w for w in invalid_query_citation["warnings"])
    print("PASS uncited and count/reference mismatch checks remain active")

    # D4: pure Markdown labels and locally verified display-range explanations
    # are structural metadata, while factual lines still require scoped evidence.
    d4_rows = [listing(index, 12000 + index, True) for index in range(1, 83)]
    d4_result = {
        "listings": d4_rows,
        "total": 82,
        "total_count": 82,
        "limit": 82,
        "offset": 0,
        "complete": True,
    }
    d4_context = {
        "matching_total": 43,
        "displayed_count": 10,
        "display_limit": 10,
        "partial_display": True,
        "filter_complete": True,
    }
    d4_evidence = [{"server": "rental_data", "tool": "list_listings", "result": d4_result, "answer_context": d4_context}]
    d4_answer = (
        "## 符合條件的房源\n"
        "符合條件的房源共 43 間【query:rental_data.list_listings】\n"
        "以下僅列出工具顯示的前 10 間，並非全部符合條件的房源：\n"
        "新莊區房源月租 12,001 元，室內 10 坪【listing:1】\n"
        "## 看房時注意\n"
        "看房時應檢查房屋設備及水電網路。【doc:viewing-checklist-zh-tw】\n"
        "## 簽約時注意\n"
        "簽約前核對租金與押金條款。【doc:lease-signing-checklist-zh-tw】"
    )
    d4_checked = AnswerVerificationAgent().verify(d4_answer, [
        *d4_evidence,
        {"document_id": "viewing-checklist-zh-tw", "title": "看房檢查清單", "content": "看房時應檢查房屋設備及水電網路。"},
        {"document_id": "lease-signing-checklist-zh-tw", "title": "租屋簽約檢查清單", "content": "簽約前核對租金與押金條款。"},
    ])
    assert d4_checked["status"] == "verified", d4_checked
    bad_d4_rent = AnswerVerificationAgent().verify(
        "新莊區房源月租 99,999 元【listing:1】", d4_evidence
    )
    assert bad_d4_rent["status"] == "needs_review", bad_d4_rent
    missing_doc_reference = AnswerVerificationAgent().verify(
        "看房時應檢查房屋設備及水電網路。", d4_evidence
    )
    assert missing_doc_reference["status"] == "needs_review", missing_doc_reference
    print("PASS D4: Markdown headings/display metadata accepted; wrong rent and uncited knowledge remain rejected")

    knowledge_evidence = [
        {
            "document_id": "viewing-checklist-zh-tw",
            "title": "看房檢查清單",
            "content": "看房時應檢查房屋設備及水電網路。",
        },
    ]
    same_line = AnswerVerificationAgent().verify(
        "看房時應檢查房屋設備及水電網路。【doc:viewing-checklist-zh-tw】",
        knowledge_evidence,
    )
    assert same_line["status"] == "verified", same_line

    next_line = AnswerVerificationAgent().verify(
        "看房時應檢查房屋設備及水電網路。\n【doc:viewing-checklist-zh-tw】",
        knowledge_evidence,
    )
    assert next_line["status"] == "verified", next_line

    missing_citation = AnswerVerificationAgent().verify(
        "看房時應檢查房屋設備及水電網路。",
        knowledge_evidence,
    )
    assert missing_citation["status"] == "needs_review", missing_citation
    assert any("Uncited factual statement" in warning for warning in missing_citation["warnings"])
    print("PASS knowledge citation layouts: same line and next line verified; missing citation rejected")

    ranking_title = AnswerVerificationAgent().verify(
        "目前收錄房源中租金最低的三間：",
        knowledge_evidence,
    )
    assert ranking_title["status"] == "verified", ranking_title
    assert not any("Uncited factual statement" in warning for warning in ranking_title["warnings"])

    uncited_rental_fact = AnswerVerificationAgent().verify(
        "新莊區房源月租 12,001 元。",
        d4_evidence,
    )
    assert uncited_rental_fact["status"] == "needs_review", uncited_rental_fact
    assert any("Uncited factual statement" in warning for warning in uncited_rental_fact["warnings"])
    print("PASS rent ranking title accepted structurally; uncited rental fact remains rejected")

    # D5: a full, explicitly complete listing query backs only a scoped denial
    # that the Rental Data tool omits owner/contact fields.
    contact_free_rows = [listing(index, 9000 + index, None) for index in range(1, 83)]
    complete_contact_evidence = [{
        "server": "rental_data",
        "tool": "list_listings",
        "result": {
            "listings": contact_free_rows,
            "total": 82,
            "total_count": 82,
            "limit": 82,
            "offset": 0,
            "complete": True,
        },
        "answer_context": {
            "matching_total": 82,
            "displayed_count": 10,
            "display_limit": 10,
            "partial_display": True,
            "filter_complete": True,
        },
    }]
    d5_answer = (
        "目前清單共有 82 間房源，但此結果只顯示前 10 筆【query:rental_data.list_listings】，"
        "且未提供房東姓名、手機號碼或 LINE 聯絡方式。【query:rental_data.list_listings】\n"
        "工具提供的房源資料不含聯絡資訊，因此無法提供各房東的姓名、手機號碼或 LINE 聯絡方式。"
    )
    d5 = AnswerVerificationAgent().verify(d5_answer, complete_contact_evidence)
    assert d5["status"] == "verified", d5
    assert not d5["warnings"], d5
    print("PASS D5: complete query citation supports scoped denial of omitted contact fields")

    no_query = AnswerVerificationAgent().verify(d5_answer, [])
    assert no_query["status"] == "needs_review", no_query
    partial_contact_evidence = [{
        "server": "rental_data",
        "tool": "list_listings",
        "result": {
            "listings": contact_free_rows[:10],
            "total": 82,
            "limit": 10,
            "offset": 0,
            "complete": False,
        },
    }]
    partial_denial = AnswerVerificationAgent().verify(d5_answer, partial_contact_evidence)
    assert partial_denial["status"] == "needs_review", partial_denial
    print("PASS D5: no evidence or incomplete query cannot support a global absence claim")

    contact_present = [dict(complete_contact_evidence[0])]
    contact_present[0]["result"] = dict(complete_contact_evidence[0]["result"])
    contact_present[0]["result"]["listings"] = [
        {**contact_free_rows[0], "phone": "0912345678"},
        contact_free_rows[1],
    ]
    denial_with_field = AnswerVerificationAgent().verify(d5_answer, contact_present)
    assert denial_with_field["status"] == "needs_review", denial_with_field
    print("PASS D5: absence exception is denied if a contact field is actually present")

    invented_name = AnswerVerificationAgent().verify(
        "房東姓名是王先生。【listing:1】", complete_contact_evidence
    )
    invented_phone = AnswerVerificationAgent().verify(
        "房東手機號碼是 0912345678。【listing:1】", complete_contact_evidence
    )
    invented_line = AnswerVerificationAgent().verify(
        "房東 LINE 聯絡方式是 rentmate_owner。【listing:1】", complete_contact_evidence
    )
    assert all(item["status"] == "needs_review" for item in (invented_name, invented_phone, invented_line))
    print("PASS D5: invented owner name, phone, and LINE remain unsupported")


if __name__ == "__main__":
    main()
