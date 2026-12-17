"""Offline B1 listing extraction and verification checks; no DB or API access."""

from services.listing_intake import generate_listing_title, prepare_listing_preview
from utils.listing_schema import validate_listing


SOURCE = (
    "新北市新莊區中正路，近新莊捷運站，步行約 5 分鐘。月租 12,000 元，"
    "押金兩個月，室內約 10 坪，獨立套房，位於 5 樓。有冷氣、冰箱、洗衣機、電視，"
    "附網路，不提供車位。不可養寵物。"
)


def fixture(_text: str) -> dict:
    return {
        "title": None,
        "location": "新北市新莊區中正路",
        "district": "新莊區",
        "rent": 12000,
        "deposit": "兩個月",
        "size_ping": 10,
        "building_type": "獨立套房",
        "floor": "5 樓",
        "has_ac": True,
        "has_fridge": True,
        "has_washing_machine": True,
        "has_internet": True,
        "has_parking": False,
        "pet_friendly": False,
        "near_mrt": "新莊捷運站",
        "notes": "電視",
        "confidence": {"rent": "high"},
    }


def main() -> None:
    result = prepare_listing_preview(SOURCE, extractor=fixture)
    row = result["listing"]
    assert row["has_washing_machine"] is True, row
    assert row["has_internet"] is True, row
    assert row["has_parking"] is False, row
    assert row["pet_friendly"] is False, row
    assert row["notes"] == "電視", row
    assert row["title"] == "新莊區中正路｜獨立套房", row["title"]
    assert result["status"] == "verified", result["warnings"]
    assert not any("source_url" in warning for warning in result["warnings"])

    quotes = {item["field"]: item["source_quote"] for item in result["evidence"]}
    expected_quotes = {
        "rent": "月租 12,000 元",
        "deposit": "押金兩個月",
        "size_ping": "室內約 10 坪",
        "building_type": "獨立套房",
        "floor": "位於 5 樓",
        "has_ac": "有冷氣",
        "has_fridge": "有冰箱",
        "has_washing_machine": "有洗衣機",
        "has_internet": "附網路",
        "has_parking": "不提供車位",
        "pet_friendly": "不可養寵物",
        "notes": "電視",
    }
    for field, expected in expected_quotes.items():
        assert quotes.get(field) == expected, (field, quotes.get(field), expected)
    print("PASS B1 fixture: washing machine/internet true; parking/pet false; no source_url warning")
    print("PASS field evidence quotes are short and field-specific; TV retained in notes")
    print("PASS missing title generated from verified district, location, and building type")

    titled_source = "原標題：使用者提供的標題。" + SOURCE
    titled_candidate = fixture(SOURCE)
    titled_candidate["title"] = "使用者提供的標題"
    titled = prepare_listing_preview(titled_source, extractor=lambda _: titled_candidate)
    assert titled["listing"]["title"] == "使用者提供的標題"
    assert generate_listing_title({"location": None, "building_type": "獨立套房"}) == "獨立套房"
    assert generate_listing_title({"location": "新莊區中正路", "building_type": None}) == "新莊區中正路"
    assert generate_listing_title({"rent": 12000}) == "未命名房源"
    print("PASS provided title preserved; location/type missing cases handled")

    for field in ("has_tv",):
        candidate = fixture(SOURCE)
        candidate[field] = True
        try:
            validate_listing(candidate)
        except (TypeError, ValueError):
            pass
        else:
            raise AssertionError(f"unknown field {field} was accepted")
    print("PASS unknown schema field rejected")


if __name__ == "__main__":
    main()
