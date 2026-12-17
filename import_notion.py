"""
import_notion.py — 將 Notion CSV 匯入 RentMate SQLite 資料庫
執行方式：py -3.11 import_notion.py <CSV_PATH>
"""

import argparse
import csv
import re
import sys
import os
from pathlib import Path

# Force UTF-8 output on Windows to handle emoji in Notion titles
sys.stdout.reconfigure(encoding="utf-8")

# 確保可以 import utils
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.db import init_db, insert_listing



def parse_rent(value: str) -> int | None:
    """把 '11,500' 或 '11500' 轉成整數"""
    if not value or not value.strip():
        return None
    cleaned = re.sub(r"[,，\s元/月]", "", value.strip())
    try:
        return int(cleaned)
    except ValueError:
        return None


def parse_size(value: str) -> float | None:
    """把 '12' 或 '12.5坪' 轉成 float"""
    if not value or not value.strip():
        return None
    cleaned = re.sub(r"[坪\s]", "", value.strip())
    try:
        return float(cleaned)
    except ValueError:
        return None


def parse_equipment(多選: str) -> dict:
    """Parse only explicit equipment availability; ambiguous mentions stay unknown."""
    text = str(多選 or "").lower()
    uncertain_terms = (
        "需自備", "需要自備", "要自備", "自備", "另計", "另付",
        "額外付費", "另收費", "需租用", "需另購", "自行準備", "自行購買",
    )

    def near_equipment(term: str, equipment_terms: tuple[str, ...]) -> bool:
        return any(
            re.search(rf"{re.escape(equipment)}[^,，;；\n]{{0,8}}{re.escape(term)}", text)
            or re.search(rf"{re.escape(term)}[^,，;；\n]{{0,8}}{re.escape(equipment)}", text)
            for equipment in equipment_terms
        )

    def state(
        equipment_terms: tuple[str, ...],
        positive_terms: tuple[str, ...],
        negative_terms: tuple[str, ...],
    ):
        # Caveats win over both positive and negative wording when the same
        # equipment is marked as self-provided, extra-cost, rented, etc.
        if any(near_equipment(term, equipment_terms) for term in uncertain_terms):
            return None
        for term in negative_terms:
            start = 0
            while (index := text.find(term, start)) >= 0:
                prefix = text[max(0, index - 2):index]
                if not prefix.endswith(("不", "沒", "未")):
                    return False
                start = index + len(term)
        if any(term in text for term in positive_terms):
            return True
        return None

    return {
        "has_ac": state(
            ("冷氣",),
            ("有冷氣", "附冷氣", "附設冷氣", "房內附設冷氣", "室內附設冷氣", "提供冷氣", "包含冷氣", "含冷氣", "備有冷氣"),
            ("無冷氣", "沒有冷氣", "不含冷氣", "不提供冷氣", "不附冷氣", "不附設冷氣", "不可用冷氣", "不得使用冷氣", "冷氣不提供"),
        ),
        "has_washing_machine": state(
            ("洗衣機", "洗衣設備"),
            ("有洗衣機", "附洗衣機", "提供洗衣機", "包含洗衣機", "含洗衣機", "備有洗衣機", "有洗衣設備"),
            ("無洗衣機", "沒有洗衣機", "不含洗衣機", "不提供洗衣機", "不附洗衣機", "不得使用洗衣機", "不可使用洗衣機", "無洗衣設備"),
        ),
        "has_fridge": state(
            ("冰箱",),
            ("有冰箱", "附冰箱", "提供冰箱", "包含冰箱", "含冰箱", "備有冰箱"),
            ("無冰箱", "沒有冰箱", "不含冰箱", "不提供冰箱", "不附冰箱", "不得使用冰箱"),
        ),
        "has_internet": state(
            ("網路", "wifi", "wi-fi"),
            ("有網路", "附網路", "提供網路", "包含網路", "含網路", "有wifi", "提供wifi", "有wi-fi", "提供wi-fi"),
            ("無網路", "沒有網路", "不含網路", "不提供網路", "不附網路", "無wifi", "沒有wifi", "不提供wifi", "不得使用網路", "不能用網路", "no wifi", "no wi-fi"),
        ),
        "has_parking": state(
            ("停車位", "車位", "停車"),
            ("有停車位", "附停車位", "提供停車位", "含停車位", "有車位", "附車位", "提供車位"),
            ("無停車", "沒有停車", "不含停車", "不提供停車", "無車位", "沒有車位", "無停車位", "沒有停車位", "不附車位", "不附停車位", "不得停車", "不可停車", "不提供車位"),
        ),
        "pet_friendly": state(
            ("寵物", "養貓", "養狗"),
            ("可養寵物", "可以養寵物", "允許養寵物", "可帶寵物", "寵物友善", "可養貓", "可養狗"),
            ("不可養寵物", "不可以養寵物", "不能養寵物", "不允許養寵物", "不可帶寵物", "禁止寵物", "不接受寵物", "禁養寵物", "不可養貓", "不可養狗"),
        ),
    }


def notion_row_to_listing(row: dict) -> dict:
    """把 Notion CSV 的一列轉換成 listing dict"""
    多選 = row.get("多選", "")
    equipment = parse_equipment(多選)

    # 建物類型：從多選中找
    building_keywords = ["獨立套房", "套房", "雅房", "整層", "透天厝", "公寓", "電梯大樓", "大樓"]
    building_type = None
    for kw in building_keywords:
        if kw in 多選:
            building_type = kw
            break

    notes_parts = []
    if row.get("備註", "").strip():
        notes_parts.append(f"備註：{row['備註'].strip()}")
    if row.get("部分敘述", "").strip():
        notes_parts.append(row["部分敘述"].strip()[:300])
    if row.get("分數", "").strip():
        notes_parts.append(f"評分：{row['分數'].strip()}")

    return {
        "title":               row.get("名稱", "").strip() or None,
        "rent":                parse_rent(row.get("租金", "")),
        "size_ping":           parse_size(row.get("坪數", "")),
        "location":            row.get("地點", "").strip() or None,
        "district":            None,  # Notion 沒有行政區欄位，留空
        "floor":               row.get("樓層", "").strip() or None,
        "building_type":       building_type,
        "bedrooms":            None,
        "bathrooms":           None,
        **equipment,
        "gender_restriction":  None,
        "deposit":             None,
        "utilities":           None,
        "near_mrt":            None,
        "near_school":         None,
        "contact":             None,
        "notes":               "\n".join(notes_parts) if notes_parts else None,
        "raw_text":            row.get("部分敘述", "").strip(),
        "source_url":          row.get("網址", "").strip() or "",
        "confidence":          {},
    }


def main(csv_path: str | Path) -> None:
    csv_file = Path(csv_path).expanduser()
    if not csv_file.is_file():
        raise FileNotFoundError(f"CSV file not found: {csv_file}")

    with csv_file.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    init_db()
    imported = 0
    skipped = 0
    print(f"Read {len(rows)} CSV rows; starting import...")

    for i, row in enumerate(rows):
        title = row.get("名稱", "").strip()
        if not title:
            skipped += 1
            continue

        listing = notion_row_to_listing(row)
        listing_id = insert_listing(listing)
        imported += 1
        print(f"  [{i+1:>3}] OK ID={listing_id}: {listing['title'][:40]}")

    print(f"\n完成！匯入 {imported} 筆，略過 {skipped} 筆空白資料。")
    print("現在可以打開 http://localhost:8501 查看比較表格。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Import a local Notion CSV into RentMate SQLite.")
    parser.add_argument("csv_path", type=Path, help="Path to the local Notion export CSV")
    main(parser.parse_args().csv_path)
