import os
import re
import json
import warnings
from google import genai
from dotenv import load_dotenv
from utils.listing_schema import validate_listing, comparison_context

load_dotenv()


def _parse_json_response(raw: str) -> dict:
    """
    Robustly extract and parse JSON from an LLM response.
    Handles: plain JSON, ```json ... ```, ``` ... ```, extra whitespace/newlines.
    """
    raw = raw.strip()

    # Try extracting from markdown code block first
    match = re.search(r"```(?:json)?\s*([\s\S]*?)```", raw)
    if match:
        raw = match.group(1).strip()

    # Try direct parse
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # Find the first { ... } block as fallback
        match = re.search(r"\{[\s\S]*\}", raw)
        if match:
            return json.loads(match.group(0))
        raise ValueError(f"無法從 AI 回應中解析 JSON。原始回應：\n{raw[:300]}")

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL = "gemini-3.6-flash"

EXTRACT_PROMPT = """你是一個租屋資訊擷取助理。請從以下租屋貼文或網頁文字中，擷取房屋資訊並以 JSON 格式回傳。

【重要規則】
1. 只能擷取原文中**明確提到**的資訊，不可自行推測或補充。
2. 原文未提到的欄位，一律填入 null，不可填入猜測值。
3. 設備及寵物欄位：原文明確表示有才填 true，明確表示沒有才填 false，未提及或無法確認填 null；不可將「可接受學生入住」等房客條件推斷為 pet_friendly。
4. district 填入原文明確提到的行政區（如「中山區」）；location 填入原文明確提到的路段、巷弄或地標位置描述（如「民權東路二段附近」），即使沒有門牌號碼也要保留原文位置描述，不得自行補上原文未出現的縣市名稱。
5. notes 用於保留沒有專屬欄位的明確租屋資訊（例如電視、家具、採光、周邊機能、入住條件、公共衛浴共用等），請完全逐字複製原文子句並以「；」分隔，不得自行加上標籤（如「家具：」）、改寫、總結或省略字詞；無相關資訊時填 null。
   - 正確範例：附床、衣櫃及書桌；採光不錯；附近有超商及公車站；可接受學生入住；公共衛浴與其他房客共用
   - 錯誤範例（禁止）：床、衣櫃、書桌；採光良好；附近生活機能方便；共用公共衛浴
6. 不得根據常識、地名、房型或其他欄位推測任何房屋資訊；原文沒有標題時 title 填 null。
7. confidence 只記錄原文支持的判斷；無法評估的欄位可省略，不可捏造信心值。

【回傳 JSON 格式】
{
  "title": null,
  "rent": null,
  "size_ping": null,
  "location": null,
  "district": null,
  "floor": null,
  "building_type": null,
  "bedrooms": null,
  "bathrooms": null,
  "has_ac": null,
  "has_washing_machine": null,
  "has_fridge": null,
  "has_internet": null,
  "has_parking": null,
  "pet_friendly": null,
  "gender_restriction": null,
  "deposit": null,
  "utilities": null,
  "near_mrt": null,
  "near_school": null,
  "contact": null,
  "notes": null,
  "confidence": null
}

上例所有 null 都是資料的實際 JSON null；有明確依據時才填入正確型別的值。
confidence 可使用例如 {"rent": "high"} 的部分欄位物件，或在沒有依據時使用 null。
confidence 只可使用這些欄位名稱：
title, rent, size_ping, location, district, floor, building_type, bedrooms,
bathrooms, has_ac, has_washing_machine, has_fridge, has_internet,
has_parking, pet_friendly, gender_restriction, deposit, utilities, near_mrt,
near_school, contact, notes。
confidence 的值只能是 high、medium、low、not_mentioned。

【待分析的租屋文字】
{text}

請直接回傳 JSON，不要有任何說明文字或 markdown 格式。"""


SCHEMA_GUARDRAIL = (
    "\u50c5\u8f38\u51fa\u65e2\u6709 Schema \u6b04\u4f4d\u3002"
    "\u96fb\u8996\u7b49\u5c1a\u672a\u7d0d\u5165 Schema \u7684\u8cc7\u8a0a\u8acb\u653e\u5165 notes\uff1b"
    "\u82e5\u539f\u6587\u63d0\u5230\u96fb\u8996\uff0cnotes \u5fc5\u9808\u4fdd\u7559\u9023\u7e8c\u539f\u6587\u8a5e\u300c\u96fb\u8996\u300d\uff0c\u4e0d\u53ef\u7559\u70ba null\u3002"
    "\u4e0d\u5f97\u81ea\u884c\u65b0\u589e has_tv \u7b49\u6b04\u4f4d\u3002"
)

COMPARE_PROMPT = """你是一個租屋比較分析助理。請根據以下房源資料，回答使用者的問題。

資料中的 null 表示原文未提及或無法確認，不代表沒有。不得把 null 解讀為 false，
也不得根據常識補出房屋資訊；比較時請明確指出資料不足之處。

【房源資料】
{listings_json}

【使用者問題】
{question}

請用繁體中文回答，條列說明，並在分析中清楚指出是哪一筆物件（用標題或 ID 區分）。
如果問題涉及比較，請給出明確推薦並說明理由。"""


def extract_listing(text: str) -> dict:
    """
    Call Gemini to extract structured listing info from raw text.
    Returns parsed dict or raises exception.
    """
    prompt = EXTRACT_PROMPT.replace("{text}", text[:5000]) + "\n\n" + SCHEMA_GUARDRAIL

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
    )

    raw = response.text
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("Gemini 沒有回傳可解析的房源 JSON。")
    try:
        return validate_listing(_parse_json_response(raw))
    except Exception as e:
        raise ValueError(f"Gemini 房源資料驗證失敗：{e}") from e



def answer_question(listings: list[dict], question: str) -> str:
    """
    Deprecated legacy Q&A helper that directly uses Gemini for some questions.

    The production UI now uses MCP + Orchestrator + Provider Router. New
    features must not call this function; use the routed production flow.
    """
    warnings.warn(
        "utils.llm.answer_question() is deprecated; use the MCP Orchestrator "
        "and Provider Router for new features.",
        DeprecationWarning,
        stacklevel=2,
    )

    q = question.strip().replace(" ", "")

    # 1. Find the cheapest listing without calling Gemini
    if any(word in q for word in ["最便宜", "最低租金", "租金最低", "月租最低"]):

        valid_listings = []

        for listing in listings:
            try:
                rent = float(listing.get("rent"))
                if rent > 0:
                    valid_listings.append((listing, rent))
            except (TypeError, ValueError):
                continue

        if not valid_listings:
            return "目前沒有足夠的租金資料可以比較。"

        lowest_rent = min(rent for _, rent in valid_listings)

        cheapest = [
            listing for listing, rent in valid_listings
            if rent == lowest_rent
        ]

        results = ["目前租金最低的房源："]

        for listing in cheapest:
            title = listing.get("title") or "未命名物件"
            location = listing.get("location") or "未提供"
            listing_id = listing.get("id", "—")

            results.append(
                f"- **{title}**（ID：{listing_id}）\n"
                f"  - 月租：{lowest_rent:,.0f} 元\n"
                f"  - 地點：{location}"
            )

        results.append(
            "\n以上結果依照已儲存的房源租金計算。"
        )

        return "\n".join(results)

    # 寵物友善房源：直接由 Python 篩選
    if any(word in q for word in ["寵物", "養寵物"]):
        pet_listings = [
            l for l in listings
            if l.get("pet_friendly") in (True, 1, "1")
        ]

        if not pet_listings:
            return "目前沒有找到明確標註可養寵物的房源。"

        results = ["目前可養寵物的房源："]

        for listing in pet_listings:
            title = listing.get("title") or "未命名物件"
            rent = listing.get("rent") or "未提供"
            location = listing.get("location") or "未提供"

            results.append(
                f"- **{title}**（ID：{listing.get('id', '—')}）\n"
                f"  - 月租：{rent} 元\n"
                f"  - 地點：{location}"
            )

        return "\n".join(results)

    # 租金上限篩選
    rent_match = re.search(
        r"(?:低於|不到|不超過|不高於|以下|以內|小於)\s*(\d[\d,]*)\s*元?",
        question
    )

    if rent_match:
        max_rent = int(rent_match.group(1).replace(",", ""))

        matched = []
        for l in listings:
            try:
                rent = float(l.get("rent"))
                if 0 < rent <= max_rent:
                    matched.append(l)
            except (TypeError, ValueError):
                continue

        if not matched:
            return f"目前沒有找到月租 {max_rent:,} 元以下的房源。"

        results = [f"月租 {max_rent:,} 元以下的房源："]

        for l in matched:
            results.append(
                f"- **{l.get('title') or '未命名物件'}** "
                f"（ID：{l.get('id', '—')}）\n"
                f"  - 月租：{l.get('rent'):,} 元\n"
                f"  - 地點：{l.get('location') or '未提供'}"
            )

        return "\n".join(results)

    # 坪數篩選
    ping_match = re.search(
        r"(?:至少|大於|超過|高於|以上|不低於|不小於|小於|低於|以下|不超過)\s*(\d+(?:\.\d+)?)\s*坪",
        question
    )

    if ping_match:
        number = float(ping_match.group(1))
        keyword = ping_match.group(0)

        is_min = any(
            word in keyword
            for word in ["至少", "大於", "超過", "高於", "以上", "不低於", "不小於"]
        )

        matched = []

        for l in listings:
            try:
                size = float(l.get("size_ping"))
                if (is_min and size >= number) or (not is_min and size <= number):
                    matched.append(l)
            except (TypeError, ValueError):
                continue

        condition = "以上" if is_min else "以下"

        if not matched:
            return f"目前沒有找到 {number:g} 坪{condition}的房源。"

        results = [f"{number:g} 坪{condition}的房源："]

        for l in matched:
            results.append(
                f"- **{l.get('title') or '未命名物件'}** "
                f"（ID：{l.get('id', '—')}）\n"
                f"  - 坪數：{l.get('size_ping') or '未提供'} 坪\n"
                f"  - 月租：{l.get('rent') or '未提供'} 元\n"
                f"  - 地點：{l.get('location') or '未提供'}"
            )

        return "\n".join(results)

    # 2. Other questions continue to use Gemini
    simplified = []

    for l in listings:
        simplified.append(comparison_context(l))

    prompt = COMPARE_PROMPT.format(
        listings_json=json.dumps(
            simplified,
            ensure_ascii=False,
            indent=2
        ),
        question=question,
    )

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
    )

    return response.text
