"""
RentMate — Main Streamlit Application
AI-powered rental listing aggregator and comparison tool
"""

import asyncio
import logging
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
_INTAKE_LOGGER = logging.getLogger("rentmate.listing_intake")
load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)


def _run_async_safely(coroutine):
    """Run MCP async work in a short-lived loop, even if Streamlit has a loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coroutine)
    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(asyncio.run, coroutine).result()


def _log_listing_exception(exc: Exception, default_stage: str) -> None:
    """Log exception type and traceback frames only; never log prompts or values."""
    stage = getattr(exc, "stage", default_stage)
    error_type = getattr(exc, "cause_type", type(exc).__name__)
    frame_groups = []
    current: BaseException | None = exc
    visited: set[int] = set()
    while current is not None and id(current) not in visited:
        visited.add(id(current))
        if current.__traceback__ is not None:
            frame_groups.extend(traceback.format_tb(current.__traceback__))
        current = current.__cause__ or current.__context__
    _INTAKE_LOGGER.error(
        "Listing intake failed stage=%s error_type=%s\nTraceback frames (exception messages omitted):\n%s",
        stage,
        error_type,
        "".join(frame_groups),
    )


def _evidence_summaries(evidence):
    summaries = []
    for item in evidence:
        result = item.get("result", {})
        if isinstance(result.get("listings"), list):
            summary = f"房源 {len(result['listings'])} 筆（總數 {result.get('total', '?')}）"
        elif isinstance(result.get("results"), list):
            docs = result["results"]
            references = [doc.get("title") or doc.get("document_id") for doc in docs if doc.get("title") or doc.get("document_id")]
            summary = "知識文件：" + "、".join(references)
        elif result.get("listing"):
            listing = result["listing"]
            summary = f"房源 ID {listing.get('id', result.get('requested_id', ''))}"
        elif result.get("document"):
            doc = result["document"]
            summary = f"知識文件：{doc.get('title', doc.get('document_id', ''))}"
        else:
            summary = item.get("tool", "MCP 結果")
        summaries.append({
            "server": item.get("server"),
            "tool": item.get("tool"),
            "summary": summary,
        })
    return summaries


def _render_verified_result(result):
    status = result.get("status", "needs_review")
    if status == "verified":
        st.success("回答已通過資料驗證")
    else:
        st.info("部分內容仍需要進一步確認；這不代表回答完全錯誤。")

    warnings = [warning for warning in result.get("warnings", []) if warning]
    if warnings:
        with st.container(border=True):
            st.markdown("**需要留意**")
            for warning in warnings:
                st.caption(warning)

    evidence = result.get("evidence", [])
    knowledge_sources = []
    for item in evidence:
        summary = str(item.get("summary") or "")
        if summary.startswith("知識文件："):
            names = summary[len("知識文件："):].replace("、", ",").split(",")
            knowledge_sources.extend(name.strip() for name in names if name.strip())
        elif item.get("server") in {"rental_knowledge", "rentmate-knowledge"}:
            name = summary.replace("知識文件：", "").strip()
            if name:
                knowledge_sources.append(name)
    knowledge_sources = list(dict.fromkeys(knowledge_sources))
    if knowledge_sources:
        with st.expander("引用來源", expanded=False):
            for name in knowledge_sources:
                st.markdown(f"- {name}")

    technical_items = []
    provider = result.get("provider")
    if provider:
        route = "fallback" if result.get("fallback_used") else "primary"
        technical_items.append(f"Provider：{provider}（{route}）")
    usage = result.get("usage")
    if isinstance(usage, dict) and any(usage.get(key) is not None for key in ("input_tokens", "output_tokens", "total_tokens")):
        technical_items.append(
            f"Tokens：input {usage.get('input_tokens', 0)} / "
            f"output {usage.get('output_tokens', 0)} / total {usage.get('total_tokens', 0)}"
        )
    if result.get("duration_seconds") is not None:
        technical_items.append(f"Duration：{result['duration_seconds']} sec")
    if result.get("estimated_cost_usd") is not None:
        technical_items.append(f"Estimated API cost：US${result['estimated_cost_usd']:.8f}")
    technical_items.append(f"Verification：{status}")

    calls = result.get("tool_calls", [])
    if technical_items or evidence or calls:
        with st.expander("技術與執行資訊", expanded=False):
            for item in technical_items:
                st.caption(item)
            if evidence:
                st.markdown("**查詢依據**")
                for item in evidence:
                    st.write(f"{item.get('server')} · {item.get('tool')}：{item.get('summary')}")
            if calls:
                st.markdown("**MCP Tool Calls**")
                for call in calls:
                    st.markdown(f"**{call.get('server')} · {call.get('tool')}** — {call.get('status')}")
                    arguments = call.get("arguments")
                    if arguments is not None:
                        st.json(arguments)
                    if call.get("result_summary"):
                        st.caption(call["result_summary"])

# Must be first Streamlit call
st.set_page_config(
    page_title="RentMate — AI 租屋比較助理",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

from utils.db import ensure_db_initialized
from utils.listing_schema import EQUIPMENT_LABELS, equipment_display

LISTING_FIELD_LABELS = {
    "title": "標題",
    "rent": "月租",
    "size_ping": "坪數",
    "location": "地點",
    "district": "行政區",
    "floor": "樓層",
    "building_type": "建物型態",
    "bedrooms": "房數",
    "bathrooms": "衛浴數",
    "has_ac": "冷氣",
    "has_washing_machine": "洗衣機",
    "has_fridge": "冰箱",
    "has_internet": "網路",
    "has_parking": "停車位",
    "pet_friendly": "可養寵物",
    "gender_restriction": "性別限制",
    "deposit": "押金",
    "utilities": "水電費",
    "near_mrt": "近捷運",
    "near_school": "近學校",
    "contact": "聯絡方式",
    "notes": "備註",
    "raw_text": "原始貼文",
    "source_url": "來源網址",
    "confidence": "信心值",
}


def _display_value(value, suffix: str = "") -> str:
    if value is None or value == "":
        return "未提及"
    return f"{value}{suffix}"


def _render_listing_preview_card(preview: dict) -> None:
    """Render a human-readable Chinese preview card with technical JSON collapsed."""
    status = preview.get("status", "needs_review")
    listing = preview.get("listing", {}) or {}

    if status == "verified":
        st.success("✅ 原文驗證通過：以下欄位皆有原文依據，請確認後新增。")
    elif status == "rejected":
        st.error("❌ 驗證未通過：資料格式不符合規範，無法儲存。")
    else:
        st.warning("⚠️ 需人工複查：部分欄位無法從原文確認，請核對後再新增。")

    if listing:
        rent_val = listing.get("rent")
        size_val = listing.get("size_ping")
        rent_str = f"${int(rent_val):,} / 月" if rent_val is not None else "未提及"
        size_str = f"{size_val:g} 坪" if size_val is not None else "未提及"

        with st.container(border=True):
            st.markdown(f"#### {listing.get('title') or '未命名房源'}")
            m_col1, m_col2, m_col3, m_col4 = st.columns(4)
            m_col1.metric("月租", rent_str)
            m_col2.metric("坪數", size_str)
            m_col3.metric("押金", _display_value(listing.get("deposit")))
            m_col4.metric("水電", _display_value(listing.get("utilities")))

            info_col1, info_col2 = st.columns(2)
            with info_col1:
                st.markdown(
                    f"- **地點**：{_display_value(listing.get('location'))}\n"
                    f"- **行政區**：{_display_value(listing.get('district'))}\n"
                    f"- **近捷運**：{_display_value(listing.get('near_mrt'))}\n"
                    f"- **近學校**：{_display_value(listing.get('near_school'))}\n"
                    f"- **聯絡方式**：{_display_value(listing.get('contact'))}"
                )
            with info_col2:
                rooms = []
                if listing.get("bedrooms") is not None:
                    rooms.append(f"{listing['bedrooms']} 房")
                if listing.get("bathrooms") is not None:
                    rooms.append(f"{listing['bathrooms']} 衛")
                room_str = " / ".join(rooms) if rooms else "未提及"
                st.markdown(
                    f"- **樓層**：{_display_value(listing.get('floor'))}\n"
                    f"- **建物型態**：{_display_value(listing.get('building_type'))}\n"
                    f"- **房衛配置**：{room_str}\n"
                    f"- **性別限制**：{_display_value(listing.get('gender_restriction'))}\n"
                    f"- **備註**：{_display_value(listing.get('notes'))}"
                )

            st.markdown("**設備與條件**")
            eq_cols = st.columns(len(EQUIPMENT_LABELS))
            for col, (field, label) in zip(eq_cols, EQUIPMENT_LABELS.items()):
                col.markdown(f"**{label}**：{equipment_display(listing.get(field))}")

    for warning in preview.get("warnings", []):
        st.warning(warning)

    if preview.get("evidence"):
        with st.expander("📄 欄位原文依據", expanded=False):
            for item in preview["evidence"]:
                field_key = item.get("field", "")
                field_label = LISTING_FIELD_LABELS.get(field_key, field_key)
                st.write(f"**{field_label}**：{item.get('source_quote')}")

    with st.expander("🔧 技術與驗證明細（JSON / 原文 / 信心值）", expanded=False):
        st.caption(f"Extraction Verification：{status}")
        st.json(listing)

# Read-only schema check on reruns; initialize only when DB/table is absent.
ensure_db_initialized()

st.markdown(
    """
    <style>
    [data-testid="stMetric"] {
        border: 1px solid #dce5e3;
        border-radius: 10px;
        padding: 14px 16px;
        background: #fbfcfc;
    }
    [data-testid="stMetricLabel"] {
        color: #52605d;
    }
    [data-testid="stMetricValue"] {
        color: #1f5f5a;
    }
    button[kind="primary"],
    [data-testid="stBaseButton-primary"] {
        background-color: #2f7f78;
        border-color: #2f7f78;
    }
    button[kind="primary"]:hover,
    [data-testid="stBaseButton-primary"]:hover {
        background-color: #276a65;
        border-color: #276a65;
    }
    [data-testid="stBaseButton-secondary"] {
        background-color: #ffffff;
        border-color: #d1d9d7;
        color: #374151;
    }
    [data-testid="stBaseButton-secondary"]:hover {
        background-color: #f5f7f7;
        border-color: #9ca9a6;
        color: #1f2937;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Sidebar Navigation ──────────────────────────────────────────────────────
st.sidebar.title("RentMate")
st.sidebar.caption("個人租屋比較工具")
st.sidebar.markdown("---")

pages = {
    "首頁": "home",
    "新增房源": "add",
    "比較表格": "compare",
    "AI 問答": "chat",
}

if "page" not in st.session_state:
    st.session_state.page = "home"

for label, key in pages.items():
    if st.sidebar.button(
        label,
        use_container_width=True,
        key=f"nav_{key}",
        type="primary" if st.session_state.page == key else "secondary",
    ):
        st.session_state.page = key

# ── Page Routing ────────────────────────────────────────────────────────────
page = st.session_state.page

if page == "home":
    from utils.db import get_all_listings

    st.title("讓租屋資訊比較得更快")
    st.write("整理房源、比較條件，找到適合自己的租屋選擇。")

    if st.button("＋ 新增房源", key="home_add_primary", type="primary"):
        st.session_state.page = "add"
        st.rerun()

    st.write("")

    listings = get_all_listings()
    valid_rents = []
    for listing in listings:
        rent = listing.get("rent")
        if isinstance(rent, (int, float)) and not isinstance(rent, bool) and rent > 0:
            valid_rents.append(rent)

    stat_col1, stat_col2, stat_col3 = st.columns(3)
    stat_col1.metric("已收錄房源", f"{len(listings)} 筆")
    if valid_rents:
        stat_col2.metric("平均月租", f"${round(sum(valid_rents) / len(valid_rents)):,.0f}")
        stat_col3.metric("最低月租", f"${min(valid_rents):,.0f}")
    else:
        stat_col2.metric("平均月租", "—")
        stat_col3.metric("最低月租", "—")

    st.write("")
    st.subheader("快速操作")
    quick_col1, quick_col2, quick_col3 = st.columns(3)

    with quick_col1:
        with st.container(border=True):
            st.markdown("**新增房源**")
            st.write("AI 擷取租屋資訊")
            if st.button("前往新增房源", key="home_quick_add", use_container_width=True):
                st.session_state.page = "add"
                st.rerun()

    with quick_col2:
        with st.container(border=True):
            st.markdown("**比較房源**")
            st.write("查看租金與設備")
            if st.button("前往比較房源", key="home_quick_compare", use_container_width=True):
                st.session_state.page = "compare"
                st.rerun()

    with quick_col3:
        with st.container(border=True):
            st.markdown("**AI 問答**")
            st.write("詢問租屋問題")
            if st.button("前往 AI 問答", key="home_quick_chat", use_container_width=True):
                st.session_state.page = "chat"
                st.rerun()

elif page == "add":
    st.title("➕ 新增房源")
    st.caption("貼上租屋貼文或廣告文字，AI 擷取並驗證後，經你確認才會新增。")

    if "pending_listing_preview" not in st.session_state:
        st.session_state.pending_listing_preview = None

    tab_text, tab_url = st.tabs(["📝 貼文字（推薦）", "🔗 從網址匯入（支援有限）"])

    with tab_text:
        text_input = st.text_area(
            "貼上租屋貼文或廣告文字",
            height=250,
            placeholder="例如：\n台大附近 雙人套房 月租12000\n三樓/五樓 含水電 有冷氣冰箱洗衣機\n近公館捷運站步行8分 不得養寵物..."
        )
        if st.button("🤖 AI 分析", key="btn_text", type="primary") and text_input:
            st.session_state.pending_listing_preview = None
            from services.listing_intake import prepare_listing_preview

            with st.spinner("AI 擷取及欄位驗證中..."):
                try:
                    st.session_state.pending_listing_preview = prepare_listing_preview(text_input)
                except Exception as exc:
                    _log_listing_exception(exc, "extraction_or_verification")
                    st.error("AI 擷取或驗證失敗，資料尚未寫入。請檢查原文後重試。")

    with tab_url:
        st.warning(
            "⚠️ 注意：591 等需要登入或 JavaScript 動態渲染的平台無法直接爬取。"
            "若讀取失敗，請改用「📝 貼文字（推薦）」頁籤貼上文字。"
        )
        url_input = st.text_input("租屋網址", placeholder="https://...")
        if st.button("🔍 讀取並分析", key="btn_url") and url_input:
            st.session_state.pending_listing_preview = None
            from utils.scraper import scrape_url
            from services.listing_intake import prepare_listing_preview

            with st.spinner("正在讀取網頁..."):
                try:
                    result = scrape_url(url_input)
                except Exception as exc:
                    _log_listing_exception(exc, "scraping")
                    result = {"success": False, "error": "網頁讀取失敗，請檢查網址或改貼文字。"}

            if not result.get("success"):
                st.error(f"❌ {result.get('error', '網頁讀取失敗。')}")
            else:
                st.success("✅ 網頁讀取成功，正在 AI 分析...")
                with st.spinner("AI 擷取及欄位驗證中..."):
                    try:
                        st.session_state.pending_listing_preview = prepare_listing_preview(
                            result["text"], source_url=url_input
                        )
                    except Exception as exc:
                        _log_listing_exception(exc, "extraction_or_verification")
                        st.error("AI 擷取或驗證失敗，資料尚未寫入。請稍後重試。")

    preview = st.session_state.pending_listing_preview
    if preview:
        st.divider()
        st.subheader("房源擷取預覽")
        _render_listing_preview_card(preview)

        save_col, cancel_col = st.columns(2)
        with save_col:
            confirm_save = st.button(
                "✅ 確認並新增房源",
                key="btn_confirm_listing",
                type="primary",
                disabled=preview.get("status") == "rejected",
            )
        with cancel_col:
            cancel_preview = st.button("取消此次預覽", key="btn_cancel_listing")

        if confirm_save:
            from services.listing_intake import insert_confirmed_listing

            try:
                listing_id = insert_confirmed_listing(preview, confirmed=True)
                st.session_state.pending_listing_preview = None
                st.success(f"✅ 已依你的確認新增房源（ID: {listing_id}）。")
            except Exception:
                st.error("新增失敗；請檢查預覽欄位及 Schema 驗證訊息。")
        elif cancel_preview:
            st.session_state.pending_listing_preview = None
            st.info("已取消預覽，沒有新增房源。")

elif page == "compare":
    st.title("📊 房源比較表格")

    from utils.db import get_all_listings, delete_listing
    import pandas as pd

    listings = get_all_listings()

    if not listings:
        st.info("還沒有任何房源。請先到「新增房源」頁面新增物件。")
    else:
        # Build display dataframe with key decision fields ordered first
        rows = []
        for l in listings:
            rent_val = l.get("rent")
            size_val = l.get("size_ping")
            rows.append({
                "ID": l["id"],
                "標題": l.get("title") or "—",
                "月租": f"${int(rent_val):,}" if rent_val is not None else "—",
                "坪數": f"{size_val:g} 坪" if size_val is not None else "—",
                "地點": l.get("location") or "—",
                "行政區": l.get("district") or "—",
                "捷運": l.get("near_mrt") or "—",
                "樓層": l.get("floor") or "—",
                "建物型態": l.get("building_type") or "—",
                "押金": l.get("deposit") or "—",
                **{label: equipment_display(l.get(field)) for field, label in EQUIPMENT_LABELS.items()},
            })

        df = pd.DataFrame(rows)

        # Filters
        with st.expander("🔍 篩選條件", expanded=True):
            max_rent = st.number_input("最高月租（0 表示不限）", min_value=0, value=0, step=1000)

            f_col1, f_col2, f_col3 = st.columns(3)
            with f_col1:
                need_ac = st.checkbox("有冷氣")
                need_washer = st.checkbox("有洗衣機")
            with f_col2:
                need_fridge = st.checkbox("有冰箱")
                need_internet = st.checkbox("有網路")
            with f_col3:
                need_parking = st.checkbox("有停車位")
                need_pet = st.checkbox("可養寵物")

            filtered = listings
            if max_rent > 0:
                filtered = [l for l in filtered if l.get("rent") and l["rent"] <= max_rent]
            for checked, field in (
                (need_ac, "has_ac"),
                (need_washer, "has_washing_machine"),
                (need_fridge, "has_fridge"),
                (need_internet, "has_internet"),
                (need_parking, "has_parking"),
                (need_pet, "pet_friendly"),
            ):
                if checked:
                    filtered = [l for l in filtered if l.get(field)]

            st.caption(f"符合條件：{len(filtered)} / {len(listings)} 筆")
            display_ids = {l["id"] for l in filtered}
            df = df[df["ID"].isin(display_ids)]

        if df.empty:
            st.info("沒有符合目前篩選條件的房源，請放寬條件後再試。")
        else:
            column_config = {
                "ID": st.column_config.NumberColumn("ID", width=55),
                "標題": st.column_config.TextColumn("標題", width=220),
                "月租": st.column_config.TextColumn("月租", width=95),
                "坪數": st.column_config.TextColumn("坪數", width=80),
                "地點": st.column_config.TextColumn("地點", width=165),
                "行政區": st.column_config.TextColumn("行政區", width=90),
                "捷運": st.column_config.TextColumn("捷運", width=120),
                "樓層": st.column_config.TextColumn("樓層", width=65),
                "建物型態": st.column_config.TextColumn("建物型態", width=90),
                "押金": st.column_config.TextColumn("押金", width=90),
                **{label: st.column_config.TextColumn(label, width=68) for label in EQUIPMENT_LABELS.values()},
            }
            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True,
                column_config=column_config,
            )

        # Delete listing with a persistent two-step confirmation.
        st.divider()
        st.subheader("刪除房源")
        if "pending_delete_id" not in st.session_state:
            st.session_state.pending_delete_id = None

        del_id = st.number_input(
            "輸入欲刪除的房源 ID",
            min_value=1,
            step=1,
            disabled=st.session_state.pending_delete_id is not None,
        )
        if st.button("刪除房源", key="btn_delete"):
            selected_id = int(del_id)
            if any(int(listing["id"]) == selected_id for listing in listings):
                st.session_state.pending_delete_id = selected_id
            else:
                st.warning(f"找不到房源 ID {selected_id}。")

        pending_delete_id = st.session_state.pending_delete_id
        if pending_delete_id is not None:
            st.error(f"危險操作：確定要刪除房源 ID {pending_delete_id} 嗎？此操作無法復原，請於下方確認。")
            confirm_col, cancel_col = st.columns(2)
            with confirm_col:
                confirm_delete = st.button("確認刪除", key="btn_confirm_delete", type="primary")
            with cancel_col:
                cancel_delete = st.button("取消刪除", key="btn_cancel_delete")

            if confirm_delete:
                delete_listing(pending_delete_id)
                st.session_state.pending_delete_id = None
                st.success(f"已刪除房源 ID {pending_delete_id}。")
                st.rerun()
            elif cancel_delete:
                st.session_state.pending_delete_id = None
                st.info("已取消刪除，房源資料維持不變。")
                st.rerun()

elif page == "chat":
    st.title("AI 租屋助理")
    st.write("詢問房源條件、比較租屋選擇，或了解租屋相關知識。")

    st.markdown(
        """
        <style>
        [data-testid="stChatMessage"] {
            border: 1px solid #e3e9e7;
            border-radius: 12px;
            margin-bottom: 8px;
        }
        [data-testid="stChatInput"] textarea {
            border-radius: 10px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    from google import genai
    from openai import OpenAI
    from services.mcp_client import RentMateMCPClient
    from services.provider_router import run_with_provider_fallback

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    if not st.session_state.chat_history:
        st.markdown("<br>", unsafe_allow_html=True)
        st.subheader("有什麼租屋問題想了解？")
        suggestion_col1, suggestion_col2, suggestion_col3 = st.columns(3)
        suggestions = [
            ("哪間房源的租金最低？", "chat_suggestion_rent"),
            ("有哪些房源有洗衣機？", "chat_suggestion_washer"),
            ("租屋簽約時有哪些注意事項？", "chat_suggestion_signing"),
        ]
        for col, (suggestion, key) in zip((suggestion_col1, suggestion_col2, suggestion_col3), suggestions):
            with col:
                if st.button(suggestion, key=key, use_container_width=True):
                    st.session_state.pending_chat_question = suggestion
                    st.rerun()

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("verified_result"):
                _render_verified_result(msg["verified_result"])

    prompt = st.chat_input("例如：哪間房源租金最低？或有哪些房源有洗衣機？")
    pending_question = st.session_state.pop("pending_chat_question", None)
    question = pending_question or prompt
    if question:
        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("正在整理房源資料與分析問題…"):
                try:
                    openai_client = OpenAI(max_retries=0, timeout=30.0)
                    try:
                        async def _ask_with_mcp():
                            async with RentMateMCPClient() as mcp_clients:
                                return await run_with_provider_fallback(
                                    question, mcp_clients, openai_client,
                                    gemini_client_factory=genai.Client
                                )

                        verified = _run_async_safely(_ask_with_mcp())
                    finally:
                        openai_client.close()
                    answer = verified.get("answer") or "目前沒有可顯示的回答。"
                    st.markdown(answer)
                    display_result = {
                        "status": verified.get("status", "needs_review"),
                        "warnings": verified.get("warnings", []),
                        "tool_calls": verified.get("tool_calls", []),
                        "evidence": _evidence_summaries(verified.get("evidence", [])),
                        "provider": verified.get("provider", "Gemini"),
                        "fallback_used": verified.get("fallback_used", False),
                        "usage": verified.get("usage"),
                        "estimated_cost_usd": verified.get("estimated_cost_usd"),
                        "duration_seconds": verified.get("duration_seconds"),
                    }
                    _render_verified_result(display_result)
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer,
                        "verified_result": display_result,
                    })
                except Exception:
                    err_msg = "問答服務目前無法完成，請稍後再試。"
                    st.error(err_msg)
                    failure_result = {
                        "status": "needs_review",
                        "warnings": ["AI 或 MCP 問答流程未能完成；未取得可驗證的回答。"],
                        "tool_calls": [],
                        "evidence": [],
                    }
                    _render_verified_result(failure_result)
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": err_msg,
                        "verified_result": failure_result,
                    })

    if st.session_state.chat_history:
        if st.button("清除對話紀錄"):
            st.session_state.chat_history = []
            st.rerun()
