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
            summary = "知識文件：" + ", ".join(doc.get("title", doc.get("document_id", "")) for doc in docs)
        elif result.get("listing"):
            listing = result["listing"]
            summary = f"房源 ID {listing.get('id', result.get('requested_id', ''))}"
        elif result.get("document"):
            doc = result["document"]
            summary = f"知識文件：{doc.get('title', doc.get('document_id', ''))}"
        else:
            summary = item.get("tool", "MCP 結果")
        summaries.append({"server": item.get("server"), "tool": item.get("tool"), "summary": summary})
    return summaries


def _render_verified_result(result):
    status = result.get("status", "needs_review")
    provider = result.get("provider")
    if provider:
        route = "fallback" if result.get("fallback_used") else "primary"
        st.caption(f"Provider: {provider} ({route})")
    usage = result.get("usage")
    if isinstance(usage, dict):
        st.caption(
            f"Tokens: input {usage.get('input_tokens', 0)} / "
            f"output {usage.get('output_tokens', 0)} / total {usage.get('total_tokens', 0)}"
        )
    if result.get("duration_seconds") is not None:
        st.caption(f"Duration: {result['duration_seconds']} sec")
    if result.get("estimated_cost_usd") is not None:
        st.caption(f"Estimated API cost: US${result['estimated_cost_usd']:.8f}")
    st.caption(f"Verified Result：{status}")
    for warning in result.get("warnings", []):
        st.warning(warning)
    evidence = result.get("evidence", [])
    if evidence:
        with st.expander("查詢依據"):
            for item in evidence:
                st.write(f"{item.get('server')} · {item.get('tool')}：{item.get('summary')}")
    calls = result.get("tool_calls", [])
    if calls:
        with st.expander("MCP Tool 呼叫紀錄"):
            for call in calls:
                st.markdown(
                    f"**{call.get('server')} · {call.get('tool')}** — {call.get('status')}"
                )
                st.json(call.get("arguments", {}))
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

# Read-only schema check on reruns; initialize only when DB/table is absent.
ensure_db_initialized()

# ── Sidebar Navigation ──────────────────────────────────────────────────────
st.sidebar.title("🏠 RentMate")
st.sidebar.caption("AI 租屋資訊整合與比較助理")
st.sidebar.markdown("---")

pages = {
    "🏠 首頁": "home",
    "➕ 新增房源": "add",
    "📊 比較表格": "compare",
    "💬 AI 問答": "chat",
}

if "page" not in st.session_state:
    st.session_state.page = "home"

for label, key in pages.items():
    if st.sidebar.button(label, use_container_width=True, key=f"nav_{key}"):
        st.session_state.page = key

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**使用流程**\n\n"
    "1. 新增房源（貼網址或文字）\n"
    "2. 查看比較表格\n"
    "3. 用 AI 問答分析\n"
)

# ── Page Routing ────────────────────────────────────────────────────────────
page = st.session_state.page

if page == "home":
    st.title("🏠 RentMate")
    st.subheader("AI 驅動的租屋資訊整合與比較助理")
    st.markdown("""
    ### 你的問題
    你是否曾花大量時間在各平台找房，卻要手動建表格比較？

    **RentMate** 讓你只需貼上租屋貼文或網址，AI 自動擷取房屋條件，建立個人化比較表格。

    ---
    ### 如何使用
    | 步驟 | 說明 |
    |------|------|
    | 1️⃣ 新增房源 | 貼上 591、Dcard、Facebook 的租屋文字或網址 |
    | 2️⃣ AI 擷取 | 系統自動分析並整理：租金、坪數、設備、地點... |
    | 3️⃣ 比較表格 | 一眼看清所有物件的條件差異 |
    | 4️⃣ AI 問答 | 直接問「哪間最適合我？」、「有哪些可以養寵物？」 |

    ---
    """)

    # Quick stats
    from utils.db import get_all_listings
    listings = get_all_listings()
    col1, col2, col3 = st.columns(3)
    col1.metric("已收錄物件", f"{len(listings)} 筆")
    if listings:
        rents = [l["rent"] for l in listings if l.get("rent")]
        if rents:
            col2.metric("平均月租", f"${sum(rents)//len(rents):,}")
            col3.metric("最低月租", f"${min(rents):,}")

elif page == "add":
    st.title("➕ 新增房源")
    st.markdown("貼上租屋文字或網址，AI 擷取後先由你檢查，確認後才會新增。")

    if "pending_listing_preview" not in st.session_state:
        st.session_state.pending_listing_preview = None

    tab_url, tab_text = st.tabs(["🔗 貼網址", "📝 貼文字"])

    with tab_url:
        st.markdown("""
        > ⚠️ **注意**：591 等平台需要登入才能查看完整資訊，可能無法直接爬取。
        > 若失敗，請改用「貼文字」頁籤。
        """)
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

    with tab_text:
        text_input = st.text_area(
            "貼上租屋貼文或廣告文字",
            height=250,
            placeholder="例如：\n台大附近 雙人套房 月租12000\n三樓/五樓 含水電 有冷氣冰箱洗衣機\n近公館捷運站步行8分 不得養寵物..."
        )
        if st.button("🤖 AI 分析", key="btn_text") and text_input:
            st.session_state.pending_listing_preview = None
            from services.listing_intake import prepare_listing_preview

            with st.spinner("AI 擷取及欄位驗證中..."):
                try:
                    st.session_state.pending_listing_preview = prepare_listing_preview(text_input)
                except Exception as exc:
                    _log_listing_exception(exc, "extraction_or_verification")
                    st.error("AI 擷取或驗證失敗，資料尚未寫入。請檢查原文後重試。")

    preview = st.session_state.pending_listing_preview
    if preview:
        st.markdown("---")
        st.subheader("房源擷取預覽")
        st.caption(f"Extraction Verification：{preview.get('status', 'needs_review')}")
        st.json(preview.get("listing", {}))
        for warning in preview.get("warnings", []):
            st.warning(warning)
        if preview.get("evidence"):
            with st.expander("欄位原文依據"):
                for item in preview["evidence"]:
                    st.write(f"{item.get('field')}：{item.get('source_quote')}")

        save_col, cancel_col = st.columns(2)
        with save_col:
            confirm_save = st.button(
                "✅ 確認並新增房源",
                key="btn_confirm_listing",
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
    from utils.listing_schema import EQUIPMENT_LABELS, equipment_display
    import pandas as pd

    listings = get_all_listings()

    if not listings:
        st.info("還沒有任何房源。請先到「新增房源」頁面新增物件。")
    else:
        # Build display dataframe
        rows = []
        for l in listings:
            rows.append({
                "ID": l["id"],
                "標題": l.get("title") or "—",
                "月租(元)": l.get("rent"),
                "坪數": l.get("size_ping"),
                "地點": l.get("location") or "—",
                "行政區": l.get("district") or "—",
                "樓層": l.get("floor") or "—",
                "建物型態": l.get("building_type") or "—",
                **{label: equipment_display(l.get(field)) for field, label in EQUIPMENT_LABELS.items()},
                "押金": l.get("deposit") or "—",
                "捷運": l.get("near_mrt") or "—",
            })

        df = pd.DataFrame(rows)

        # Filters
        with st.expander("🔍 篩選條件", expanded=False):
            f_col1, f_col2, f_col3 = st.columns(3)
            with f_col1:
                max_rent = st.number_input("最高月租 (0=不限)", min_value=0, value=0, step=1000)
            with f_col2:
                need_ac = st.checkbox("需要冷氣")
                need_pet = st.checkbox("可養寵物")
            with f_col3:
                need_washer = st.checkbox("需要洗衣機")
                need_internet = st.checkbox("需要網路")

            filtered = listings
            if max_rent > 0:
                filtered = [l for l in filtered if l.get("rent") and l["rent"] <= max_rent]
            if need_ac:
                filtered = [l for l in filtered if l.get("has_ac")]
            if need_pet:
                filtered = [l for l in filtered if l.get("pet_friendly")]
            if need_washer:
                filtered = [l for l in filtered if l.get("has_washing_machine")]
            if need_internet:
                filtered = [l for l in filtered if l.get("has_internet")]

            st.caption(f"符合條件：{len(filtered)} / {len(listings)} 筆")
            display_ids = {l["id"] for l in filtered}
            df = df[df["ID"].isin(display_ids)]

        st.dataframe(df, use_container_width=True, hide_index=True)

        # Delete listing with a persistent two-step confirmation.
        st.markdown("---")
        st.markdown("### Delete listing")
        if "pending_delete_id" not in st.session_state:
            st.session_state.pending_delete_id = None

        del_id = st.number_input(
            "Enter listing ID",
            min_value=1,
            step=1,
            disabled=st.session_state.pending_delete_id is not None,
        )
        if st.button("Delete", key="btn_delete"):
            selected_id = int(del_id)
            if any(int(listing["id"]) == selected_id for listing in listings):
                st.session_state.pending_delete_id = selected_id
            else:
                st.warning(f"Listing ID {selected_id} was not found.")

        pending_delete_id = st.session_state.pending_delete_id
        if pending_delete_id is not None:
            st.warning(f"Delete listing ID {pending_delete_id}? Confirm below.")
            confirm_col, cancel_col = st.columns(2)
            with confirm_col:
                confirm_delete = st.button("Confirm delete", key="btn_confirm_delete")
            with cancel_col:
                cancel_delete = st.button("Cancel delete", key="btn_cancel_delete")

            if confirm_delete:
                delete_listing(pending_delete_id)
                st.session_state.pending_delete_id = None
                st.success(f"Deleted listing ID {pending_delete_id}.")
                st.rerun()
            elif cancel_delete:
                st.session_state.pending_delete_id = None
                st.info("Deletion cancelled; the listing is unchanged.")
                st.rerun()

elif page == "chat":
    st.title("💬 AI 問答分析")
    st.markdown("直接詢問房源或租屋知識；回答會標示驗證狀態及 MCP 查詢依據。")

    from google import genai
    from openai import OpenAI
    from services.mcp_client import RentMateMCPClient
    from services.provider_router import run_with_provider_fallback

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("verified_result"):
                _render_verified_result(msg["verified_result"])

    question = st.chat_input("例如：哪間最便宜？簽約要注意什麼？有哪些房源有冷氣？")
    if question:
        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("OpenAI 正在選擇 MCP 工具並整理結果..."):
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
                    err_msg = "❌ 問答服務目前無法完成，請稍後再試。"
                    st.error(err_msg)
                    failure_result = {
                        "status": "needs_review",
                        "warnings": ["Gemini 或 MCP 問答流程未能完成；未取得可驗證的回答。"],
                        "tool_calls": [],
                        "evidence": [],
                    }
                    _render_verified_result(failure_result)
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": err_msg,
                        "verified_result": failure_result,
                    })

    if st.button("🗑️ 清除對話紀錄"):
        st.session_state.chat_history = []
        st.rerun()
