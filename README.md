# RentMate

AI 輔助的租屋資訊整理與個人化比較系統。應用程式使用 Streamlit，房源儲存在本機 SQLite，房源查詢與租屋知識透過 MCP Servers 提供。

## 環境設定

需要 Python 3.11。

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

複製 `.env.example` 為 `.env`，並在本機設定 `OPENAI_API_KEY`。OpenAI 是問答及新增房源擷取的主要 Provider；符合暫時性服務錯誤時才使用 `GEMINI_API_KEY` 作為備援。請勿將 `.env` 加入版本控制。

## 啟動

```powershell
streamlit run app.py
```

## 架構

- `app.py`：Streamlit 房源管理、比較及問答介面。
- `services/`：MCP Client、Provider Router、Orchestrator、資料擷取與回答驗證。
- `mcp_servers/`：Rental Data 與 Rental Knowledge MCP Servers，使用本機 STDIO transport。
- `data/knowledge/`：含來源資訊的租屋知識文件及目錄。
- `utils/`：SQLite 存取、LLM 與共用房源 Schema。
- `tests/`：離線 smoke tests；`smoke_openai_live.py` 是選擇性真實 API 測試，執行前會產生 API 用量。

Rental Data MCP Server 只回傳允許提供的房源欄位，不回傳原始貼文或聯絡資料。設備與寵物欄位採三態：`true` 表示明確有、`false` 表示明確沒有、`null` 表示未提及或未知。

`rentmate.db` 是本機資料庫，不會隨程式初始化而重建；請自行備份並勿將資料庫或個人資料提交至版本控制。
