# Telegram Shopping Assistant Bot (`buy-an-article`)

An automated shopping assistant built with **LangChain DeepAgents (`deepagents`)**, **Google Gemini**, **TinyFish / DuckDuckGo Web Search**, **LangSmith**, and **Telegram (`python-telegram-bot`)**.

## Features
- **Interactive Characteristic Gathering**: Asks step-by-step questions about the item you want to buy (e.g., brand, color, price range or "3 cheapest", and target country).
- **Automatic Country Recognition**: Detects the shopping country from explicit mentions, cities, or currency codes (`COP`, `MXN`, `ARS`, `CLP`, `PEN`, `EUR`, `USD`), and asks when unknown.
- **Web Search Integration**: Searches for matching products using **TinyFish** (when `TINYFISH_API_KEY` is provided) with automatic fallback to free **DuckDuckGo Search**.
- **Top 3 Recommendations & Checkout Initiation**: Lists the 3 best matching options and generates an order summary with a direct purchase link once you choose an option.
- **Automatic Gemini Model Fallback**: Automatically rotates across available Gemini models on `429 RESOURCE_EXHAUSTED` or `404 NOT_FOUND` errors while preserving conversation memory.
- **Live Status Feedback & Anti-Queue Locking**: Updates an editable status message in Telegram in real time, keeps the typing indicator active, and prevents queued duplicate messages.
- **Telegram HTML Formatting & Native Menu**: Converts Markdown to safe Telegram HTML and registers `/start`, `/reset`, `/cancel`, and `/stop` in Telegram's native `/` menu.
- **Single-User Security**: Restricts bot access strictly to a single configured `ALLOWED_TELEGRAM_USER_ID`.
- **LangSmith Observability**: Traces each turn with `thread_id`, `chat_id`, and model metadata in LangSmith.

## Setup

1. **Create and activate a virtual environment** (Python 3.11+):
   ```powershell
   uv venv .venv --python 3.12.15
   .\.venv\Scripts\Activate.ps1
   uv pip install -r requirements.txt
   ```

2. **Configure environment variables**:
   Copy `.env.example` to `.env` and fill in your credentials:
   ```powershell
   Copy-Item .env.example .env
   ```
   - `TELEGRAM_BOT_TOKEN`: Token from `@BotFather` on Telegram.
   - `ALLOWED_TELEGRAM_USER_ID`: Your numeric Telegram user ID (e.g., from `@userinfobot`).
   - `GOOGLE_API_KEY`: Your Google Gemini API key.
   - `TINYFISH_API_KEY`: *(Optional)* TinyFish API key for web search (automatically falls back to DuckDuckGo if omitted).
   - `LANGSMITH_TRACING` / `LANGSMITH_API_KEY`: *(Optional)* LangSmith tracing credentials.

3. **Run the Bot**:
   ```powershell
   .\.venv\Scripts\python.exe -m src.main
   ```

4. **Run Tests (Happy & Unhappy Paths)**:
   ```powershell
   .\.venv\Scripts\pytest.exe -v
   ```
