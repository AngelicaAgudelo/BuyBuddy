"""Shared pytest fixtures for testing happy and unhappy paths."""

from unittest.mock import AsyncMock, MagicMock
import pytest

from src.config import Settings, get_settings

AUTHORIZED_USER_ID = 987654321
UNAUTHORIZED_USER_ID = 111222333


@pytest.fixture(autouse=True)
def mock_settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    """Configure deterministic test settings and clear settings cache."""
    get_settings.cache_clear()
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123456:ABC-DEF1234ghIkl-zyx57W2v1u123ew11")
    monkeypatch.setenv("ALLOWED_TELEGRAM_USER_ID", str(AUTHORIZED_USER_ID))
    monkeypatch.setenv("GOOGLE_API_KEY", "test-google-api-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.8-flash")
    monkeypatch.setenv("TINYFISH_API_KEY", "")
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")
    monkeypatch.setenv("LANGSMITH_API_KEY", "")
    settings = get_settings()
    yield settings
    get_settings.cache_clear()


def make_mock_update(user_id: int | None, text: str = "Hello", chat_id: int = 55555) -> MagicMock:
    """Helper to build a mocked `telegram.Update` object."""
    update = MagicMock()
    if user_id is not None:
        user = MagicMock()
        user.id = user_id
        update.effective_user = user
    else:
        update.effective_user = None

    chat = MagicMock()
    chat.id = chat_id
    update.effective_chat = chat

    message = MagicMock()
    message.text = text
    message.reply_text = AsyncMock()
    update.effective_message = message

    return update


def make_mock_context() -> MagicMock:
    """Helper to build a mocked `telegram.ext.ContextTypes.DEFAULT_TYPE` object."""
    context = MagicMock()
    context.bot = MagicMock()
    context.bot.send_chat_action = AsyncMock()
    return context
