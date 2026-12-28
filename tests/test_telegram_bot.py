"""Happy and unhappy path tests for the Telegram Bot handlers and message formatting."""

import asyncio
from unittest.mock import AsyncMock, MagicMock
import pytest
from telegram.constants import ParseMode

from src.bot.formatting import markdown_to_telegram_html, strip_markdown
from src.bot.telegram_bot import (
    BOT_COMMANDS,
    BUSY_MESSAGE,
    END_MESSAGE,
    ERROR_FALLBACK_MESSAGE,
    INITIAL_STATUS_MESSAGE,
    RESET_MESSAGE,
    WELCOME_MESSAGE,
    TelegramShoppingBot,
    _register_bot_commands,
    create_bot_application,
)
from src.security import UNAUTHORIZED_MESSAGE
from tests.conftest import (
    AUTHORIZED_USER_ID,
    UNAUTHORIZED_USER_ID,
    make_mock_context,
    make_mock_update,
)


# ---------------------------------------------------------------------------
# Happy Paths
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_start_command_authorized_user() -> None:
    """Authorized user receives the HTML-formatted welcome message on /start."""
    mock_service = MagicMock()
    bot = TelegramShoppingBot(assistant_service=mock_service)

    update = make_mock_update(user_id=AUTHORIZED_USER_ID, text="/start")
    context = make_mock_context()

    await bot.start_command(update, context)

    update.effective_message.reply_text.assert_awaited_once_with(
        markdown_to_telegram_html(WELCOME_MESSAGE),
        parse_mode=ParseMode.HTML,
    )


@pytest.mark.asyncio
async def test_reset_command_authorized_user() -> None:
    """Authorized user resets their shopping session on /reset."""
    mock_service = MagicMock()
    bot = TelegramShoppingBot(assistant_service=mock_service)

    update = make_mock_update(user_id=AUTHORIZED_USER_ID, text="/reset", chat_id=4242)
    context = make_mock_context()

    await bot.reset_command(update, context)

    mock_service.reset_session.assert_called_once_with(4242)
    update.effective_message.reply_text.assert_awaited_once_with(
        markdown_to_telegram_html(RESET_MESSAGE),
        parse_mode=ParseMode.HTML,
    )


@pytest.mark.asyncio
async def test_end_command_cancels_conversation_and_resets_session() -> None:
    """Authorized user ending the conversation via /cancel or /stop resets the session and gets END_MESSAGE."""
    mock_service = MagicMock()
    bot = TelegramShoppingBot(assistant_service=mock_service)

    update = make_mock_update(user_id=AUTHORIZED_USER_ID, text="/cancel", chat_id=4242)
    context = make_mock_context()

    await bot.end_command(update, context)

    mock_service.reset_session.assert_called_once_with(4242)
    update.effective_message.reply_text.assert_awaited_once_with(
        markdown_to_telegram_html(END_MESSAGE),
        parse_mode=ParseMode.HTML,
    )


@pytest.mark.asyncio
async def test_end_command_aborts_in_flight_agent_task() -> None:
    """Calling /cancel while the agent is still working aborts the running task and cleans up status_msg."""
    started_event = asyncio.Event()
    never_finish = asyncio.Event()

    status_msg = MagicMock()
    status_msg.edit_text = AsyncMock()
    status_msg.delete = AsyncMock()

    context = make_mock_context()
    context.bot.send_message = AsyncMock(return_value=status_msg)

    class HangingService:
        def __init__(self) -> None:
            self.reset_session = MagicMock()

        async def handle_message(self, chat_id, user_text, on_status=None):
            started_event.set()
            await never_finish.wait()
            return "Should never be sent"

    service = HangingService()
    bot = TelegramShoppingBot(assistant_service=service)  # type: ignore[arg-type]

    msg_update = make_mock_update(user_id=AUTHORIZED_USER_ID, text="Pencil", chat_id=707)
    cancel_update = make_mock_update(user_id=AUTHORIZED_USER_ID, text="/cancel", chat_id=707)

    in_flight_task = asyncio.create_task(bot.handle_text_message(msg_update, context))
    await started_event.wait()
    assert bot.is_chat_busy(707) is True

    # User invokes /cancel while search is stuck
    await bot.end_command(cancel_update, context)
    await in_flight_task

    assert bot.is_chat_busy(707) is False
    status_msg.delete.assert_awaited_once()
    msg_update.effective_message.reply_text.assert_not_awaited()
    cancel_update.effective_message.reply_text.assert_awaited_once_with(
        markdown_to_telegram_html(END_MESSAGE),
        parse_mode=ParseMode.HTML,
    )


@pytest.mark.asyncio
async def test_register_bot_commands_sets_native_menu() -> None:
    """_register_bot_commands registers BOT_COMMANDS in Telegram's native '/' command menu."""
    mock_app = MagicMock()
    mock_app.bot = MagicMock()
    mock_app.bot.set_my_commands = AsyncMock()

    await _register_bot_commands(mock_app)

    mock_app.bot.set_my_commands.assert_awaited_once_with(BOT_COMMANDS)


@pytest.mark.asyncio
async def test_handle_text_message_authorized_user() -> None:
    """Authorized user message is forwarded to ShoppingAssistantService and replied back with HTML formatting."""
    mock_service = MagicMock()
    mock_service.handle_message = AsyncMock(
        return_value="What **color** pen would you like?"
    )
    bot = TelegramShoppingBot(assistant_service=mock_service)

    update = make_mock_update(user_id=AUTHORIZED_USER_ID, text="I want a new pen", chat_id=999)
    context = make_mock_context()

    await bot.handle_text_message(update, context)

    context.bot.send_chat_action.assert_awaited_once()
    mock_service.handle_message.assert_awaited_once_with(chat_id=999, user_text="I want a new pen")
    update.effective_message.reply_text.assert_awaited_once_with(
        "What <b>color</b> pen would you like?",
        parse_mode=ParseMode.HTML,
    )


@pytest.mark.asyncio
async def test_live_status_feedback_lifecycle() -> None:
    """Bot sends an initial status message, edits it with agent tool progress, and deletes it before final reply."""
    status_msg = MagicMock()
    status_msg.edit_text = AsyncMock()
    status_msg.delete = AsyncMock()

    context = make_mock_context()
    context.bot.send_message = AsyncMock(return_value=status_msg)

    class FakeServiceWithStatus:
        async def handle_message(self, chat_id, user_text, on_status=None):
            if on_status:
                await on_status("🔎 Buscando en la web las mejores opciones de **pen** (Red)...")
                await on_status("✨ Analizando los resultados obtenidos para preparar tu respuesta...")
            return "Here are the **3 best** options!"

    bot = TelegramShoppingBot(assistant_service=FakeServiceWithStatus())  # type: ignore[arg-type]
    update = make_mock_update(user_id=AUTHORIZED_USER_ID, text="Between 400 and 1000 COP", chat_id=888)

    await bot.handle_text_message(update, context)

    context.bot.send_message.assert_awaited_once_with(
        chat_id=888,
        text=markdown_to_telegram_html(INITIAL_STATUS_MESSAGE),
        parse_mode=ParseMode.HTML,
    )
    assert status_msg.edit_text.await_count == 2
    status_msg.delete.assert_awaited_once()
    update.effective_message.reply_text.assert_awaited_once_with(
        "Here are the <b>3 best</b> options!",
        parse_mode=ParseMode.HTML,
    )


def test_markdown_to_telegram_html_converts_bold_italic_links_and_bullets() -> None:
    """Markdown from WELCOME_MESSAGE and Gemini shopping lists converts cleanly into Telegram HTML."""
    welcome_html = markdown_to_telegram_html(WELCOME_MESSAGE)
    assert "**" not in welcome_html
    assert "<b>Shopping Assistant Bot</b>" in welcome_html
    assert "<i>'I want a new pen'</i>" in welcome_html

    gemini_sample = (
        "**1. Faber-Castell Color Pencils**\n"
        "- **Details:** Red & Blue < $5\n"
        "- **Link:** [View Product](https://example.com/item?a=1&b=2)"
    )
    rendered = markdown_to_telegram_html(gemini_sample)
    assert "<b>1. Faber-Castell Color Pencils</b>" in rendered
    assert "• <b>Details:</b> Red &amp; Blue &lt; $5" in rendered
    assert '• <b>Link:</b> <a href="https://example.com/item?a=1&amp;b=2">View Product</a>' in rendered


# ---------------------------------------------------------------------------
# Unhappy Paths
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_concurrent_message_rejected_with_busy_message() -> None:
    """If the user sends a second message while the agent is still working, the bot replies with BUSY_MESSAGE and does not queue it."""
    started_event = asyncio.Event()
    finish_event = asyncio.Event()
    call_count = 0

    class SlowService:
        async def handle_message(self, chat_id, user_text, on_status=None):
            nonlocal call_count
            call_count += 1
            started_event.set()
            await finish_event.wait()
            return "Final answer for first message"

    bot = TelegramShoppingBot(assistant_service=SlowService())  # type: ignore[arg-type]
    context = make_mock_context()

    update1 = make_mock_update(user_id=AUTHORIZED_USER_ID, text="First message", chat_id=500)
    update2 = make_mock_update(user_id=AUTHORIZED_USER_ID, text="Second impatient message", chat_id=500)

    # Start first message in background
    task1 = asyncio.create_task(bot.handle_text_message(update1, context))
    await started_event.wait()
    assert bot.is_chat_busy(500) is True

    # Send second message while first is still processing
    await bot.handle_text_message(update2, context)
    update2.effective_message.reply_text.assert_awaited_once_with(
        markdown_to_telegram_html(BUSY_MESSAGE),
        parse_mode=ParseMode.HTML,
    )
    assert call_count == 1

    # Complete first message
    finish_event.set()
    await task1
    assert bot.is_chat_busy(500) is False
    update1.effective_message.reply_text.assert_awaited_once_with(
        "Final answer for first message",
        parse_mode=ParseMode.HTML,
    )


@pytest.mark.asyncio
async def test_reply_formatted_falls_back_to_plain_text_on_html_error() -> None:
    """If Telegram rejects HTML parsing, _reply_formatted strips markdown and sends clean plain text."""
    mock_service = MagicMock()
    bot = TelegramShoppingBot(assistant_service=mock_service)

    update = make_mock_update(user_id=AUTHORIZED_USER_ID, text="/start")
    calls = []

    async def side_effect(text, **kwargs):
        calls.append((text, kwargs))
        if kwargs.get("parse_mode") == ParseMode.HTML:
            raise RuntimeError("BadRequest: Can't parse entities")
        return None

    update.effective_message.reply_text = AsyncMock(side_effect=side_effect)
    context = make_mock_context()

    await bot.start_command(update, context)

    assert len(calls) == 2
    assert calls[0][1].get("parse_mode") == ParseMode.HTML
    assert calls[1][0] == strip_markdown(WELCOME_MESSAGE)
    assert "**" not in calls[1][0]


@pytest.mark.asyncio
async def test_handle_text_message_unauthorized_user_never_invokes_agent() -> None:
    """Unauthorized user is blocked and never triggers the DeepAgent service."""
    mock_service = MagicMock()
    mock_service.handle_message = AsyncMock()
    bot = TelegramShoppingBot(assistant_service=mock_service)

    update = make_mock_update(user_id=UNAUTHORIZED_USER_ID, text="I want a new pen")
    context = make_mock_context()

    await bot.handle_text_message(update, context)

    mock_service.handle_message.assert_not_awaited()
    update.effective_message.reply_text.assert_awaited_once_with(UNAUTHORIZED_MESSAGE)


@pytest.mark.asyncio
async def test_handle_text_message_whitespace_only() -> None:
    """Authorized user sending empty/whitespace text gets a validation prompt without calling the agent."""
    mock_service = MagicMock()
    mock_service.handle_message = AsyncMock()
    bot = TelegramShoppingBot(assistant_service=mock_service)

    update = make_mock_update(user_id=AUTHORIZED_USER_ID, text="   ")
    context = make_mock_context()

    await bot.handle_text_message(update, context)

    mock_service.handle_message.assert_not_awaited()
    update.effective_message.reply_text.assert_awaited_once_with(
        "Please send a valid message describing what you want to buy.",
        parse_mode=ParseMode.HTML,
    )


@pytest.mark.asyncio
async def test_handle_text_message_agent_exception_returns_fallback() -> None:
    """If the DeepAgent raises an unhandled exception, the user receives a friendly error fallback."""
    mock_service = MagicMock()
    mock_service.handle_message = AsyncMock(side_effect=RuntimeError("Gemini API quota exceeded"))
    bot = TelegramShoppingBot(assistant_service=mock_service)

    update = make_mock_update(user_id=AUTHORIZED_USER_ID, text="I want a new pen")
    context = make_mock_context()

    await bot.handle_text_message(update, context)

    update.effective_message.reply_text.assert_awaited_once_with(
        markdown_to_telegram_html(ERROR_FALLBACK_MESSAGE),
        parse_mode=ParseMode.HTML,
    )


def test_create_bot_application_missing_token(monkeypatch: pytest.MonkeyPatch) -> None:
    """create_bot_application raises ValueError if no Telegram token is provided."""
    from src.config import get_settings

    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "")
    get_settings.cache_clear()

    with pytest.raises(ValueError, match="TELEGRAM_BOT_TOKEN must be configured"):
        create_bot_application(token="")
