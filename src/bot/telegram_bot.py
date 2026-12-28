"""Telegram bot handlers with single-user security, live progress feedback, HTML formatting, and native command menu."""

import asyncio
import contextlib
import inspect
import logging
from typing import Any, Dict, Optional, Set

from telegram import BotCommand, Message, Update
from telegram.constants import ChatAction, ParseMode
from telegram.ext import (
    Application,
    ApplicationBuilder,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from src.agent.shopping_agent import ShoppingAssistantService
from src.bot.formatting import markdown_to_telegram_html, strip_markdown
from src.config import get_settings
from src.security import restricted_access

logger = logging.getLogger(__name__)

WELCOME_MESSAGE = (
    "👋 Welcome to your personal **Shopping Assistant Bot**!\n\n"
    "Tell me what item you need to buy (for example: *'I want a new pen'* or *'I need a pencil'*).\n"
    "I will ask you for its characteristics (brand, color, price range), search the web for the "
    "3 best options, and help you start the purchase.\n\n"
    "Commands:\n"
    "• /start - Show this welcome message\n"
    "• /reset - Clear current shopping conversation and start fresh\n"
    "• /cancel or /stop - End the current conversation or cancel an active search"
)

RESET_MESSAGE = "🔄 Your shopping session has been reset. What item would you like to buy next?"

END_MESSAGE = (
    "🛑 **Conversación finalizada.**\n\n"
    "He cerrado la sesión actual. Cuando quieras buscar o comprar otro artículo, "
    "simplemente escríbeme qué necesitas o usa /start."
)

INITIAL_STATUS_MESSAGE = "⏳ Analizando tu mensaje..."

BUSY_MESSAGE = (
    "⏳ Todavía estoy procesando tu solicitud anterior. "
    "Por favor espera unos segundos a que termine o usa /cancel para detenerla."
)

ERROR_FALLBACK_MESSAGE = (
    "⚠️ Sorry, I encountered an unexpected error while processing your request. "
    "Please try again or use /reset to start a fresh search."
)

BOT_COMMANDS = [
    BotCommand("start", "Iniciar el asistente de compras"),
    BotCommand("reset", "Reiniciar la búsqueda desde cero"),
    BotCommand("cancel", "Cancelar búsqueda y terminar conversación"),
    BotCommand("stop", "Terminar la conversación actual"),
]


class TelegramShoppingBot:
    """Encapsulates Telegram command and message handlers backed by ShoppingAssistantService."""

    def __init__(
        self,
        assistant_service: Optional[ShoppingAssistantService] = None,
        heartbeat_interval: float = 4.0,
    ) -> None:
        self.service = assistant_service or ShoppingAssistantService()
        self.heartbeat_interval = heartbeat_interval
        self._active_chats: Set[int | str] = set()
        self._active_tasks: Dict[int | str, asyncio.Task[Any]] = {}

    def is_chat_busy(self, chat_id: int | str) -> bool:
        """Return True if the given chat_id currently has an active agent request running."""
        return chat_id in self._active_chats

    def _cancel_active_task(self, chat_id: int | str) -> bool:
        """Cancel any in-flight agent task for the given chat_id."""
        self._active_chats.discard(chat_id)
        task = self._active_tasks.pop(chat_id, None)
        if task is not None and not task.done():
            task.cancel()
            return True
        return False

    async def _reply_formatted(self, update: Update, text: str) -> None:
        """Send a reply converted from Markdown to Telegram HTML, with plain-text fallback."""
        if not update.effective_message:
            return
        html_text = markdown_to_telegram_html(text)
        try:
            await update.effective_message.reply_text(
                html_text, parse_mode=ParseMode.HTML
            )
        except Exception as exc:
            logger.debug("HTML reply failed (%s), falling back to plain text.", exc)
            await update.effective_message.reply_text(strip_markdown(text))

    @restricted_access
    async def start_command(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        """Handle the /start command for the authorized user."""
        await self._reply_formatted(update, WELCOME_MESSAGE)

    @restricted_access
    async def reset_command(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        """Handle the /reset command to clear the current shopping session and unlock the chat."""
        chat_id = update.effective_chat.id if update.effective_chat else (
            update.effective_user.id if update.effective_user else 0
        )
        self._cancel_active_task(chat_id)
        self.service.reset_session(chat_id)
        await self._reply_formatted(update, RESET_MESSAGE)

    @restricted_access
    async def end_command(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        """Handle /cancel, /stop, /end, or /salir to abort any active search and end the conversation."""
        chat_id = update.effective_chat.id if update.effective_chat else (
            update.effective_user.id if update.effective_user else 0
        )
        self._cancel_active_task(chat_id)
        self.service.reset_session(chat_id)
        await self._reply_formatted(update, END_MESSAGE)

    async def _send_typing(
        self, context: ContextTypes.DEFAULT_TYPE, chat_id: int | str
    ) -> None:
        """Safely send the Telegram typing indicator."""
        try:
            if context and getattr(context, "bot", None):
                await context.bot.send_chat_action(
                    chat_id=chat_id, action=ChatAction.TYPING
                )
        except Exception as exc:
            logger.debug("Could not send typing indicator: %s", exc)

    async def _send_initial_status(
        self, context: ContextTypes.DEFAULT_TYPE, chat_id: int | str
    ) -> Optional[Message]:
        """Send an editable temporary status message to keep the user informed."""
        try:
            if context and getattr(context, "bot", None):
                send_msg = getattr(context.bot, "send_message", None)
                if send_msg and inspect.iscoroutinefunction(send_msg):
                    html_text = markdown_to_telegram_html(INITIAL_STATUS_MESSAGE)
                    return await send_msg(
                        chat_id=chat_id, text=html_text, parse_mode=ParseMode.HTML
                    )
        except Exception as exc:
            logger.debug("Could not send initial status message: %s", exc)
        return None

    async def _update_status_message(
        self, status_msg: Optional[Any], new_text: str, last_text_ref: list[str]
    ) -> None:
        """Edit the temporary status message with formatted HTML if the text has changed."""
        if status_msg is None or not new_text or new_text == last_text_ref[0]:
            return
        edit_fn = getattr(status_msg, "edit_text", None)
        if not (edit_fn and inspect.iscoroutinefunction(edit_fn)):
            return

        html_text = markdown_to_telegram_html(new_text)
        try:
            await edit_fn(html_text, parse_mode=ParseMode.HTML)
            last_text_ref[0] = new_text
        except Exception as exc:
            logger.debug("HTML status update failed (%s), trying plain text.", exc)
            with contextlib.suppress(Exception):
                await edit_fn(strip_markdown(new_text))
                last_text_ref[0] = new_text

    async def _delete_status_message(self, status_msg: Optional[Any]) -> None:
        """Delete the temporary status message once the final response is ready."""
        if status_msg is None:
            return
        try:
            delete_fn = getattr(status_msg, "delete", None)
            if delete_fn and inspect.iscoroutinefunction(delete_fn):
                await delete_fn()
        except Exception as exc:
            logger.debug("Could not delete status message: %s", exc)

    async def _heartbeat_loop(
        self,
        context: ContextTypes.DEFAULT_TYPE,
        chat_id: int | str,
        status_msg: Optional[Any],
        base_status_ref: list[str],
        last_text_ref: list[str],
    ) -> None:
        """Periodically refresh typing action and elapsed wait message during long operations."""
        elapsed = 0
        while True:
            await asyncio.sleep(self.heartbeat_interval)
            elapsed += int(self.heartbeat_interval)
            await self._send_typing(context, chat_id)
            if elapsed >= 8:
                progress_text = (
                    f"{base_status_ref[0]}\n"
                    f"⏱️ _Sigo trabajando en tu solicitud ({elapsed}s), por favor espera un momento..._"
                )
                await self._update_status_message(status_msg, progress_text, last_text_ref)

    @restricted_access
    async def handle_text_message(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        """Handle incoming text messages from the authorized user with live status feedback."""
        if not update.effective_message:
            return

        user_text = (update.effective_message.text or "").strip()
        if not user_text:
            await self._reply_formatted(
                update, "Please send a valid message describing what you want to buy."
            )
            return

        chat_id = (
            update.effective_chat.id
            if update.effective_chat
            else update.effective_user.id  # type: ignore[union-attr]
        )

        # Prevent duplicate/queued messages while the agent is already working for this user
        if chat_id in self._active_chats:
            await self._reply_formatted(update, BUSY_MESSAGE)
            return

        self._active_chats.add(chat_id)
        current_task = asyncio.current_task()
        if current_task is not None:
            self._active_tasks[chat_id] = current_task

        status_msg: Optional[Any] = None
        heartbeat_task: Optional[asyncio.Task[None]] = None
        base_status_ref = [INITIAL_STATUS_MESSAGE]
        last_text_ref = [INITIAL_STATUS_MESSAGE]

        try:
            await self._send_typing(context, chat_id)
            status_msg = await self._send_initial_status(context, chat_id)

            async def on_status(step_text: str) -> None:
                base_status_ref[0] = step_text
                await self._send_typing(context, chat_id)
                await self._update_status_message(status_msg, step_text, last_text_ref)

            heartbeat_task = asyncio.create_task(
                self._heartbeat_loop(
                    context, chat_id, status_msg, base_status_ref, last_text_ref
                )
            )

            # Pass on_status callback if supported by service.handle_message
            sig = inspect.signature(self.service.handle_message)
            if "on_status" in sig.parameters:
                reply = await self.service.handle_message(
                    chat_id=chat_id, user_text=user_text, on_status=on_status
                )
            else:
                reply = await self.service.handle_message(
                    chat_id=chat_id, user_text=user_text
                )

            await self._delete_status_message(status_msg)
            status_msg = None
            await self._reply_formatted(update, reply)
        except asyncio.CancelledError:
            logger.info("Agent task for chat_id=%s was cancelled by user.", chat_id)
            await self._delete_status_message(status_msg)
            return
        except Exception as exc:
            logger.exception("Error handling message for chat_id=%s: %s", chat_id, exc)
            await self._delete_status_message(status_msg)
            await self._reply_formatted(update, ERROR_FALLBACK_MESSAGE)
        finally:
            if heartbeat_task is not None:
                heartbeat_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await heartbeat_task
            self._active_chats.discard(chat_id)
            if self._active_tasks.get(chat_id) is current_task:
                self._active_tasks.pop(chat_id, None)


async def _register_bot_commands(application: Application) -> None:
    """Register commands in Telegram's native '/' command menu on startup."""
    try:
        await application.bot.set_my_commands(BOT_COMMANDS)
    except Exception as exc:
        logger.warning("Could not register native Telegram command menu: %s", exc)


def create_bot_application(
    token: Optional[str] = None,
    assistant_service: Optional[ShoppingAssistantService] = None,
) -> Application:
    """Create and configure the `python-telegram-bot` Application instance."""
    settings = get_settings()
    bot_token = token or settings.telegram_bot_token
    if not bot_token:
        raise ValueError("TELEGRAM_BOT_TOKEN must be configured to start the bot.")

    bot_handlers = TelegramShoppingBot(assistant_service=assistant_service)
    # Enable concurrent_updates(True) and register native Telegram commands via post_init
    app = (
        ApplicationBuilder()
        .token(bot_token)
        .concurrent_updates(True)
        .post_init(_register_bot_commands)
        .build()
    )

    app.add_handler(CommandHandler("start", bot_handlers.start_command))
    app.add_handler(CommandHandler("reset", bot_handlers.reset_command))
    app.add_handler(
        CommandHandler(["cancel", "stop", "end", "salir"], bot_handlers.end_command)
    )
    app.add_handler(
        MessageHandler(filters.TEXT & ~filters.COMMAND, bot_handlers.handle_text_message)
    )

    return app
