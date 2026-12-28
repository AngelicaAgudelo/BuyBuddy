"""Security utilities and Telegram user access control."""

import logging
from functools import wraps
from typing import Any, Callable, Coroutine

from src.config import get_settings

logger = logging.getLogger(__name__)

UNAUTHORIZED_MESSAGE = "⛔ Access denied. You are not authorized to use this shopping assistant."


def is_authorized_user(user_id: int | None, allowed_user_id: int | None = None) -> bool:
    """Check whether the given Telegram user_id matches the single allowed user ID.

    Args:
        user_id: Incoming Telegram user ID.
        allowed_user_id: Optional override for the allowed Telegram user ID.

    Returns:
        True if the user is authorized, False otherwise.
    """
    if user_id is None:
        return False

    target_allowed_id = (
        allowed_user_id
        if allowed_user_id is not None
        else get_settings().allowed_telegram_user_id
    )
    if not target_allowed_id or target_allowed_id <= 0:
        return False

    return int(user_id) == int(target_allowed_id)


def restricted_access(
    func: Callable[..., Coroutine[Any, Any, Any]]
) -> Callable[..., Coroutine[Any, Any, Any]]:
    """Decorator that restricts a Telegram handler (function or method) to the single authorized user."""

    @wraps(func)
    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        # Support both standalone handlers (update, context) and bound methods (self, update, context)
        if args and hasattr(args[0], "effective_user"):
            update = args[0]
        elif len(args) >= 2 and hasattr(args[1], "effective_user"):
            update = args[1]
        else:
            update = kwargs.get("update")

        user = getattr(update, "effective_user", None) if update is not None else None
        user_id = user.id if user else None

        if not is_authorized_user(user_id):
            logger.warning("Unauthorized access attempt from user_id=%s", user_id)
            effective_message = getattr(update, "effective_message", None)
            if effective_message:
                await effective_message.reply_text(UNAUTHORIZED_MESSAGE)
            return None

        return await func(*args, **kwargs)

    return wrapper
