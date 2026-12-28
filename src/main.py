"""Entrypoint for running the Telegram Shopping Assistant Bot."""

import logging
import sys
from dotenv import load_dotenv

from src.bot.telegram_bot import create_bot_application
from src.config import configure_observability, get_settings


def main() -> None:
    """Load environment variables, configure LangSmith observability, and start polling Telegram updates."""
    load_dotenv()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )
    logger = logging.getLogger(__name__)

    settings = get_settings()
    if not settings.telegram_bot_token:
        logger.error("TELEGRAM_BOT_TOKEN is missing. Please configure your .env file.")
        sys.exit(1)

    if not settings.allowed_telegram_user_id or settings.allowed_telegram_user_id <= 0:
        logger.error("ALLOWED_TELEGRAM_USER_ID must be set to a positive integer in .env.")
        sys.exit(1)

    if not settings.google_api_key:
        logger.error("GOOGLE_API_KEY is missing. Please configure your .env file.")
        sys.exit(1)

    configure_observability(settings)

    logger.info(
        "Starting Telegram Shopping Bot (Authorized User ID: %s, Model: %s)",
        settings.allowed_telegram_user_id,
        settings.gemini_model,
    )
    app = create_bot_application()
    app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()
