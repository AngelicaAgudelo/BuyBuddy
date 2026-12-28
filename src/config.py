"""Application configuration and LangSmith observability setup."""

import logging
import os
from functools import lru_cache
from typing import Optional
from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)


class Settings(BaseSettings):
    """Environment configuration for the Telegram Shopping Assistant Bot."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    telegram_bot_token: str = Field(
        default="",
        description="Telegram Bot API token from @BotFather",
    )
    allowed_telegram_user_id: int = Field(
        default=0,
        description="Single authorized Telegram user ID allowed to interact with the bot",
    )
    google_api_key: str = Field(
        default="",
        description="Google Gemini API key",
    )
    gemini_model: str = Field(
        default="gemini-3.5-flash-lite",
        description="Gemini model identifier used by the DeepAgent",
    )
    tinyfish_api_key: Optional[str] = Field(
        default=None,
        description="Optional TinyFish API key for web search and extraction",
    )

    # LangSmith Observability Configuration
    langsmith_tracing: bool = Field(
        default=False,
        validation_alias=AliasChoices("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"),
        description="Enable LangSmith tracing for LangChain / LangGraph runs",
    )
    langsmith_api_key: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("LANGSMITH_API_KEY", "LANGCHAIN_API_KEY"),
        description="LangSmith API key (starts with lsv2_...)",
    )
    langsmith_project: str = Field(
        default="buy-an-article-bot",
        validation_alias=AliasChoices("LANGSMITH_PROJECT", "LANGCHAIN_PROJECT"),
        description="Project name in LangSmith dashboard",
    )
    langsmith_endpoint: str = Field(
        default="https://api.smith.langchain.com",
        validation_alias=AliasChoices("LANGSMITH_ENDPOINT", "LANGCHAIN_ENDPOINT"),
        description="LangSmith API endpoint URL",
    )


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()


def configure_observability(settings: Optional[Settings] = None) -> bool:
    """Configure LangSmith environment variables for LangChain / DeepAgents tracing.

    Args:
        settings: Optional Settings instance (uses `get_settings()` if omitted).

    Returns:
        True if LangSmith tracing is active and configured, False otherwise.
    """
    cfg = settings or get_settings()
    api_key = (cfg.langsmith_api_key or "").strip()

    if not cfg.langsmith_tracing or not api_key:
        os.environ["LANGSMITH_TRACING"] = "false"
        os.environ["LANGCHAIN_TRACING_V2"] = "false"
        if cfg.langsmith_tracing and not api_key:
            logger.warning(
                "LANGSMITH_TRACING is enabled, but LANGSMITH_API_KEY is missing. Tracing is disabled."
            )
        return False

    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGSMITH_API_KEY"] = api_key
    os.environ["LANGCHAIN_API_KEY"] = api_key
    os.environ["LANGSMITH_PROJECT"] = cfg.langsmith_project
    os.environ["LANGCHAIN_PROJECT"] = cfg.langsmith_project
    os.environ["LANGSMITH_ENDPOINT"] = cfg.langsmith_endpoint
    os.environ["LANGCHAIN_ENDPOINT"] = cfg.langsmith_endpoint

    logger.info(
        "LangSmith observability enabled (Project: '%s', Endpoint: %s)",
        cfg.langsmith_project,
        cfg.langsmith_endpoint,
    )
    return True
