"""Happy and unhappy path tests for single-user Telegram access control."""

import pytest

from src.security import UNAUTHORIZED_MESSAGE, is_authorized_user, restricted_access
from tests.conftest import (
    AUTHORIZED_USER_ID,
    UNAUTHORIZED_USER_ID,
    make_mock_context,
    make_mock_update,
)


# ---------------------------------------------------------------------------
# Happy Paths
# ---------------------------------------------------------------------------


def test_is_authorized_user_happy_path() -> None:
    """Authorized Telegram user ID returns True."""
    assert is_authorized_user(AUTHORIZED_USER_ID) is True


@pytest.mark.asyncio
async def test_restricted_access_allows_authorized_user() -> None:
    """@restricted_access executes the wrapped handler when the user ID matches."""
    called = False

    @restricted_access
    async def dummy_handler(update, context):
        nonlocal called
        called = True
        await update.effective_message.reply_text("Welcome authorized user!")
        return "ok"

    update = make_mock_update(user_id=AUTHORIZED_USER_ID, text="I want a new pen")
    context = make_mock_context()

    result = await dummy_handler(update, context)

    assert called is True
    assert result == "ok"
    update.effective_message.reply_text.assert_awaited_once_with("Welcome authorized user!")


# ---------------------------------------------------------------------------
# Unhappy Paths
# ---------------------------------------------------------------------------


def test_is_authorized_user_rejects_wrong_id() -> None:
    """Different Telegram user ID returns False."""
    assert is_authorized_user(UNAUTHORIZED_USER_ID) is False


def test_is_authorized_user_rejects_none_user() -> None:
    """None user ID returns False safely."""
    assert is_authorized_user(None) is False


def test_is_authorized_user_rejects_when_allowed_id_unconfigured() -> None:
    """If allowed_user_id is 0 or negative, access is denied for everyone."""
    assert is_authorized_user(AUTHORIZED_USER_ID, allowed_user_id=0) is False
    assert is_authorized_user(AUTHORIZED_USER_ID, allowed_user_id=-10) is False


@pytest.mark.asyncio
async def test_restricted_access_blocks_unauthorized_user() -> None:
    """@restricted_access blocks an unauthorized user and replies with UNAUTHORIZED_MESSAGE."""
    called = False

    @restricted_access
    async def dummy_handler(update, context):
        nonlocal called
        called = True
        return "should_not_reach"

    update = make_mock_update(user_id=UNAUTHORIZED_USER_ID, text="I want a new pen")
    context = make_mock_context()

    result = await dummy_handler(update, context)

    assert called is False
    assert result is None
    update.effective_message.reply_text.assert_awaited_once_with(UNAUTHORIZED_MESSAGE)


@pytest.mark.asyncio
async def test_restricted_access_blocks_update_without_user() -> None:
    """@restricted_access blocks an update that has no effective_user."""
    called = False

    @restricted_access
    async def dummy_handler(update, context):
        nonlocal called
        called = True

    update = make_mock_update(user_id=None, text="Hello")
    context = make_mock_context()

    result = await dummy_handler(update, context)

    assert called is False
    assert result is None
    update.effective_message.reply_text.assert_awaited_once_with(UNAUTHORIZED_MESSAGE)
