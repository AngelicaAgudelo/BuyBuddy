"""Multi-turn conversational tests for the LangChain DeepAgent shopping flow."""

from typing import Any, List
import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from src.agent.shopping_agent import ShoppingAssistantService, build_shopping_agent
from src.config import Settings, configure_observability
from src.tools.purchase_tool import initiate_purchase
from src.tools.search_tool import search_products


class ToolCapableFakeChatModel(GenericFakeChatModel):
    """Fake chat model that supports `.bind_tools(...)` required by `create_deep_agent`."""

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ToolCapableFakeChatModel":
        return self


# ---------------------------------------------------------------------------
# Happy Paths - Multi-Turn Shopping Flow with DeepAgent
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_multi_turn_shopping_conversation_happy_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Full multi-turn flow from brief.txt:
    1. User: 'I want a new pen' -> Bot: 'What color and brand?'
    2. User: 'Red' -> Bot: 'What price range?'
    3. User: 'Between 400 and 1000 COP' -> Bot calls search_products and lists Top 3 options
    4. User: 'Option 1' -> Bot calls initiate_purchase and begins checkout
    """
    monkeypatch.setattr(
        "src.tools.search_tool.search_with_duckduckgo",
        lambda query, max_results=3: [
            {
                "title": "Bic Cristal Red Pen",
                "snippet": "600 COP - Red ballpoint",
                "url": "https://shop.example.com/bic-red",
            },
            {
                "title": "Kilometrico Red Pen",
                "snippet": "750 COP - Smooth red ink",
                "url": "https://shop.example.com/kilometrico-red",
            },
            {
                "title": "Pelikan Red Pen",
                "snippet": "950 COP - Fine tip red",
                "url": "https://shop.example.com/pelikan-red",
            },
        ],
    )

    scripted_responses: List[AIMessage] = [
        # Turn 1: Ask for characteristics
        AIMessage(content="What color or brand of pen would you like?"),
        # Turn 2: Ask for price range
        AIMessage(content="What price range are you looking for?"),
        # Turn 3a: Call search_products tool
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "search_products",
                    "args": {
                        "item_name": "pen",
                        "characteristics": "Red",
                        "price_range": "Between 400 and 1000 COP",
                        "max_results": 3,
                    },
                    "id": "call_search_1",
                }
            ],
        ),
        # Turn 3b: Present Top 3 options after tool execution
        AIMessage(
            content=(
                "Here are the 3 best options for a Red pen between 400 and 1000 COP:\n"
                "1. Bic Cristal Red Pen - 600 COP (https://shop.example.com/bic-red)\n"
                "2. Kilometrico Red Pen - 750 COP (https://shop.example.com/kilometrico-red)\n"
                "3. Pelikan Red Pen - 950 COP (https://shop.example.com/pelikan-red)\n"
                "Which option (1, 2, or 3) would you like to buy?"
            )
        ),
        # Turn 4a: Call initiate_purchase tool
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "initiate_purchase",
                    "args": {
                        "option_number": 1,
                        "product_title": "Bic Cristal Red Pen",
                        "price": "600 COP",
                        "product_url": "https://shop.example.com/bic-red",
                        "characteristics": "Red",
                    },
                    "id": "call_purchase_1",
                }
            ],
        ),
        # Turn 4b: Final purchase confirmation
        AIMessage(
            content=(
                "🛒 Purchase Process Initiated for Option #1: Bic Cristal Red Pen (600 COP).\n"
                "Complete your checkout here: https://shop.example.com/bic-red"
            )
        ),
    ]

    fake_model = ToolCapableFakeChatModel(messages=iter(scripted_responses))
    service = ShoppingAssistantService(
        agent_factory=lambda: build_shopping_agent(
            model=fake_model, tools=[search_products, initiate_purchase]
        )
    )

    chat_id = 777

    # Turn 1
    reply_1 = await service.handle_message(chat_id, "I want a new pen")
    assert "color" in reply_1.lower()

    # Turn 2
    reply_2 = await service.handle_message(chat_id, "Red")
    assert "price range" in reply_2.lower()

    # Turn 3
    reply_3 = await service.handle_message(chat_id, "Between 400 and 1000 COP")
    assert "Bic Cristal Red Pen" in reply_3
    assert "Kilometrico Red Pen" in reply_3
    assert "Pelikan Red Pen" in reply_3

    # Turn 4
    reply_4 = await service.handle_message(chat_id, "Option 1")
    assert "Purchase Process Initiated" in reply_4
    assert "https://shop.example.com/bic-red" in reply_4


def test_session_reset_increments_thread_id() -> None:
    """Resetting a user's session generates a fresh LangGraph thread ID."""
    service = ShoppingAssistantService(agent_factory=lambda: None)
    initial_thread = service.get_thread_id(100)
    new_thread = service.reset_session(100)

    assert initial_thread == "chat-100-0"
    assert new_thread == "chat-100-1"
    assert service.get_thread_id(100) == "chat-100-1"


# ---------------------------------------------------------------------------
# Unhappy Paths - Agent Service
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_handle_message_empty_input_does_not_call_agent() -> None:
    """Empty or whitespace-only text returns a helpful prompt without invoking the LLM."""
    called = False

    def factory():
        nonlocal called
        called = True
        return None

    service = ShoppingAssistantService(agent_factory=factory)
    reply = await service.handle_message(chat_id=123, user_text="   ")

    assert called is False
    assert "Please tell me what item you would like to buy" in reply


def test_configure_observability_enables_and_disables_langsmith(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """configure_observability sets LangSmith env vars when enabled with key, and disables when missing."""
    import os

    enabled_settings = Settings(
        langsmith_tracing=True,
        langsmith_api_key="lsv2_pt_test_key_123",
        langsmith_project="shopping-test-proj",
    )
    assert configure_observability(enabled_settings) is True
    assert os.environ["LANGSMITH_TRACING"] == "true"
    assert os.environ["LANGCHAIN_TRACING_V2"] == "true"
    assert os.environ["LANGSMITH_API_KEY"] == "lsv2_pt_test_key_123"
    assert os.environ["LANGSMITH_PROJECT"] == "shopping-test-proj"

    disabled_settings = Settings(langsmith_tracing=True, langsmith_api_key="")
    assert configure_observability(disabled_settings) is False
    assert os.environ["LANGSMITH_TRACING"] == "false"


@pytest.mark.asyncio
async def test_automatic_model_fallback_on_429_quota_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When the primary Gemini model raises a 429 RESOURCE_EXHAUSTED error, ShoppingAssistantService automatically switches to the next fallback model."""
    attempted_models: List[str] = []

    class FakeAgentForModel:
        def __init__(self, model_name: str) -> None:
            self.model_name = model_name

        async def ainvoke(self, payload: Any, config: Any = None) -> dict:
            attempted_models.append(self.model_name)
            if self.model_name == "gemini-3.8-flash":
                raise RuntimeError("429 RESOURCE_EXHAUSTED: Quota exceeded for model gemini-3.8-flash")
            return {"messages": [AIMessage(content=f"Answered by {self.model_name}")]}

    monkeypatch.setattr(
        "src.agent.shopping_agent.build_shopping_agent",
        lambda model=None, tools=None, checkpointer=None: FakeAgentForModel(str(model)),
    )

    service = ShoppingAssistantService()
    service._active_model_name = "gemini-3.8-flash"

    statuses: List[str] = []
    reply = await service.handle_message(
        chat_id=101,
        user_text="Quiero un lapicero",
        on_status=lambda msg: statuses.append(msg),
    )

    assert attempted_models == ["gemini-3.8-flash", "gemini-3.5-flash-lite"]
    assert reply == "Answered by gemini-3.5-flash-lite"
    assert service._active_model_name == "gemini-3.5-flash-lite"
    assert any("gemini-3.5-flash-lite" in s for s in statuses)
