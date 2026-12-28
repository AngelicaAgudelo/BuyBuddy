"""DeepAgent assembly, automatic Gemini model fallback, and session-aware conversational service."""

import inspect
import logging
from typing import Any, Awaitable, Callable, Dict, List, Optional, Union
from uuid import UUID

from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver

from src.agent.prompts import SHOPPING_SYSTEM_PROMPT
from src.config import get_settings
from src.tools.purchase_tool import initiate_purchase
from src.tools.search_tool import search_products

logger = logging.getLogger(__name__)

StatusCallback = Callable[[str], Union[None, Awaitable[None]]]

FALLBACK_GEMINI_MODELS: List[str] = [
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.1-flash-lite",
    "gemini-flash-lite-latest",
    "gemini-3.8-flash",
]


class AgentStatusCallbackHandler(AsyncCallbackHandler):
    """LangChain async callback handler that reports real-time agent activity to the user."""

    def __init__(self, on_status: StatusCallback) -> None:
        super().__init__()
        self._on_status = on_status
        self._tool_used = False

    async def _emit(self, message: str) -> None:
        try:
            res = self._on_status(message)
            if inspect.isawaitable(res):
                await res
        except Exception as exc:
            logger.debug("Status callback error: %s", exc)

    async def on_tool_start(
        self,
        serialized: Dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        inputs: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        """Notify the user when the DeepAgent starts executing a tool."""
        self._tool_used = True
        tool_name = (serialized or {}).get("name", "")
        tool_inputs = inputs or {}

        if tool_name == "search_products":
            item = tool_inputs.get("item_name", "el artículo")
            chars = tool_inputs.get("characteristics", "")
            price = tool_inputs.get("price_range", "")
            country = tool_inputs.get("country", "")
            details = ", ".join(p for p in (chars, price) if p)
            country_clause = f" en **{country}**" if country else ""
            if details:
                await self._emit(
                    f"🔎 Buscando en la web{country_clause} las mejores opciones de **{item}** ({details})..."
                )
            else:
                await self._emit(
                    f"🔎 Buscando en la web{country_clause} las mejores opciones de **{item}**..."
                )
        elif tool_name == "initiate_purchase":
            title = tool_inputs.get("product_title", "tu selección")
            await self._emit(
                f"🛒 Preparando el resumen de compra y enlace directo para **{title}**..."
            )
        elif tool_name == "write_todos":
            await self._emit("📝 Organizando los pasos para encontrar las mejores opciones...")
        else:
            await self._emit("⚙️ Consultando herramientas para procesar tu solicitud...")

    async def on_tool_end(
        self,
        output: Any,
        *,
        run_id: UUID,
        parent_run_id: Optional[UUID] = None,
        tags: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> None:
        """Notify the user when tool execution finishes and the agent is synthesizing results."""
        await self._emit(
            "✨ Analizando los resultados obtenidos para preparar tu respuesta..."
        )


def _normalize_model_name(raw_name: str) -> str:
    """Normalize a configured Gemini model identifier."""
    model_name = (raw_name or "gemini-3.5-flash-lite").strip()
    if model_name.startswith("google_genai:"):
        model_name = model_name.split(":", 1)[1]
    if model_name == "gemini-2.5-flash":
        model_name = "gemini-3.5-flash-lite"
    return model_name


def _create_default_llm(model_override: Optional[str] = None) -> Any:
    """Instantiate the Google Gemini chat model configured in settings."""
    from langchain_google_genai import ChatGoogleGenerativeAI

    settings = get_settings()
    model_name = _normalize_model_name(model_override or settings.gemini_model)

    return ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=settings.google_api_key or None,
        temperature=0.2,
        max_retries=1,
    )


def _is_quota_or_not_found_error(exc: Exception) -> bool:
    """Check whether an exception is a Gemini 429 rate-limit/quota error or 404 model not found error."""
    text = f"{type(exc).__name__}: {exc}".upper()
    return any(
        marker in text
        for marker in (
            "429",
            "RESOURCE_EXHAUSTED",
            "QUOTA",
            "RATELIMIT",
            "RATE_LIMIT",
            "404",
            "NOT_FOUND",
        )
    )


def build_shopping_agent(
    model: Optional[Any] = None,
    tools: Optional[List[Any]] = None,
    checkpointer: Optional[Any] = None,
) -> Any:
    """Create the LangChain DeepAgent (`create_deep_agent`) for shopping assistance.

    Args:
        model: Optional pre-configured LangChain chat model or model string.
        tools: Optional list of tools (defaults to `[search_products, initiate_purchase]`).
        checkpointer: Optional LangGraph checkpointer (defaults to `MemorySaver()`).

    Returns:
        Compiled LangGraph / DeepAgent runnable.
    """
    from deepagents import create_deep_agent

    if isinstance(model, str):
        active_model = _create_default_llm(model_override=model)
    elif model is not None:
        active_model = model
    else:
        active_model = _create_default_llm()

    active_tools = tools if tools is not None else [search_products, initiate_purchase]
    active_checkpointer = checkpointer if checkpointer is not None else MemorySaver()

    try:
        return create_deep_agent(
            model=active_model,
            tools=active_tools,
            system_prompt=SHOPPING_SYSTEM_PROMPT,
            checkpointer=active_checkpointer,
        )
    except TypeError:
        # Some versions of `create_deep_agent` use `instructions` instead of `system_prompt`
        return create_deep_agent(
            model=active_model,
            tools=active_tools,
            instructions=SHOPPING_SYSTEM_PROMPT,
            checkpointer=active_checkpointer,
        )


def _extract_last_ai_text(result: Any) -> str:
    """Extract the final assistant reply string from a DeepAgent / LangGraph output."""
    if isinstance(result, str):
        return result

    if isinstance(result, dict) and "messages" in result:
        messages = result["messages"]
        for msg in reversed(messages):
            if isinstance(msg, AIMessage) and msg.content:
                if isinstance(msg.content, str):
                    return msg.content.strip()
                if isinstance(msg.content, list):
                    parts = [
                        part.get("text", "") if isinstance(part, dict) else str(part)
                        for part in msg.content
                    ]
                    joined = "\n".join(p for p in parts if p).strip()
                    if joined:
                        return joined
            elif isinstance(msg, dict) and msg.get("role") in ("assistant", "ai"):
                content = msg.get("content", "")
                if content:
                    return str(content).strip()

    return "I processed your request, how would you like to proceed?"


class ShoppingAssistantService:
    """Manages per-chat DeepAgent sessions, conversation state, and automatic model fallback."""

    def __init__(self, agent_factory: Optional[Callable[[], Any]] = None) -> None:
        self._custom_factory = agent_factory
        self._checkpointer = MemorySaver()
        self._agent: Optional[Any] = None
        self._active_model_name: str = _normalize_model_name(get_settings().gemini_model)
        self._thread_Epoch: Dict[str, int] = {}

    def _get_candidate_models(self) -> List[str]:
        """Return ordered list of Gemini models starting with the currently active model."""
        primary = _normalize_model_name(self._active_model_name or get_settings().gemini_model)
        candidates = [primary]
        for fallback in FALLBACK_GEMINI_MODELS:
            if fallback not in candidates:
                candidates.append(fallback)
        return candidates

    def _get_agent(self, model_name: Optional[str] = None) -> Any:
        if self._custom_factory is not None:
            if self._agent is None:
                self._agent = self._custom_factory()
            return self._agent

        target_model = _normalize_model_name(model_name or self._active_model_name)
        if self._agent is None or target_model != self._active_model_name:
            self._active_model_name = target_model
            self._agent = build_shopping_agent(
                model=target_model,
                checkpointer=self._checkpointer,
            )
        return self._agent

    def get_thread_id(self, chat_id: int | str) -> str:
        """Return the active LangGraph thread ID for a Telegram chat."""
        key = str(chat_id)
        epoch = self._thread_Epoch.get(key, 0)
        return f"chat-{key}-{epoch}"

    def reset_session(self, chat_id: int | str) -> str:
        """Reset the conversation state for a given chat ID by incrementing its epoch."""
        key = str(chat_id)
        self._thread_Epoch[key] = self._thread_Epoch.get(key, 0) + 1
        return self.get_thread_id(chat_id)

    async def _invoke_once(
        self,
        agent: Any,
        payload: Dict[str, Any],
        config: Dict[str, Any],
    ) -> Any:
        if hasattr(agent, "ainvoke"):
            return await agent.ainvoke(payload, config=config)
        return agent.invoke(payload, config=config)

    async def handle_message(
        self,
        chat_id: int | str,
        user_text: str,
        on_status: Optional[StatusCallback] = None,
    ) -> str:
        """Send a user message to the DeepAgent with automatic model fallback on 429/404 errors."""
        if not user_text or not user_text.strip():
            return "Please tell me what item you would like to buy (for example: 'I want a new pen')."

        thread_id = self.get_thread_id(chat_id)
        payload = {"messages": [HumanMessage(content=user_text.strip())]}

        # If a custom agent_factory was injected (e.g., in unit tests), invoke it directly
        if self._custom_factory is not None:
            agent = self._get_agent()
            config: Dict[str, Any] = {
                "configurable": {"thread_id": thread_id},
                "run_name": "shopping_assistant_turn",
                "tags": ["telegram-bot", "shopping-assistant"],
                "metadata": {
                    "chat_id": str(chat_id),
                    "thread_id": thread_id,
                    "session_id": thread_id,
                    "model": self._active_model_name,
                },
            }
            if on_status is not None:
                config["callbacks"] = [AgentStatusCallbackHandler(on_status)]
            result = await self._invoke_once(agent, payload, config)
            return _extract_last_ai_text(result)

        # Production path: automatically rotate through candidate Gemini models on 429 / 404
        candidates = self._get_candidate_models()
        last_error: Optional[Exception] = None

        for idx, candidate_model in enumerate(candidates):
            agent = self._get_agent(model_name=candidate_model)
            config = {
                "configurable": {"thread_id": thread_id},
                "run_name": "shopping_assistant_turn",
                "tags": ["telegram-bot", "shopping-assistant"],
                "metadata": {
                    "chat_id": str(chat_id),
                    "thread_id": thread_id,
                    "session_id": thread_id,
                    "model": candidate_model,
                },
            }
            if on_status is not None:
                config["callbacks"] = [AgentStatusCallbackHandler(on_status)]

            try:
                result = await self._invoke_once(agent, payload, config)
                return _extract_last_ai_text(result)
            except Exception as exc:
                last_error = exc
                if _is_quota_or_not_found_error(exc) and idx + 1 < len(candidates):
                    next_model = candidates[idx + 1]
                    logger.warning(
                        "Model '%s' hit quota/404 limit (%s). Switching automatically to '%s'.",
                        candidate_model,
                        type(exc).__name__,
                        next_model,
                    )
                    if on_status is not None:
                        res = on_status(
                            f"🔄 El modelo `{candidate_model}` alcanzó su límite gratuito; "
                            f"cambiando automáticamente a `{next_model}`..."
                        )
                        if inspect.isawaitable(res):
                            await res
                    continue
                raise

        if last_error is not None:
            raise last_error
        return "I processed your request, how would you like to proceed?"
