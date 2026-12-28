"""Web search tool using TinyFish with a free DuckDuckGo fallback and country recognition."""

import logging
import re
from typing import Any, Dict, List

from langchain_core.tools import tool

from src.config import get_settings

logger = logging.getLogger(__name__)

_COUNTRY_PATTERNS = [
    (re.compile(r"\b(colombia|bogot[aá]|medell[ií]n|cali)\b", re.IGNORECASE), "Colombia"),
    (re.compile(r"\b(m[eé]xico|cdmx|monterrey|guadalajara)\b", re.IGNORECASE), "México"),
    (re.compile(r"\b(argentina|buenos\s+aires)\b", re.IGNORECASE), "Argentina"),
    (re.compile(r"\b(chile|santiago)\b", re.IGNORECASE), "Chile"),
    (re.compile(r"\b(per[uú]|lima)\b", re.IGNORECASE), "Perú"),
    (re.compile(r"\b(espa[ñn]a|spain|madrid|barcelona)\b", re.IGNORECASE), "España"),
    (
        re.compile(r"\b(estados\s+unidos|united\s+states|usa|ee\.?\s*uu\.?)\b", re.IGNORECASE),
        "Estados Unidos",
    ),
    (re.compile(r"\b(ecuador|quito|guayaquil)\b", re.IGNORECASE), "Ecuador"),
    (re.compile(r"\b(panam[aá])\b", re.IGNORECASE), "Panamá"),
    (re.compile(r"\b(costa\s+rica)\b", re.IGNORECASE), "Costa Rica"),
    (re.compile(r"\b(uruguay|montevideo)\b", re.IGNORECASE), "Uruguay"),
]

_CURRENCY_TO_COUNTRY = [
    (re.compile(r"\b(cop|pesos?\s+colombianos?)\b", re.IGNORECASE), "Colombia"),
    (re.compile(r"\b(mxn|pesos?\s+mexicanos?)\b", re.IGNORECASE), "México"),
    (re.compile(r"\b(ars|pesos?\s+argentinos?)\b", re.IGNORECASE), "Argentina"),
    (re.compile(r"\b(clp|pesos?\s+chilenos?)\b", re.IGNORECASE), "Chile"),
    (re.compile(r"(\bpen\b|\bsoles\b|s/\.)", re.IGNORECASE), "Perú"),
    (re.compile(r"(\beur\b|€|\beuros?\b)", re.IGNORECASE), "España"),
    (re.compile(r"(\busd\b|\bd[oó]lares?\b)", re.IGNORECASE), "Estados Unidos"),
]


def detect_country(
    country: str = "", price_range: str = "", characteristics: str = ""
) -> str:
    """Detect or normalize the target shopping country from explicit input or currency cues.

    Args:
        country: Explicit country provided by the user or agent.
        price_range: Price range string (which may contain currency codes like COP, MXN, USD).
        characteristics: Item characteristics string (which may mention a country or city).

    Returns:
        Normalized country name (e.g., 'Colombia', 'México'), or empty string if unknown.
    """
    # 1. Check explicit country field first
    if country and country.strip():
        clean_country = country.strip()
        for pattern, canonical in _COUNTRY_PATTERNS:
            if pattern.search(clean_country):
                return canonical
        for pattern, canonical in _CURRENCY_TO_COUNTRY:
            if pattern.search(clean_country):
                return canonical
        return clean_country

    # 2. Check explicit country names in price_range or characteristics
    combined = f"{price_range} {characteristics}".strip()
    for pattern, canonical in _COUNTRY_PATTERNS:
        if pattern.search(combined):
            return canonical

    # 3. Infer country from currency in price_range
    if price_range and price_range.strip():
        for pattern, canonical in _CURRENCY_TO_COUNTRY:
            if pattern.search(price_range):
                return canonical

    return ""


def _build_search_query(
    item_name: str,
    characteristics: str,
    price_range: str,
    country: str = "",
) -> str:
    """Build a targeted shopping search query string from user criteria and country."""
    resolved_country = detect_country(country, price_range, characteristics)
    parts = ["buy", item_name.strip()]
    if characteristics and characteristics.strip():
        parts.append(characteristics.strip())
    if price_range and price_range.strip():
        normalized_price = price_range.strip()
        if any(
            word in normalized_price.lower()
            for word in ("cheap", "cheapest", "shipper", "lowest", "barato", "económico")
        ):
            parts.append("cheapest best price")
        else:
            parts.append(f"price {normalized_price}")
    if resolved_country:
        parts.append(resolved_country)
    return " ".join(parts)


def search_with_tinyfish(query: str, max_results: int = 3) -> List[Dict[str, str]]:
    """Execute a web search using the TinyFish SDK.

    Args:
        query: Search query string.
        max_results: Maximum number of results to return.

    Returns:
        List of normalized result dicts with 'title', 'snippet', and 'url'.
    """
    settings = get_settings()
    api_key = settings.tinyfish_api_key
    if not api_key:
        raise ValueError("TINYFISH_API_KEY is not configured.")

    from tinyfish import TinyFish  # type: ignore

    client = TinyFish(api_key=api_key)
    response = client.search.query(query=query)

    raw_items: List[Any] = []
    if isinstance(response, list):
        raw_items = response
    elif hasattr(response, "results") and isinstance(response.results, list):
        raw_items = response.results
    elif isinstance(response, dict) and isinstance(response.get("results"), list):
        raw_items = response["results"]

    normalized: List[Dict[str, str]] = []
    for item in raw_items[:max_results]:
        if isinstance(item, dict):
            title = str(item.get("title") or item.get("name") or "Product Option")
            snippet = str(
                item.get("snippet")
                or item.get("description")
                or item.get("content")
                or "No description available."
            )
            url = str(item.get("url") or item.get("link") or "")
        else:
            title = str(getattr(item, "title", None) or getattr(item, "name", "Product Option"))
            snippet = str(
                getattr(item, "snippet", None)
                or getattr(item, "description", None)
                or "No description available."
            )
            url = str(getattr(item, "url", None) or getattr(item, "link", "") or "")

        if url:
            normalized.append({"title": title, "snippet": snippet, "url": url})

    return normalized


def search_with_duckduckgo(query: str, max_results: int = 3) -> List[Dict[str, str]]:
    """Execute a free web search using DuckDuckGo (`duckduckgo-search`).

    Args:
        query: Search query string.
        max_results: Maximum number of results to return.

    Returns:
        List of normalized result dicts with 'title', 'snippet', and 'url'.
    """
    from duckduckgo_search import DDGS

    results: List[Dict[str, str]] = []
    with DDGS() as ddgs:
        raw_results = list(ddgs.text(query, max_results=max_results))

    for item in raw_results[:max_results]:
        title = str(item.get("title") or "Product Option")
        snippet = str(item.get("body") or item.get("snippet") or "No description available.")
        url = str(item.get("href") or item.get("url") or "")
        if url:
            results.append({"title": title, "snippet": snippet, "url": url})

    return results


@tool
def search_products(
    item_name: str,
    characteristics: str,
    price_range: str,
    country: str = "",
    max_results: int = 3,
) -> str:
    """Search the web for products matching the item name, characteristics, price range, and country.

    Args:
        item_name: The type of item the user wants to buy (e.g., 'pen', 'pencil', 'lapicero').
        characteristics: Desired attributes such as color, brand, size, or material (e.g., 'Red, Bic').
        price_range: Desired price range (e.g., 'Between 400 and 1000 COP' or 'cheapest').
        country: Target country for the product search (e.g., 'Colombia', 'México', 'España').
                 If omitted, it will be automatically inferred from the currency/context if possible.
        max_results: Number of top options to retrieve (defaults to 3).

    Returns:
        A formatted string containing up to 3 best matching product options with titles, details, and URLs,
        or an informative message if no products could be found.
    """
    if not item_name or not item_name.strip():
        return "Error: item_name is required to search for products."

    limit = max(1, min(int(max_results or 3), 5))
    resolved_country = detect_country(country, price_range, characteristics)
    query = _build_search_query(item_name, characteristics, price_range, resolved_country)
    logger.info("Searching products with query: %s (country=%s)", query, resolved_country)

    results: List[Dict[str, str]] = []
    settings = get_settings()

    # 1. Try TinyFish first if configured
    if settings.tinyfish_api_key:
        try:
            results = search_with_tinyfish(query, max_results=limit)
        except Exception as exc:
            logger.warning("TinyFish search failed (%s). Falling back to DuckDuckGo.", exc)

    # 2. Fallback to free DuckDuckGo search if TinyFish is not configured or returned nothing
    if not results:
        try:
            results = search_with_duckduckgo(query, max_results=limit)
        except Exception as exc:
            logger.error("DuckDuckGo search failed: %s", exc)
            return (
                f"Search error: Unable to retrieve product results for '{item_name}' right now. "
                "Please try again or refine your search criteria."
            )

    if not results:
        country_suffix = f" in {resolved_country}" if resolved_country else ""
        return (
            f"No products found matching '{item_name}'{country_suffix} with characteristics "
            f"'{characteristics}' and price range '{price_range}'. Try broadening the price range or characteristics."
        )

    country_label = f", Country: {resolved_country}" if resolved_country else ""
    formatted_lines = [
        f"Top {len(results)} options found for '{item_name}' ({characteristics}, Price: {price_range}{country_label}):"
    ]
    for idx, prod in enumerate(results[:limit], start=1):
        formatted_lines.append(
            f"\nOption {idx}: {prod['title']}\n"
            f"Details: {prod['snippet']}\n"
            f"Link: {prod['url']}"
        )

    return "\n".join(formatted_lines)
