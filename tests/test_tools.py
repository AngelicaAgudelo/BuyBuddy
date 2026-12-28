"""Happy and unhappy path tests for the web search and purchase initiation tools."""

import pytest

from src.config import get_settings
from src.tools.purchase_tool import initiate_purchase
from src.tools.search_tool import _build_search_query, detect_country, search_products


# ---------------------------------------------------------------------------
# Happy Paths - Search Tool & Country Recognition
# ---------------------------------------------------------------------------


def test_detect_country_from_currency_codes() -> None:
    """detect_country recognizes target country from currency codes/names in price_range."""
    assert detect_country(price_range="Between 400 and 1000 COP") == "Colombia"
    assert detect_country(price_range="entre 2000 y 5000 pesos colombianos") == "Colombia"
    assert detect_country(price_range="100 a 300 MXN") == "México"
    assert detect_country(price_range="5000 ARS") == "Argentina"
    assert detect_country(price_range="10 EUR") == "España"
    assert detect_country(price_range="15 USD") == "Estados Unidos"


def test_detect_country_from_explicit_country_or_city() -> None:
    """detect_country recognizes explicit country names, cities, or custom countries."""
    assert detect_country(country="colombia") == "Colombia"
    assert detect_country(characteristics="Rojo, envío a Medellín") == "Colombia"
    assert detect_country(country="Brasil") == "Brasil"


def test_detect_country_returns_empty_when_unknown() -> None:
    """detect_country returns empty string when no country or currency is provided."""
    assert detect_country(price_range="entre 400 y 1000", characteristics="Rojo") == ""


def test_build_search_query_with_price_range() -> None:
    """Query builder includes item, characteristics, explicit price range, and inferred country."""
    q = _build_search_query("pen", "Red, Bic", "Between 400 and 1000 COP")
    assert "buy pen" in q
    assert "Red, Bic" in q
    assert "price Between 400 and 1000 COP" in q
    assert "Colombia" in q


def test_build_search_query_with_cheapest_request() -> None:
    """Query builder normalizes 'three shipper' / 'cheapest' into lowest price keywords."""
    q = _build_search_query("pen", "Red", "Please list the three shipper")
    assert "cheapest best price" in q


def test_search_products_duckduckgo_happy_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """When TinyFish is not configured, search_products returns the top 3 results via DuckDuckGo."""
    fake_results = [
        {
            "title": "Bic Cristal Red Ballpoint Pen",
            "snippet": "Smooth writing red pen - 600 COP",
            "url": "https://store.example.com/bic-red-pen",
        },
        {
            "title": "Kilometrico Red Pen 100",
            "snippet": "Paper Mate Kilometrico red ink - 750 COP",
            "url": "https://store.example.com/kilometrico-red",
        },
        {
            "title": "Pelikan Red Point Pen",
            "snippet": "Fine point red pen - 900 COP",
            "url": "https://store.example.com/pelikan-red",
        },
    ]
    monkeypatch.setattr(
        "src.tools.search_tool.search_with_duckduckgo",
        lambda query, max_results=3: fake_results[:max_results],
    )

    output = search_products.invoke(
        {
            "item_name": "pen",
            "characteristics": "Red",
            "price_range": "Between 400 and 1000 COP",
            "max_results": 3,
        }
    )

    assert "Top 3 options found for 'pen'" in output
    assert "Option 1: Bic Cristal Red Ballpoint Pen" in output
    assert "Option 2: Kilometrico Red Pen 100" in output
    assert "Option 3: Pelikan Red Point Pen" in output
    assert "https://store.example.com/bic-red-pen" in output


def test_search_products_tinyfish_happy_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """When TINYFISH_API_KEY is configured, search_products uses TinyFish primarily."""
    monkeypatch.setenv("TINYFISH_API_KEY", "tf-test-key")
    get_settings.cache_clear()

    fake_tf_results = [
        {
            "title": "Faber-Castell Red Pencil",
            "snippet": "High quality red pencil - 800 COP",
            "url": "https://tinyfish-store.example.com/faber-red",
        }
    ]
    monkeypatch.setattr(
        "src.tools.search_tool.search_with_tinyfish",
        lambda query, max_results=3: fake_tf_results,
    )

    output = search_products.invoke(
        {
            "item_name": "pencil",
            "characteristics": "Faber-Castell, Red",
            "price_range": "Between 400 and 1000 COP",
        }
    )

    assert "Option 1: Faber-Castell Red Pencil" in output
    assert "https://tinyfish-store.example.com/faber-red" in output


# ---------------------------------------------------------------------------
# Unhappy Paths - Search Tool
# ---------------------------------------------------------------------------


def test_search_products_empty_item_name() -> None:
    """Empty item_name returns an immediate validation error message."""
    output = search_products.invoke(
        {"item_name": "   ", "characteristics": "Red", "price_range": "500 COP"}
    )
    assert "Error: item_name is required" in output


def test_search_products_tinyfish_error_falls_back_to_duckduckgo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If TinyFish raises an exception, search_products gracefully falls back to DuckDuckGo."""
    monkeypatch.setenv("TINYFISH_API_KEY", "tf-test-key")
    get_settings.cache_clear()

    def broken_tinyfish(query: str, max_results: int = 3):
        raise RuntimeError("TinyFish API timeout")

    monkeypatch.setattr("src.tools.search_tool.search_with_tinyfish", broken_tinyfish)
    monkeypatch.setattr(
        "src.tools.search_tool.search_with_duckduckgo",
        lambda query, max_results=3: [
            {
                "title": "Fallback Red Pen",
                "snippet": "500 COP",
                "url": "https://fallback.example.com/pen",
            }
        ],
    )

    output = search_products.invoke(
        {"item_name": "pen", "characteristics": "Red", "price_range": "500 COP"}
    )
    assert "Option 1: Fallback Red Pen" in output


def test_search_products_all_providers_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    """If the search provider raises an exception, a safe error string is returned."""
    def broken_ddg(query: str, max_results: int = 3):
        raise ConnectionError("Network unreachable")

    monkeypatch.setattr("src.tools.search_tool.search_with_duckduckgo", broken_ddg)

    output = search_products.invoke(
        {"item_name": "pen", "characteristics": "Red", "price_range": "500 COP"}
    )
    assert "Search error: Unable to retrieve product results" in output


def test_search_products_zero_results(monkeypatch: pytest.MonkeyPatch) -> None:
    """When 0 products match the criteria, a clear 'No products found' message is returned."""
    monkeypatch.setattr(
        "src.tools.search_tool.search_with_duckduckgo",
        lambda query, max_results=3: [],
    )

    output = search_products.invoke(
        {"item_name": "pen", "characteristics": "Invisible ink", "price_range": "1 COP"}
    )
    assert "No products found matching 'pen'" in output


# ---------------------------------------------------------------------------
# Happy & Unhappy Paths - Purchase Tool
# ---------------------------------------------------------------------------


def test_initiate_purchase_happy_path() -> None:
    """Valid option selection returns formatted checkout summary and link."""
    output = initiate_purchase.invoke(
        {
            "option_number": 2,
            "product_title": "Kilometrico Red Pen 100",
            "price": "750 COP",
            "product_url": "https://store.example.com/kilometrico-red",
            "characteristics": "Red color",
        }
    )
    assert "Purchase Process Initiated" in output
    assert "Selected Option: #2" in output
    assert "Kilometrico Red Pen 100" in output
    assert "750 COP" in output
    assert "https://store.example.com/kilometrico-red" in output


def test_initiate_purchase_invalid_option_number() -> None:
    """Selecting an option outside 1, 2, or 3 returns a validation error."""
    output = initiate_purchase.invoke(
        {
            "option_number": 9,
            "product_title": "Kilometrico Red Pen 100",
            "price": "750 COP",
            "product_url": "https://store.example.com/kilometrico-red",
        }
    )
    assert "Error: Invalid option number '9'" in output


def test_initiate_purchase_invalid_url() -> None:
    """Missing or malformed product URL returns a validation error."""
    output = initiate_purchase.invoke(
        {
            "option_number": 1,
            "product_title": "Bic Red Pen",
            "price": "600 COP",
            "product_url": "not-a-valid-url",
        }
    )
    assert "Error: A valid product URL is required" in output


def test_initiate_purchase_empty_title() -> None:
    """Empty product title returns a validation error."""
    output = initiate_purchase.invoke(
        {
            "option_number": 1,
            "product_title": "   ",
            "price": "600 COP",
            "product_url": "https://store.example.com/bic",
        }
    )
    assert "Error: A valid product title is required" in output
