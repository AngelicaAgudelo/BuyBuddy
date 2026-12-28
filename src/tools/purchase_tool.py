"""Purchase initiation tool that prepares the order summary and direct checkout link."""

from urllib.parse import urlparse
from langchain_core.tools import tool


def _is_valid_http_url(url: str) -> bool:
    """Validate that a string is an HTTP or HTTPS URL."""
    if not url or not url.strip():
        return False
    parsed = urlparse(url.strip())
    return parsed.scheme in ("http", "https") and bool(parsed.netloc)


@tool
def initiate_purchase(
    option_number: int,
    product_title: str,
    price: str,
    product_url: str,
    characteristics: str = "",
) -> str:
    """Begin the purchasing process for the user's selected product option.

    Generates an order summary and provides the direct checkout/purchase link
    so the user can complete the transaction safely.

    Args:
        option_number: The option number selected by the user (1, 2, or 3).
        product_title: Name or title of the selected product.
        price: Price or price range of the selected product.
        product_url: Direct URL to the product page to complete purchase.
        characteristics: Summary of the requested product characteristics (e.g., color, brand).

    Returns:
        Formatted purchase initiation summary with the direct checkout link.
    """
    if option_number not in (1, 2, 3):
        return (
            f"Error: Invalid option number '{option_number}'. "
            "Please select Option 1, 2, or 3 from the recommended list."
        )

    if not product_title or not product_title.strip():
        return "Error: A valid product title is required to initiate the purchase."

    if not _is_valid_http_url(product_url):
        return (
            f"Error: A valid product URL is required to initiate the purchase for '{product_title}'."
        )

    char_line = (
        f"• Characteristics: {characteristics.strip()}\n"
        if characteristics and characteristics.strip()
        else ""
    )
    price_display = price.strip() if price and price.strip() else "See store page"

    return (
        "🛒 **Purchase Process Initiated**\n\n"
        f"• Selected Option: #{option_number}\n"
        f"• Product: {product_title.strip()}\n"
        f"{char_line}"
        f"• Estimated Price: {price_display}\n\n"
        f"👉 **Complete your checkout here:** {product_url.strip()}\n\n"
        "Click the link above to finalize payment and shipping details directly on the store."
    )
