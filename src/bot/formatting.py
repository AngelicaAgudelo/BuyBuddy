"""Utilities to convert LLM Markdown into safe Telegram HTML."""

import html
import re
from typing import Dict

# Regex patterns for markdown elements
_CODE_BLOCK_RE = re.compile(r"```(?:[a-zA-Z0-9_+-]+\n)?([\s\S]*?)```")
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^\s\)]+)\)")
_HEADER_RE = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)
_BULLET_RE = re.compile(r"^(\s*)[\*\-]\s+", re.MULTILINE)
_BOLD_ASTERISK_RE = re.compile(r"\*\*(.+?)\*\*", re.DOTALL)
_BOLD_UNDERSCORE_RE = re.compile(r"__(.+?)__", re.DOTALL)
_ITALIC_ASTERISK_RE = re.compile(r"(?<!\*)\*([^\*\n]+?)\*(?!\*)")
_ITALIC_UNDERSCORE_RE = re.compile(r"(?<![a-zA-Z0-9_])_([^_\n]+?)_(?![a-zA-Z0-9_])")


def markdown_to_telegram_html(text: str) -> str:
    """Convert standard Markdown (from LLM or bot templates) into safe Telegram HTML.

    Handles:
    - HTML escaping of raw `<`, `>`, `&`
    - Code blocks (```...```) and inline code (`...`)
    - Markdown links `[label](https://...)`
    - Markdown headers `# Heading` -> `<b>Heading</b>`
    - Bullet points `* item` / `- item` -> `• item`
    - Bold `**text**` / `__text__` -> `<b>text</b>`
    - Italic `*text*` / `_text_` -> `<i>text</i>`
    """
    if not text:
        return ""

    placeholders: Dict[str, str] = {}
    counter = 0

    def _stash(html_fragment: str) -> str:
        nonlocal counter
        key = f"\x00PH{counter}\x00"
        counter += 1
        placeholders[key] = html_fragment
        return key

    # 1. Extract fenced code blocks before escaping
    def _replace_code_block(match: re.Match[str]) -> str:
        code = html.escape(match.group(1).strip())
        return _stash(f"<pre><code>{code}</code></pre>")

    working = _CODE_BLOCK_RE.sub(_replace_code_block, text)

    # 2. Extract inline code before escaping
    def _replace_inline_code(match: re.Match[str]) -> str:
        code = html.escape(match.group(1))
        return _stash(f"<code>{code}</code>")

    working = _INLINE_CODE_RE.sub(_replace_inline_code, working)

    # 3. Extract markdown links [label](url) before general HTML escaping
    def _replace_link(match: re.Match[str]) -> str:
        label = html.escape(match.group(1))
        label = _BOLD_ASTERISK_RE.sub(r"<b>\1</b>", label)
        label = _ITALIC_ASTERISK_RE.sub(r"<i>\1</i>", label)
        url = html.escape(match.group(2), quote=True)
        return _stash(f'<a href="{url}">{label}</a>')

    working = _LINK_RE.sub(_replace_link, working)

    # 4. Escape remaining raw HTML characters (&, <, >)
    working = html.escape(working, quote=False)

    # 5. Normalize bullet lists (* item or - item) to • item so leading * doesn't break italics
    working = _BULLET_RE.sub(r"\1• ", working)

    # 6. Convert headers (# Title) to bold
    working = _HEADER_RE.sub(r"<b>\2</b>", working)

    # 7. Convert bold (**text** and __text__)
    working = _BOLD_ASTERISK_RE.sub(r"<b>\1</b>", working)
    working = _BOLD_UNDERSCORE_RE.sub(r"<b>\1</b>", working)

    # 8. Convert italic (*text* and _text_)
    working = _ITALIC_ASTERISK_RE.sub(r"<i>\1</i>", working)
    working = _ITALIC_UNDERSCORE_RE.sub(r"<i>\1</i>", working)

    # 9. Restore stashed placeholders (links, code blocks)
    for key, fragment in placeholders.items():
        working = working.replace(key, fragment)

    return working


def strip_markdown(text: str) -> str:
    """Fallback formatter that strips raw markdown symbols into clean plain text."""
    if not text:
        return ""
    cleaned = _LINK_RE.sub(r"\1 (\2)", text)
    cleaned = _BULLET_RE.sub(r"\1• ", cleaned)
    cleaned = _HEADER_RE.sub(r"\2", cleaned)
    cleaned = _BOLD_ASTERISK_RE.sub(r"\1", cleaned)
    cleaned = _BOLD_UNDERSCORE_RE.sub(r"\1", cleaned)
    cleaned = _ITALIC_ASTERISK_RE.sub(r"\1", cleaned)
    cleaned = _ITALIC_UNDERSCORE_RE.sub(r"\1", cleaned)
    cleaned = _INLINE_CODE_RE.sub(r"\1", cleaned)
    return cleaned
