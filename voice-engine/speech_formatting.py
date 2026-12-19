"""Convert Markdown answers to natural Piper input without altering the source text."""

from __future__ import annotations

import re
from urllib.parse import urlparse


_MARKDOWN_LINK = re.compile(r"!?(?:\[([^\]]*)\])\((?:<([^>]+)>|([^\s)]+))(?:\s+[^)]*)?\)")
_AUTOLINK = re.compile(r"<((?:https?://|mailto:)[^>]+)>", re.IGNORECASE)
_EMAIL_AUTOLINK = re.compile(r"<([^<>@\s]+@[^<>@\s]+)>")
_INLINE_CODE = re.compile(r"`+([^`\n]+?)`+")
_REFERENCE_DEFINITION = re.compile(r"(?m)^\s{0,3}\[[^\]]+\]:\s+\S+.*$")
_REFERENCE_LINK = re.compile(r"\[([^\]]+)\]\s*\[[^\]]*\]")


def _url_label(url: str) -> str:
    parsed = urlparse(url if ":" in url else f"https://{url}")
    host = parsed.hostname
    if host:
        return host.removeprefix("www.")
    if url.lower().startswith("mailto:"):
        return url[7:].replace("@", " at ")
    return "link"


def _replace_markdown_link(match: re.Match[str]) -> str:
    label = match.group(1).strip()
    url = match.group(2) or match.group(3) or ""
    if label:
        return label
    return _url_label(url)


def _format_list_item(line: str) -> str:
    item = re.sub(r"^\s*(?:[-+*]|\d+[.)])\s+", "", line).strip()
    if item and not re.search(r"[.!?;:]\s*[\])}'\"`*_]*$", item):
        item += "."
    return item


def _replace_fenced_code(text: str) -> str:
    output: list[str] = []
    opened: tuple[str, int] | None = None
    for line in text.splitlines():
        match = re.match(r"^\s{0,3}(`{3,}|~{3,})(.*)$", line)
        if opened is None and match:
            fence = match.group(1)
            opened = (fence[0], len(fence))
            continue
        if opened is not None:
            if match:
                fence = match.group(1)
                if fence[0] == opened[0] and len(fence) >= opened[1] and not match.group(2).strip():
                    opened = None
                    output.append("I've included a code example on screen.")
            continue
        output.append(line)
    if opened is not None:
        output.append("I've included a code example on screen.")
    return "\n".join(output)


def markdown_to_speech(text: str) -> str:
    """Strip Markdown syntax while preserving prose and meaningful technical text."""
    if not text:
        return ""

    # Code is visible to the visitor; reading raw source aloud is rarely useful.
    result = _replace_fenced_code(text)
    result = _REFERENCE_DEFINITION.sub("", result)
    result = _REFERENCE_LINK.sub(r"\1", result)
    result = _MARKDOWN_LINK.sub(_replace_markdown_link, result)
    result = _AUTOLINK.sub(lambda match: _url_label(match.group(1)), result)
    result = _EMAIL_AUTOLINK.sub(lambda match: match.group(1).replace("@", " at "), result)
    result = _INLINE_CODE.sub(lambda match: match.group(1), result)
    result = re.sub(r"</?[A-Za-z][A-Za-z0-9-]*(?:\s+[^<>]*?)?/?>", "", result)

    # In a title-like construction, a colon before emphasized text is a spoken pause.
    result = re.sub(r":\s+(?=(?:\*\*|__|\*)\S)", ". ", result)

    # Remove block syntax one line at a time so ordinary punctuation remains intact.
    cleaned_lines: list[str] = []
    for line in result.splitlines():
        stripped = line.strip()
        if not stripped or re.fullmatch(r"(?:-{3,}|\*{3,}|_{3,})", stripped):
            cleaned_lines.append("")
            continue
        if re.match(r"^\s{0,3}#{1,6}\s+", line):
            line = re.sub(r"^\s{0,3}#{1,6}\s+", "", line)
            line = line.rstrip().rstrip(":")
            if line and not re.search(r"[.!?]$", line):
                line += "."
        elif re.match(r"^\s*(?:[-+*]|\d+[.)])\s+", line):
            line = _format_list_item(line)
        else:
            line = re.sub(r"^\s{0,3}>\s?", "", line)
            # Markdown table separators are layout, not speech.
            if re.fullmatch(r"\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*", line):
                cleaned_lines.append("")
                continue
            if "|" in line and line.strip().startswith("|"):
                cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
                line = ", ".join(cell for cell in cells if cell)
        cleaned_lines.append(line)

    result = "\n".join(cleaned_lines)
    result = re.sub(r"(?<!\w)(\*\*|__|~~)(?=\S)(.+?)(?<=\S)\1(?!\w)", r"\2", result, flags=re.DOTALL)
    result = re.sub(r"(?<!\w)\*([^*\n]+)\*(?!\w)", r"\1", result)
    result = re.sub(r"(?<!\w)_([^_\n]+)_(?!\w)", r"\1", result)
    result = re.sub(r"~~([^~\n]+)~~", r"\1", result)

    # Remaining asterisks/backticks/hash markers are malformed or stray Markdown.
    result = result.replace("`", "").replace("*", "")
    result = re.sub(r"(?m)^\s{0,3}#{1,6}\s*", "", result)
    result = re.sub(r"\s*&\s*", " and ", result)
    result = re.sub(r"[ \t]+", " ", result)
    result = re.sub(r" *\n *", "\n", result)
    result = re.sub(r"\n{3,}", "\n\n", result)
    return result.strip()
