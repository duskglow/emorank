"""Deterministic text chunking and email quote/forward/signature stripping utilities."""

from __future__ import annotations

import re

# Reply attribution headers commonly placed above quoted threads
_REPLY_HEADER_RE = re.compile(
    r"^\s*On\s+.{3,160}\s+wrote:\s*$",
    re.IGNORECASE,
)

# Forwarded message delimiter banners
_FORWARD_BANNER_RE = re.compile(
    r"^\s*(?:-{2,}\s*(?:Forwarded message|Original Message)\s*-{2,}|Begin forwarded message:)\s*$",
    re.IGNORECASE,
)

# Email metadata header lines (From:, Sent:, Date:, To:, Cc:, Subject:)
_EMAIL_HEADER_LINE_RE = re.compile(
    r"^\s*(?:From|Sent|Date|To|Cc|Bcc|Subject|Reply-To)\s*:\s*.+$",
    re.IGNORECASE,
)

# Email signature delimiters: RFC 3676 "-- ", "--", horizontal rules "___", "----", and mobile footers
_SIGNATURE_DELIM_RE = re.compile(
    r"^\s*(?:--+|__+|—{2,})\s*$",
)
_MOBILE_SIGNATURE_RE = re.compile(
    r"^\s*(?:Sent from my\s+.+|Sent from\s+(?:Mail|Yahoo Mail|Proton\s*Mail|Outlook)\b.*|Get Outlook for\s+.+)\s*$",
    re.IGNORECASE,
)

# Bare greetings ("Hi Jordan,", "Dear Team,") and bare sign-offs ("Best, Morgan", "Kind regards, Leasing Office")
_BARE_GREETING_RE = re.compile(
    r"^(?:hi|hello|hey|dear|good\s+(?:morning|afternoon|evening))\b[^.!?]{0,60},?\s*$",
    re.IGNORECASE,
)
_BARE_SIGNOFF_RE = re.compile(
    r"^(?:(?:best|kind|warm|many|sincere)\s+regards|best\s+wishes|best|regards|sincerely|cheers|respectfully|cordially|warmly|yours\s+(?:truly|sincerely)|thanks\s+again|thank\s+you|thanks|thx)\s*,?\s*(?:[^.!?]{0,60})?\s*$",
    re.IGNORECASE,
)

# Common abbreviations that should not trigger a sentence split
_ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "fig",
    "no", "inc", "ltd", "corp", "co", "dept", "est", "approx", "vol", "rev",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct",
    "nov", "dec", "mon", "tue", "wed", "thu", "fri", "sat", "sun",
    "e.g", "i.e", "u.s", "u.k", "a.m", "p.m",
}

# Candidate sentence boundary: terminal punctuation followed by whitespace and a likely sentence start
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")


def strip_email_quotes(text: str) -> str:
    """Remove '>' quoted reply lines, 'On ... wrote:' attributions, forwarded blocks, and signatures."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")

    cleaned: list[str] = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()

        # Drop forwarded message blocks completely (banner + everything after it)
        if _FORWARD_BANNER_RE.match(stripped):
            break

        # Drop email signatures (RFC 3676 '-- ', horizontal rules '___'/'----', mobile footers)
        if _SIGNATURE_DELIM_RE.match(stripped) or _MOBILE_SIGNATURE_RE.match(stripped):
            break

        # Drop '>' quoted lines (including nested '>>', '> >')
        if stripped.startswith(">"):
            i += 1
            continue

        # Drop 'On <date>, <sender> wrote:' attribution headers (single-line or wrapped 2-line)
        if _REPLY_HEADER_RE.match(stripped):
            i += 1
            continue
        if (
            stripped.lower().startswith("on ")
            and i + 1 < n
            and lines[i + 1].strip().lower().endswith("wrote:")
        ):
            i += 2
            continue

        # Detect inline forwarded header block (2+ consecutive From:/Sent:/To:/Subject: lines)
        if _EMAIL_HEADER_LINE_RE.match(stripped):
            j = i
            header_count = 0
            while j < n and (
                _EMAIL_HEADER_LINE_RE.match(lines[j].strip()) or lines[j].strip() == ""
            ):
                if _EMAIL_HEADER_LINE_RE.match(lines[j].strip()):
                    header_count += 1
                j += 1
            if header_count >= 2:
                # Truncate forwarded thread starting at the header block
                break

        cleaned.append(line)
        i += 1

    # Collapse 3+ consecutive newlines down to 2
    result = "\n".join(cleaned)
    result = re.sub(r"\n{3,}", "\n\n", result)
    return result.strip()


def _is_bare_greeting_or_signoff(chunk: str, min_words: int = 4) -> bool:
    """Return True for short non-substantive chunks (< min_words) or bare greetings/sign-offs."""
    words = chunk.split()
    word_count = len(words)
    if word_count < min_words:
        return True
    # Catch 4-6 word bare greetings/sign-offs like "Kind regards, Leasing Office"
    if word_count <= 6 and not any(p in chunk for p in (".", "!", "?")):
        if _BARE_GREETING_RE.match(chunk) or _BARE_SIGNOFF_RE.match(chunk):
            return True
    return False


def _ends_with_abbreviation(segment: str) -> bool:
    """Return True if segment ends with a known abbreviation like 'Dr.' or 'e.g.'."""
    stripped = segment.rstrip("\"' )]")
    if not stripped.endswith("."):
        return False
    token = stripped[:-1].split()[-1].lower() if stripped[:-1].split() else ""
    token = token.lstrip("\"'([")
    if token in _ABBREVIATIONS:
        return True
    # Single initial letter like "J." or "A."
    if len(token) == 1 and token.isalpha():
        return True
    return False


def _split_sentences(paragraph: str) -> list[str]:
    """Split a single paragraph into clean sentences while protecting abbreviations."""
    # Preserve explicit bullet/list lines as separate units if the paragraph has line breaks
    raw_lines = [ln.strip() for ln in paragraph.split("\n") if ln.strip()]
    if len(raw_lines) > 1 and all(
        re.match(r"^(?:[-*•]|\d+[.)])\s+", ln) for ln in raw_lines
    ):
        return raw_lines

    joined = " ".join(raw_lines)
    if not joined:
        return []

    raw_parts = _SENTENCE_SPLIT_RE.split(joined)
    merged: list[str] = []
    for part in raw_parts:
        part = part.strip()
        if not part:
            continue
        if merged and _ends_with_abbreviation(merged[-1]):
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)
    return merged


def _split_long_chunk(chunk: str, max_chars: int) -> list[str]:
    """Split an unusually long sentence on clause/whitespace boundaries without losing words."""
    if len(chunk) <= max_chars:
        return [chunk]

    parts: list[str] = []
    remaining = chunk.strip()
    while len(remaining) > max_chars:
        window = remaining[:max_chars]
        # Prefer splitting on semicolon, em-dash, comma, or whitespace near the end of window
        split_pos = -1
        for sep in ("; ", " — ", " - ", ", "):
            pos = window.rfind(sep)
            if pos >= max_chars // 2:
                split_pos = pos + len(sep)
                break
        if split_pos == -1:
            ws_pos = window.rfind(" ")
            split_pos = ws_pos if ws_pos > 0 else max_chars
        head = remaining[:split_pos].strip()
        if head:
            parts.append(head)
        remaining = remaining[split_pos:].strip()
    if remaining:
        parts.append(remaining)
    return parts


def split_into_chunks(
    text: str,
    strip_quotes: bool = False,
    max_chars: int = 400,
    filter_short_chunks: bool = True,
    min_words: int = 4,
) -> list[str]:
    """Split raw text into paragraph/sentence chunks ready for axis projection.

    Args:
        text: Input document text.
        strip_quotes: If True, strip '>' quoted replies, forwarded blocks, and signatures first.
        max_chars: Soft maximum character length per chunk for very long unpunctuated spans.
        filter_short_chunks: If True, drop chunks with fewer than `min_words` words and bare
            greetings/sign-offs whenever at least one substantive chunk exists (falls back to
            all chunks for tiny messages like "Thanks!").
        min_words: Minimum word count threshold when `filter_short_chunks` is enabled.

    Returns:
        List of cleaned chunk strings (empty list if nothing remains after stripping).
    """
    processed = strip_email_quotes(text) if strip_quotes else text.replace("\r\n", "\n").replace("\r", "\n")
    processed = processed.strip()
    if not processed:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", processed) if p.strip()]
    chunks: list[str] = []
    for para in paragraphs:
        for sentence in _split_sentences(para):
            for piece in _split_long_chunk(sentence, max_chars=max_chars):
                cleaned = piece.strip()
                if cleaned and any(ch.isalnum() for ch in cleaned):
                    chunks.append(cleaned)

    if filter_short_chunks and chunks:
        substantive = [c for c in chunks if not _is_bare_greeting_or_signoff(c, min_words=min_words)]
        if substantive:
            return substantive

    return chunks
