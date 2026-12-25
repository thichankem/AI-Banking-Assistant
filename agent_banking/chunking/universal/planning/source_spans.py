"""Helpers for source regions, exact offsets, and visible text."""

def is_furniture_block(block):
    """Return whether a block originates from a document furniture region."""
    region = block.get("provenance", {}).get("region", "body")
    return str(region).startswith("furniture:")


def section_region(block):
    """Return the top-level region name prefix for a block's provenance region."""
    return block.get("provenance", {}).get("region", "body").split(":", 1)[0]


def build_lead_in(blocks):
    """Join visible blocks with blank lines and return (text, source_spans, block_ids)."""
    non_empty = [b for b in (blocks or []) if has_visible_text(b.get("text", ""))]
    if not non_empty:
        return "", [], []
    parts = []
    spans = []
    ids = []
    offset = 0
    for b in non_empty:
        txt = b["text"]
        b_len = len(txt)
        source_start = b.get("source_start", 0)
        parts.append(txt)
        ids.append(b["id"])
        spans.append({
            "block_id": b["id"],
            "start": source_start,
            "end": source_start + b_len,
            "chunk_start": offset,
            "chunk_end": offset + b_len,
        })
        offset += b_len + 2
    return "\n\n".join(parts), spans, ids


def find_word_starts(text):
    """Return starting character indices of every whitespace-delimited token in text."""
    starts = []
    in_word = False
    for i, ch in enumerate(text):
        if not ch.isspace():
            if not in_word:
                starts.append(i)
                in_word = True
        else:
            in_word = False
    return starts


from agent_banking.config.settings import settings

_BOUND_RULES = settings.get("chunking.rules.boundaries")
_SHORT_ABBREVIATIONS = frozenset(_BOUND_RULES["short_abbreviations"])
_MAX_ABBREV_TOKEN_LEN = _BOUND_RULES["max_abbrev_token_len"]
_SENTENCE_PUNCTUATION = tuple(_BOUND_RULES["sentence_punctuation"])
_SENTENCE_CLOSING = tuple(_BOUND_RULES["sentence_closing"])
_SENTENCE_OPENING = ('"', "'", "“", "‘", "«", "(", "[")
_INVISIBLE_TEXT_CHARS = _BOUND_RULES["invisible_text_chars"]


def _is_probable_abbreviation(raw_token):
    """Return whether raw_token matches known short abbreviations or dotted initials."""
    lowered = raw_token.strip().casefold()
    if not lowered or lowered in _SHORT_ABBREVIATIONS:
        return True
    stem = lowered[:-1]
    # Single initials and dotted initials are usually abbreviations.
    return all(len(part) == 1 and part.isalpha() for part in stem.split("."))


def find_sentence_gap_ends(text, use_decision_for_dots=True, cache=None, ir=None):
    """Find character offsets immediately following sentence or newline breaks."""
    ends = []
    ambiguous_dots = []
    i = 0
    word_start = 0
    first_word_start = None
    punctuation = _SENTENCE_PUNCTUATION
    closing = _SENTENCE_CLOSING
    n = len(text)
    while i < n:
        if first_word_start is None and not text[i].isspace():
            first_word_start = i
        if text[i] in ('\r', '\n'):
            while i < n and text[i] in ('\r', '\n'):
                i += 1
            ends.append(i)
            word_start = i
            first_word_start = None
        elif text[i] in punctuation:
            dot_index = i
            token_length = i + 1 - word_start
            if token_length <= _MAX_ABBREV_TOKEN_LEN:
                raw_token = text[word_start:i + 1]
            else:
                raw_token = ""
            i += 1
            while i < n and text[i] in punctuation:
                i += 1
            single_period = text[dot_index] == "." and i == dot_index + 1
            while i < n and text[i] in closing:
                i += 1
            if i < n and text[i].isspace():
                line_gap = False
                while i < n and text[i].isspace():
                    if text[i] in ('\r', '\n'):
                        line_gap = True
                    i += 1
                starts_line = word_start == first_word_start
                word_start = i
                next_word = i
                while next_word < n and text[next_word] in _SENTENCE_OPENING:
                    next_word += 1
                if line_gap:
                    ends.append(i)
                    first_word_start = None
                elif next_word < n and text[next_word].isalnum():
                    if single_period and token_length <= _MAX_ABBREV_TOKEN_LEN:
                        numeric_label = starts_line and raw_token[:-1].replace(".", "").isdecimal()
                        if numeric_label:
                            continue
                        if _is_probable_abbreviation(raw_token):
                            if use_decision_for_dots:
                                ambiguous_dots.append((dot_index, i, raw_token))
                        elif text[next_word].isupper() or text[next_word].isdigit():
                            ends.append(i)
                        elif use_decision_for_dots:
                            ambiguous_dots.append((dot_index, i, raw_token))
                    else:
                        ends.append(i)
        else:
            if text[i].isspace():
                word_start = i + 1
            i += 1
    if ambiguous_dots:
        from ..enrichment.decisions.engine import decide_period_boundaries

        valid_dot_breaks = decide_period_boundaries(text, ambiguous_dots, cache=cache, ir=ir)
        for gap_end in valid_dot_breaks:
            ends.append(gap_end)
        ends.sort()
    return ends


def normalize(text):
    """Collapse consecutive whitespace in text into single spaces."""
    return " ".join(str(text).split())


def has_visible_text(text):
    """Return whether text contains any non-whitespace, non-invisible character."""
    return any(not char.isspace() and char not in _INVISIBLE_TEXT_CHARS for char in text)
