"""Deterministic Vietnamese currency & percentage canonical token extractor.

DESIGN INVARIANTS (GEMINI.md):
- 0% REGEX LAW: Pure string and character parsing only.
- ZERO TERNARY: Explicit if/else blocks only.
- NO __INIT__.PY: Direct module imports.
"""

import unicodedata

_SPLIT_DELIMS = (
    "/", "|", ";", "(", ")", "[", "]", "{", "}",
    ":", "!", "?", "\"", "'", "\u201c", "\u201d",
    "\u2018", "\u2019", "\n", "\r", "\t",
)
_TRIM_PUNCT = ",.;:()[]{}\"'\u201c\u201d\u2018\u2019!?*<>="

_MULT_UNITS = (
    (frozenset(("t\u1ef7", "ty", "t\u1ec9", "b")), 1_000_000_000),
    (frozenset(("tri\u1ec7u", "trieu", "tr", "m", "củ", "cu")), 1_000_000),
    (frozenset(("ngh\u00ecn", "ng\u00e0n", "nghin", "ngan", "k")), 1_000),
    (frozenset(("\u0111", "\u0111\u1ed3ng", "dong", "vnd", "vn\u0111", "₫")), 1),
)
_PERCENT_SPACED_SECOND = frozenset(("tram", "tr\u0103m"))
_PERCENT_SPACED_FIRST = frozenset(("phan", "ph\u1ea7n"))
FOREIGN_CURRENCY_CODES = frozenset((
    "usd", "eur", "jpy", "gbp", "chf", "cny", "aud", "cad", "sgd", "hkd", "thb", "krw",
    "myr", "nzd", "idr", "inr", "twd", "php", "aed", "sar", "rub", "sek", "nok", "dkk",
    "$", "€", "¥", "£", "₩", "₹", "₽", "฿", "₱",
))
_NEGATIVE_SIGNS = ("-", "−", "﹣", "－")


def _clean_token(tok: str) -> str:
    return strip_numeric_punctuation(tok, _TRIM_PUNCT)


def strip_numeric_punctuation(token: str, punctuation: str) -> str:
    """Keep a leading decimal separator and arithmetic sign with the number."""
    leading = punctuation.replace(".", "").replace(",", "").replace("+", "")
    return token.strip().lstrip(leading).rstrip(punctuation)


def _is_digits_only(text: str) -> bool:
    if not text:
        return False
    for ch in text:
        if not ("0" <= ch <= "9"):
            return False
    return True


def parse_localized_number(raw_num: str, allow_decimal: bool = True, *, prefer_decimal: bool = False):
    """Parse Vietnamese formatted number (thousands '.' or ',' and decimals) into float/int."""
    if not raw_num or len(raw_num) > 64:
        return None
    if any(char.isspace() for char in raw_num):
        groups = raw_num.split()
        if len(groups) < 2 or not _group_start(groups[0]):
            return None
        if any(len(group) != 3 or not _is_digits_only(group) for group in groups[1:-1]):
            return None
        last = groups[-1]
        if not _space_group(last):
            return None
        return parse_localized_number("".join(groups), allow_decimal, prefer_decimal=True)
    if allow_decimal and raw_num[0] in (".", ",") and _is_digits_only(raw_num[1:]):
        return float("0." + raw_num[1:])
    for ch in raw_num:
        if not (("0" <= ch <= "9") or ch in (".", ",")):
            return None
    if raw_num[0] in (".", ",") or raw_num[-1] in (".", ","):
        return None

    dot_cnt = raw_num.count(".")
    comma_cnt = raw_num.count(",")
    if dot_cnt > 0 and comma_cnt > 0:
        decimal_sep = "."
        grouping_sep = ","
        if raw_num.rfind(",") > raw_num.rfind("."):
            decimal_sep = ","
            grouping_sep = "."
        if not allow_decimal or raw_num.count(decimal_sep) != 1:
            return None
        int_part, dec_part = raw_num.split(decimal_sep)
        if not _is_standalone_grouped_int(int_part) or not _is_digits_only(dec_part):
            return None
        return float(int_part.replace(grouping_sep, "") + "." + dec_part)

    if dot_cnt > 1 or comma_cnt > 1:
        sep = "."
        if comma_cnt > 1:
            sep = ","
        segs = raw_num.split(sep)
        if not _is_digits_only(segs[0]) or not (1 <= len(segs[0]) <= 3) or segs[0][0] == "0":
            return None
        for seg in segs[1:]:
            if not _is_digits_only(seg) or len(seg) != 3:
                return None
        return int("".join(segs))

    if dot_cnt == 1 or comma_cnt == 1:
        sep = "."
        if comma_cnt == 1:
            sep = ","
        left, right = raw_num.split(sep)
        if not _is_digits_only(left) or not _is_digits_only(right):
            return None
        if not prefer_decimal and len(right) == 3 and not left.startswith("0") and 1 <= len(left) <= 3:
            return int(left + right)
        if allow_decimal:
            return float(f"{left}.{right}")
        return None

    if _is_digits_only(raw_num):
        return int(raw_num)
    return None


def split_numeric_unit(token: str) -> tuple[str, str]:
    """Separate a numeric prefix from its unit and retain any leading sign."""
    for index, char in enumerate(token):
        if index == 0 and (char == "+" or char in _NEGATIVE_SIGNS):
            continue
        if not ("0" <= char <= "9" or char in (".", ",") or char.isspace()):
            if index == 1 and (token[0] == "+" or token[0] in _NEGATIVE_SIGNS):
                return "", token
            return token[:index], token[index:]
    return token, ""


def _group_start(text):
    return 1 <= len(text) <= 3 and text[0] != "0" and _is_digits_only(text)


def _space_group(text):
    if len(text) < 3 or not _is_digits_only(text[:3]):
        return False
    return len(text) == 3 or text[3] in ".," and _is_digits_only(text[4:])


def _join_space_grouped_numbers(words):
    """Keep a space-grouped currency amount together before scanning its unit."""
    joined = []
    start = 0
    while start < len(words):
        first = words[start]
        end = start + 1
        if first.startswith(("+", *_NEGATIVE_SIGNS)):
            first = first[1:]
        unit = ""
        if _group_start(first):
            while end < len(words):
                number, suffix = split_numeric_unit(words[end])
                if not _space_group(number):
                    break
                end += 1
                unit = suffix
                if unit or len(number) != 3:
                    break
        if end > start + 1:
            if not unit and end < len(words):
                unit = words[end]
            prefix = ""
            if start:
                prefix = words[start - 1]
            if (unit in FOREIGN_CURRENCY_CODES or vnd_multiplier(unit)
                    or prefix in FOREIGN_CURRENCY_CODES or vnd_multiplier(prefix) == 1):
                joined.append(" ".join(words[start:end]))
            else:
                joined.extend(words[start:end])
        else:
            joined.append(words[start])
        start = end
    return joined


def split_currency_prefix(token: str) -> tuple[str, ...]:
    """Separate an attached currency prefix while leaving unrelated codes intact."""
    for width in (3, 2, 1):
        prefix = token[:width]
        rest = token[width:]
        if prefix in FOREIGN_CURRENCY_CODES or vnd_multiplier(prefix) == 1:
            number, _ = split_numeric_unit(rest)
            if parse_localized_number(number.removeprefix("+")) is not None or number.startswith(_NEGATIVE_SIGNS):
                return prefix, rest
    return (token,)


def numeric_words(text, punctuation=_TRIM_PUNCT, *, keep_slash=False):
    """Tokenize financial text before applying context and currency rules."""
    work = unicodedata.normalize("NFC", str(text)).lower()
    boundary = "\x00"
    for delimiter in _SPLIT_DELIMS:
        if delimiter == "/" and keep_slash:
            work = work.replace("/", " / ")
        elif delimiter in work:
            work = work.replace(delimiter, " " + boundary + " ")
    pieces = []
    for raw in work.split():
        clean = strip_numeric_punctuation(raw, punctuation)
        if clean:
            pieces.extend(split_currency_prefix(clean))
        if raw.endswith((".", ",")) and raw != clean:
            pieces.append(boundary)
    return [word for word in _join_space_grouped_numbers(pieces) if word != boundary]


def is_negative_number(words: list[str], index: int) -> bool:
    if words[index].startswith(_NEGATIVE_SIGNS):
        return True
    if index > 0 and (vnd_multiplier(words[index - 1]) == 1 or words[index - 1] in FOREIGN_CURRENCY_CODES):
        index -= 1
    return index > 0 and words[index - 1] in (*_NEGATIVE_SIGNS, "âm", "am")


def has_foreign_currency(words: list[str], index: int, attached_unit: str = "") -> bool:
    if attached_unit in FOREIGN_CURRENCY_CODES:
        return True
    if index > 0 and words[index - 1] in FOREIGN_CURRENCY_CODES:
        # A marker immediately following an earlier number or multiplier
        # belongs to that expression, including in mixed-currency sentences.
        previous_number = ""
        if index > 1:
            previous_number, previous_unit = split_numeric_unit(words[index - 2])
            if previous_unit and not vnd_multiplier(previous_unit):
                previous_number = ""
        previous_multiplier = index > 2 and vnd_multiplier(words[index - 2]) > 1
        if not previous_number and not previous_multiplier:
            return True
    end = index + 1
    if not attached_unit and end < len(words) and vnd_multiplier(words[end]) > 1:
        end += 1
    return end < len(words) and words[end] in FOREIGN_CURRENCY_CODES


def _is_standalone_grouped_int(raw_num: str) -> bool:
    """True strictly for thousand-grouped currency numbers like 50.000.000 or 500.000."""
    dot_cnt = raw_num.count(".")
    comma_cnt = raw_num.count(",")
    if dot_cnt > 0 and comma_cnt > 0:
        return False
    if dot_cnt == 0 and comma_cnt == 0:
        return False
    sep = "."
    if comma_cnt > 0:
        sep = ","
    segs = raw_num.split(sep)
    if len(segs) < 2:
        return False
    if not _is_digits_only(segs[0]) or not (1 <= len(segs[0]) <= 3) or segs[0][0] == "0":
        return False
    for seg in segs[1:]:
        if not _is_digits_only(seg) or len(seg) != 3:
            return False
    return True


def vnd_multiplier(unit_str: str) -> int:
    for tokens, mult in _MULT_UNITS:
        if unit_str in tokens:
            return mult
    return 0


def _format_pct_token(raw_num: str):
    if not raw_num or len(raw_num) > 64:
        return None
    norm = raw_num.removeprefix("+").replace(",", ".")
    if norm.startswith("."):
        norm = "0" + norm
    if "." in norm:
        parts = norm.split(".")
        if len(parts) != 2 or not _is_digits_only(parts[0]) or not _is_digits_only(parts[1]):
            return None
        dec = parts[1].rstrip("0")
        int_part = str(int(parts[0]))
        if dec:
            return f"~pct_{int_part}_{dec}"
        return f"~pct_{int_part}"
    if _is_digits_only(norm):
        return f"~pct_{int(norm)}"
    return None


def extract_canonical_numeric_tokens(text: str, max_tokens: int = 32) -> list:
    """Extract canonical numeric tokens (~vnd_50000000, ~pct_0_03) without regex or ternaries."""
    if not text:
        return []
    raw_words = numeric_words(text)
    if not raw_words:
        return []

    out = []
    seen = set()

    def _add(tok: str):
        if tok and tok not in seen:
            seen.add(tok)
            out.append(tok)

    n_words = len(raw_words)
    for idx in range(n_words):
        if len(out) >= max_tokens:
            break
        tok = raw_words[idx]
        if is_negative_number(raw_words, idx):
            continue

        # 1. Attached percentage (e.g., 0,03% / 0.03%)
        if tok.endswith("%") and len(tok) > 1:
            pct_tok = _format_pct_token(tok[:-1].strip())
            if pct_tok:
                _add(pct_tok)
                continue

        # 2. Spaced percentage (e.g., 0,03 % or 0,03 phần trăm)
        if idx + 1 < n_words:
            nxt = _clean_token(raw_words[idx + 1])
            if nxt == "%":
                pct_tok = _format_pct_token(tok)
                if pct_tok:
                    _add(pct_tok)
                    continue
            if idx + 2 < n_words and nxt in _PERCENT_SPACED_FIRST:
                nxt2 = _clean_token(raw_words[idx + 2])
                if nxt2 in _PERCENT_SPACED_SECOND:
                    pct_tok = _format_pct_token(tok)
                    if pct_tok:
                        _add(pct_tok)
                        continue

        # A foreign currency marker applies to the whole monetary expression,
        # including multiplier phrases such as "100 triệu USD".
        raw_number, unit_part = split_numeric_unit(tok)
        if has_foreign_currency(raw_words, idx, unit_part):
            continue

        mult = vnd_multiplier(unit_part)
        if not unit_part:
            if idx + 1 < n_words:
                mult = vnd_multiplier(raw_words[idx + 1])
            if not mult and idx > 0 and vnd_multiplier(raw_words[idx - 1]) == 1:
                mult = 1
        if mult:
            val = parse_localized_number(raw_number.removeprefix("+"))
            if val is not None:
                vnd_val = round(val * mult)
                if 1_000 <= vnd_val <= 10_000_000_000_000:
                    _add(f"~vnd_{vnd_val}")
                    continue

        # Standalone thousand-grouped VND figure (e.g., 50.000.000 or 500.000).
        unsigned = tok.removeprefix("+")
        if _is_standalone_grouped_int(unsigned):
            val = parse_localized_number(unsigned, allow_decimal=False)
            if isinstance(val, int) and val >= 10_000 and val <= 10_000_000_000_000:
                _add(f"~vnd_{val}")

    return out[:max_tokens]
