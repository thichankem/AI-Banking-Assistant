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
_VI_NUMBER_WORDS = frozenset((
    "không", "khong", "linh", "lẻ", "le", "một", "mot", "mốt", "hai", "ba",
    "bốn", "bon", "tư", "tu", "năm", "nam", "lăm", "lam", "nhăm", "sáu", "sau",
    "bảy", "bay", "bẩy", "tám", "tam", "chín", "chin", "mười", "muoi", "mươi",
    "trăm", "tram", "nghìn", "nghin", "ngàn", "ngan", "triệu", "trieu",
    "tỷ", "ty", "tỉ", "ti", "phẩy", "phay", "chấm", "cham", "rưỡi", "ruoi", "đồng", "dong",
))


def _strip_parenthetical_number_words(text: str) -> str:
    """Remove spelled-out parenthetical number glosses (e.g. '2.5 (two point five) billion') without regex."""
    if "(" not in text or ")" not in text:
        return text
    out = []
    pos = 0
    length = len(text)
    while pos < length:
        if text[pos] == "(":
            close_pos = text.find(")", pos + 1)
            if close_pos != -1 and close_pos - pos <= 64:
                prev_pos = pos - 1
                while prev_pos >= 0 and text[prev_pos].isspace():
                    prev_pos -= 1
                preceded_by_digit = prev_pos >= 0 and ("0" <= text[prev_pos] <= "9")
                inner = text[pos + 1:close_pos].strip()
                has_digit = any("0" <= ch <= "9" for ch in inner)
                tokens = [tok.strip(".,;:-") for tok in inner.split()]
                tokens = [tok for tok in tokens if tok]
                if (
                    preceded_by_digit
                    and not has_digit
                    and 1 <= len(tokens) <= 12
                    and all(tok in _VI_NUMBER_WORDS for tok in tokens)
                ):
                    out.append(" ")
                    pos = close_pos + 1
                    continue
        out.append(text[pos])
        pos += 1
    return "".join(out)


def _clean_token(tok: str) -> str:
    """Trim surrounding punctuation while keeping leading decimal/sign characters."""
    return strip_numeric_punctuation(tok, _TRIM_PUNCT)


def strip_numeric_punctuation(token: str, punctuation: str) -> str:
    """Keep a leading decimal separator and arithmetic sign with the number."""
    leading = punctuation.replace(".", "").replace(",", "").replace("+", "")
    return token.strip().lstrip(leading).rstrip(punctuation)


def _is_digits_only(text: str) -> bool:
    """Return True when text is non-empty and contains only ASCII digits."""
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
    """Return True for a valid 1-to-3-digit leading group not starting with zero."""
    return 1 <= len(text) <= 3 and text[0] != "0" and _is_digits_only(text)


def _space_group(text):
    """Return True for a 3-digit continuation group with optional decimal tail."""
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
    work = _strip_parenthetical_number_words(unicodedata.normalize("NFC", str(text)).lower())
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


def _is_range_left_token(words: list[str], dash_idx: int) -> bool:
    """Return True when a space-separated hyphen acts as a range separator (e.g. '10 - 50 million')."""
    if dash_idx <= 0:
        return False
    prev_tok = words[dash_idx - 1]
    if not prev_tok:
        return False
    if prev_tok.endswith("%") or vnd_multiplier(prev_tok) > 0 or prev_tok in FOREIGN_CURRENCY_CODES:
        return True
    num_part, unit_part = split_numeric_unit(prev_tok)
    if num_part and (vnd_multiplier(unit_part) > 0 or unit_part in FOREIGN_CURRENCY_CODES or unit_part == "%"):
        return True
    if _is_standalone_grouped_int(prev_tok):
        return True
    if parse_localized_number(prev_tok, allow_decimal=True) is not None:
        if dash_idx >= 2 and words[dash_idx - 2] in ("âm", "am", "=", ":", "là", "bằng"):
            return False
        if dash_idx + 1 < len(words):
            rhs_tok = words[dash_idx + 1]
            rhs_num, rhs_unit = split_numeric_unit(rhs_tok)
            if vnd_multiplier(rhs_unit) > 0 or rhs_unit in FOREIGN_CURRENCY_CODES or rhs_tok.endswith("%"):
                return True
            if dash_idx + 2 < len(words) and (
                vnd_multiplier(words[dash_idx + 2]) > 0 or words[dash_idx + 2] in FOREIGN_CURRENCY_CODES
            ):
                return True
            if _is_standalone_grouped_int(rhs_num):
                return True
    return False


def is_negative_number(words: list[str], index: int) -> bool:
    """Return True when the token at index is negated by a sign or Vietnamese negative cue."""
    if words[index].startswith(_NEGATIVE_SIGNS):
        return True
    if index > 0 and (vnd_multiplier(words[index - 1]) == 1 or words[index - 1] in FOREIGN_CURRENCY_CODES):
        index -= 1
    if index > 0 and words[index - 1] in ("âm", "am"):
        return True
    if index > 0 and words[index - 1] in _NEGATIVE_SIGNS:
        if _is_range_left_token(words, index - 1):
            return False
        return True
    return False


def has_foreign_currency(words: list[str], index: int, attached_unit: str = "") -> bool:
    """Return True when the numeric token at index is qualified by a foreign currency marker."""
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
    """Map a Vietnamese or abbreviated VND unit token to its numeric multiplier, or 0."""
    for tokens, mult in _MULT_UNITS:
        if unit_str in tokens:
            return mult
    return 0


def _format_pct_token(raw_num: str):
    """Format a raw numeric string as a canonical ~pct_* token, or None if invalid."""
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
        """Append tok to out if non-empty and not already recorded."""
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

        # 2. Spaced percentage (e.g., 0,03 % or 0,03 percent in Vietnamese)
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
        # including multiplier phrases such as "100 million USD" in Vietnamese.
        raw_number, unit_part = split_numeric_unit(tok)
        if has_foreign_currency(raw_words, idx, unit_part):
            continue

        mult = vnd_multiplier(unit_part)
        if mult == 1_000_000_000 and not unit_part and idx + 1 < n_words:
            if _clean_token(raw_words[idx + 1]) in ("lệ", "le", "giá", "trọng", "suất", "suat", "số"):
                mult = 0
        if not unit_part:
            if idx + 1 < n_words:
                next_mult = vnd_multiplier(raw_words[idx + 1])
                if next_mult == 1_000_000_000 and idx + 2 < n_words:
                    if _clean_token(raw_words[idx + 2]) in ("lệ", "le", "giá", "trọng", "suất", "suat", "số"):
                        next_mult = 0
                if next_mult > 1 and raw_number.isdigit() and 1990 <= int(raw_number) <= 2099:
                    year_cues = ("năm", "nam", "niên", "quý", "quy", "tháng", "thang", "giai")
                    if any(w in year_cues for w in raw_words[max(0, idx - 4):idx]):
                        next_mult = 0
                mult = next_mult
            if not mult and idx > 0 and vnd_multiplier(raw_words[idx - 1]) == 1:
                mult = 1
        if mult:
            val = parse_localized_number(raw_number.removeprefix("+"))
            if val is not None:
                vnd_val = round(val * mult)
                if 1_000 <= vnd_val <= 10_000_000_000_000_000:
                    _add(f"~vnd_{vnd_val}")
                    continue

        # Standalone thousand-grouped VND figure (e.g., 50.000.000 or 500.000).
        unsigned = tok.removeprefix("+")
        if _is_standalone_grouped_int(unsigned):
            val = parse_localized_number(unsigned, allow_decimal=False)
            if isinstance(val, int) and val >= 10_000 and val <= 10_000_000_000_000_000:
                _add(f"~vnd_{val}")

    return out[:max_tokens]


_FX_CURRENCY_UNITS = frozenset(("usd", "eur", "gbp", "jpy", "aud", "sgd", "chf", "cad", "cny", "krw", "thb"))
_FX_SYMBOL_UNITS = {"$": "usd", "€": "eur", "£": "gbp", "¥": "jpy", "₩": "krw", "฿": "thb"}
_FX_SPLIT_CHARS = "/|;()[]{}:\"'“”‘’\n\r\t"
_NON_PCT_PREV = frozenset((
    "ngày", "ngay", "tháng", "thang", "năm", "nam",
    "điều", "dieu", "khoản", "khoan", "mục", "muc",
    "trang", "chương", "chuong", "hình", "hinh", "bảng", "bang", "bước", "buoc", "lần", "lan",
))
_HALF_PCT_PHRASES = ("hơn một nửa", "quá nửa", "trên một nửa", "tối thiểu một nửa", "một nửa", "1/2")
_BARE_VND_SKIP_HEADERS = frozenset((
    "stt", "năm", "nam", "kỳ", "ky", "thứ tự", "thu tu", "tuổi", "tuoi",
    "năm dương lịch", "nam duong lich", "năm hợp đồng", "nam hop dong", "năm phí", "nam phi",
    "mã", "ma", "tỷ lệ", "ty le", "tăng/giảm", "tang/giam", "ghi chú", "ghi chu",
))
_TABLE_UNIT_HEADER_KWS = (
    "chỉ tiêu", "chi tieu", "khoản mục", "khoan muc",
    "đơn vị tính", "don vi tinh", "năm dương lịch", "hạn mức tín dụng",
)


def strip_thousands_separators(text: str) -> str:
    """Remove '.' and ',' thousands separators between digit groups without altering decimals."""
    out = []
    length = len(text)
    for i, ch in enumerate(text):
        if ch in (".", ",") and i > 0 and text[i - 1].isdigit() and i + 3 < length:
            if text[i + 1:i + 4].isdigit() and (i + 4 == length or not text[i + 4].isdigit()):
                continue
        out.append(ch)
    return "".join(out)


def _normalize_fx_num_str(raw_amt: str) -> str | None:
    """Normalize a foreign-currency amount string by removing thousands dots and trailing zeros."""
    if not raw_amt or not raw_amt[0].isdigit():
        return None
    clean_num = raw_amt.replace(",", ".")
    if clean_num.count(".") == 1 and len(clean_num.split(".")[1]) == 3 and clean_num.split(".")[0] != "0":
        clean_num = clean_num.replace(".", "")
    elif clean_num.count(".") > 1:
        clean_num = clean_num.replace(".", "")
    dot_seen = 0
    for ch in clean_num:
        if ch == ".":
            dot_seen += 1
        elif not ch.isdigit():
            return None
    if dot_seen > 1:
        return None
    if "." in clean_num:
        norm = clean_num.rstrip("0").rstrip(".")
    else:
        norm = clean_num
    if not norm:
        return "0"
    return norm


def _split_attached_fx(tok: str) -> tuple[str, str]:
    """Split tokens like '10usd', '$10', 'usd10' into (amt, unit) when valid."""
    if not tok:
        return "", ""
    if tok[0] in _FX_SYMBOL_UNITS:
        rest = tok[1:].strip(",.;!?*+<>=")
        if rest and rest[0].isdigit():
            return rest, _FX_SYMBOL_UNITS[tok[0]]
    for unit in _FX_CURRENCY_UNITS:
        if tok.endswith(unit) and len(tok) > len(unit):
            prefix = tok[:len(tok) - len(unit)]
            if prefix and prefix[0].isdigit():
                return prefix, unit
        if tok.startswith(unit) and len(tok) > len(unit):
            suffix = tok[len(unit):]
            if suffix and suffix[0].isdigit():
                return suffix, unit
    return "", ""


def extract_fx_tokens(text: str) -> set[str]:
    """Extract normalized foreign-currency numeric tokens (~fx_usd_100) without regex."""
    if not text:
        return set()
    work = text.casefold()
    for ch in _FX_SPLIT_CHARS:
        if ch in work:
            work = work.replace(ch, " ")
    words = [w.strip(",.;!?*+<>=") for w in work.split()]
    tokens = set()
    for idx, word in enumerate(words):
        att_amt, att_unit = _split_attached_fx(word)
        if att_amt and att_unit:
            norm = _normalize_fx_num_str(att_amt)
            if norm is not None:
                tokens.add(f"~fx_{att_unit}_{norm}")
        if idx + 1 < len(words):
            nxt = words[idx + 1]
            if nxt in _FX_CURRENCY_UNITS and word and word[0].isdigit():
                norm = _normalize_fx_num_str(word)
                if norm is not None:
                    tokens.add(f"~fx_{nxt}_{norm}")
            prefix_unit = _FX_SYMBOL_UNITS.get(word, word)
            if prefix_unit in _FX_CURRENCY_UNITS and nxt and nxt[0].isdigit():
                norm = _normalize_fx_num_str(nxt)
                if norm is not None:
                    tokens.add(f"~fx_{prefix_unit}_{norm}")
    return tokens


def extract_bare_pct_tokens(text: str) -> set[str]:
    """Extract decimal/bounded percentage values from table/percentage-labeled sources lacking '%' suffix."""
    if not text:
        return set()
    low = unicodedata.normalize("NFC", text).casefold()
    tokens = set()
    for phrase in _HALF_PCT_PHRASES:
        if phrase in low:
            tokens.add("~pct_50")
            break
    if "%" not in low and "phần trăm" not in low and "phan tram" not in low and "tỷ lệ" not in low and "ty le" not in low:
        return tokens
    work = low
    for ch in _FX_SPLIT_CHARS:
        if ch in work:
            work = work.replace(ch, " ")
    words = work.split()
    for idx, raw_tok in enumerate(words):
        if idx > 0:
            prev_word = words[idx - 1].strip(",.;:!?\"'()[]*+-")
            if prev_word in _NON_PCT_PREV:
                continue
        tok = raw_tok.strip(",.;:!?\"'()[]*+-")
        if not tok or not tok[0].isdigit() or tok.count(",") + tok.count(".") > 1:
            continue
        norm = tok.replace(",", ".")
        if "." in norm:
            left, right = norm.split(".", 1)
            if not left.isdigit() or not right.isdigit() or len(right) > 2 or float(norm) > 100.0:
                continue
            dec = right.rstrip("0")
            int_part = str(int(left))
            if dec:
                tokens.add(f"~pct_{int_part}_{dec}")
            else:
                tokens.add(f"~pct_{int_part}")
        elif tok.isdigit() and 0 <= int(tok) <= 100:
            tokens.add(f"~pct_{int(tok)}")
    return tokens


def detect_table_unit_mult(cell_text: str) -> int | None:
    """Detect row/header VND scale multiplier from table metadata; -1 marks non-VND unit (e.g. '%')."""
    low = unicodedata.normalize("NFC", cell_text).casefold().strip()
    if not low:
        return None
    if "%" in low or "usd" in low or "eur" in low:
        return -1
    if "tỷ đồng" in low or "ty dong" in low or "tỉ đồng" in low or "tỷ vnđ" in low or "tỷ vnd" in low:
        return 1_000_000_000
    if "triệu đồng" in low or "trieu dong" in low or "triệu vnđ" in low or "triệu vnd" in low:
        return 1_000_000
    if "nghìn đồng" in low or "ngàn đồng" in low or "nghin dong" in low or "ngan dong" in low:
        return 1_000
    exact_unit_markers = (
        "đồng/cổ phiếu", "dong/co phieu", "đồng/tháng", "dong/thang",
        "đồng/năm", "dong/nam", "đồng/lần", "dong/lan",
        "(đồng)", "(vnđ)", "(vnd)", "đơn vị: đồng", "đơn vị tính: đồng",
        "đơn vị: vnd", "đơn vị tính: vnd", "đơn vị: vnđ", "đơn vị tính: vnđ",
    )
    for marker in exact_unit_markers:
        if marker in low:
            return 1
    if low in ("đồng", "dong", "vnd", "vnđ", "đ", "đ/tháng", "đ/lần"):
        return 1
    padded = " " + low.replace("/", " ").replace("(", " ").replace(")", " ") + " "
    if " vnd " in padded or " vnđ " in padded:
        return 1
    return None


def _is_table_sep_row(cells: list[str]) -> bool:
    """Return True when every cell consists solely of Markdown separator dashes, colons, and spaces."""
    for cell in cells:
        if cell.strip().replace("-", "").replace(":", ""):
            return False
    return True


def is_unit_table_header(cells: list[str]) -> bool:
    """Return True when any table header cell matches a known financial unit header cue."""
    return any(kw in c.casefold() for c in cells for kw in _TABLE_UNIT_HEADER_KWS)


def _scale_cell_numbers(cell: str, eff_mult: int, out_tokens: set[str]) -> None:
    """Parse numeric values in cell, multiply by eff_mult, and add in-range ~vnd_* tokens."""
    cell_work = cell.replace("–", " - ").replace("—", " - ")
    for part in cell_work.split():
        tok = part.strip(",.;:!?()[]{}\"'*+-")
        if not tok or not tok[0].isdigit():
            continue
        val = parse_localized_number(tok, allow_decimal=True)
        if val is None or (tok.isdigit() and 1990 <= int(tok) <= 2099):
            continue
        vnd_val = round(val * eff_mult)
        if 1_000 <= vnd_val <= 10_000_000_000_000_000:
            out_tokens.add(f"~vnd_{vnd_val}")


def line_draft_financial_tokens(line: str, table_mult: int = 0) -> set[str]:
    """Extract normalized ~pct_ and ~vnd_ tokens for one draft line, honoring markdown table units."""
    tokens = set()
    if "|" not in line:
        for tok in extract_canonical_numeric_tokens(line):
            if tok.startswith(("~pct_", "~vnd_")):
                tokens.add(tok)
        return tokens

    cells = [part.strip() for part in line.strip().strip("|").split("|")]
    row_mult = 0
    for col_i, cell in enumerate(cells[:3]):
        det_c = detect_table_unit_mult(cell)
        if det_c is not None:
            row_mult = det_c
            break
    eff_mult = row_mult
    if eff_mult == 0:
        eff_mult = table_mult
    if row_mult == -1:
        eff_mult = 0

    for cell in cells:
        cell_unit = detect_table_unit_mult(cell)
        if cell_unit is not None and cell_unit > 0 and any(ch.isdigit() for ch in cell):
            for tok in extract_canonical_numeric_tokens(cell):
                if tok.startswith(("~pct_", "~vnd_")):
                    tokens.add(tok)
        elif "%" in cell:
            for tok in extract_canonical_numeric_tokens(cell):
                if tok.startswith("~pct_"):
                    tokens.add(tok)
        elif eff_mult > 0:
            _scale_cell_numbers(cell, eff_mult, tokens)
        else:
            for tok in extract_canonical_numeric_tokens(cell):
                if tok.startswith(("~pct_", "~vnd_")):
                    tokens.add(tok)
    return tokens


def extract_bare_vnd_tokens(text: str) -> set[str]:
    """Extract scaled VND tokens from markdown tables whose unit sits in headers or unit columns."""
    if not text or "|" not in text:
        return set()
    tokens = set()
    doc_default_mult = 0
    col_mults: dict[int, int] = {}
    col_skip: set[int] = set()
    unit_col_idx: int | None = None

    for raw_line in unicodedata.normalize("NFC", text).splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        if "|" not in stripped:
            low_line = stripped.casefold()
            if "đơn vị" in low_line or "don vi" in low_line or "đvt" in low_line:
                detected = detect_table_unit_mult(low_line)
                if detected and detected > 0:
                    doc_default_mult = detected
            continue

        cells = [part.strip() for part in stripped.strip("|").split("|")]
        if not cells or _is_table_sep_row(cells):
            continue
        if is_unit_table_header(cells):
            col_mults = {}
            col_skip = set()
            unit_col_idx = None
            for col_i, cell in enumerate(cells):
                c_low = cell.casefold()
                if "đơn vị" in c_low or "don vi" in c_low:
                    unit_col_idx = col_i
                    col_skip.add(col_i)
                    continue
                if any(sh == c_low or (len(sh) >= 4 and sh in c_low and not any(d.isdigit() for d in c_low)) for sh in _BARE_VND_SKIP_HEADERS) or "%" in c_low:
                    col_skip.add(col_i)
                detected_c = detect_table_unit_mult(c_low)
                if detected_c is not None and col_i not in col_skip:
                    col_mults[col_i] = detected_c
            continue

        row_mult = 0
        if unit_col_idx is not None and unit_col_idx < len(cells):
            det_u = detect_table_unit_mult(cells[unit_col_idx])
            if det_u is not None:
                row_mult = det_u
        if row_mult == 0:
            for col_i, cell in enumerate(cells[:3]):
                det_c = detect_table_unit_mult(cell)
                if det_c is not None and (len(cell) <= 24 or "(" in cell):
                    row_mult = det_c
                    break
        if row_mult == -1:
            continue

        for col_i, cell in enumerate(cells):
            if col_i in col_skip:
                continue
            eff_mult = row_mult
            if eff_mult <= 0:
                eff_mult = col_mults.get(col_i, 0)
            if eff_mult <= 0:
                eff_mult = doc_default_mult
            if eff_mult > 0:
                _scale_cell_numbers(cell, eff_mult, tokens)
    return tokens


def derived_numeric_tokens(source_numbers: set[str]) -> set[str]:
    """Derive arithmetic sums, differences, percentage products, and deltas from grounded source figures."""
    derived = set()
    vnd_vals = set()
    pct_vals = set()
    for tok in source_numbers:
        if tok.startswith("~vnd_") and tok[5:].isdigit():
            vnd_vals.add(int(tok[5:]))
        elif tok.startswith("~pct_"):
            try:
                pct_vals.add(float(tok[5:].replace("_", ".")))
            except ValueError:
                pass
    if 2 <= len(vnd_vals) <= 150:
        ordered_vnd = sorted(vnd_vals)
        for i, val_a in enumerate(ordered_vnd):
            for val_b in ordered_vnd[i + 1:]:
                diff_v = abs(val_b - val_a)
                if diff_v >= 1_000:
                    derived.add(f"~vnd_{diff_v}")
                sum_v = val_a + val_b
                if 1_000 <= sum_v <= 10_000_000_000_000_000:
                    derived.add(f"~vnd_{sum_v}")
                if val_a > 0:
                    rel_pct = diff_v * 100.0 / val_a
                    for digits in (0, 1, 2):
                        formatted = f"{rel_pct:.{digits}f}"
                        if "." in formatted:
                            formatted = formatted.rstrip("0").rstrip(".")
                        derived.add("~pct_" + (formatted or "0").replace(".", "_"))
    if 2 <= len(pct_vals) <= 150:
        ordered_pct = sorted(pct_vals)
        for i, pct_a in enumerate(ordered_pct):
            for pct_b in ordered_pct[i + 1:]:
                diff_p = abs(pct_b - pct_a)
                for digits in (1, 2):
                    formatted = f"{diff_p:.{digits}f}".rstrip("0").rstrip(".") or "0"
                    derived.add("~pct_" + formatted.replace(".", "_"))
    step1_prods = set()
    if vnd_vals and pct_vals and len(vnd_vals) * len(pct_vals) <= 400:
        for val_v in vnd_vals:
            for val_p in pct_vals:
                if val_v > 0 and val_p > 0:
                    prod = int(round(val_v * val_p / 100.0))
                    if 1_000 <= prod <= 10_000_000_000_000_000:
                        step1_prods.add(prod)
                        derived.add(f"~vnd_{prod}")
                        derived.add(f"~vnd_{val_v + prod}")
                        if val_v > prod:
                            derived.add(f"~vnd_{val_v - prod}")
    small_terms = [t for t in sorted((vnd_vals | step1_prods) - {0}) if 1_000 <= t <= 100_000_000_000][:18]
    if len(small_terms) >= 2:
        reachable = {0}
        for term in small_terms:
            next_sums = {acc + term for acc in reachable if acc + term <= 10_000_000_000_000_000}
            reachable.update(next_sums)
            if len(reachable) >= 4096:
                break
        for total in reachable:
            if total >= 1_000:
                derived.add(f"~vnd_{total}")
    return derived


def collect_financial_tokens(text: str, *, include_fx: bool = False) -> set[str]:
    """Collect canonical, bare percentage, scaled table VND, and optional FX tokens from source text."""
    out = set(extract_canonical_numeric_tokens(text, max_tokens=512))
    out.update(extract_bare_pct_tokens(text))
    out.update(extract_bare_vnd_tokens(text))
    if include_fx:
        out.update(extract_fx_tokens(text))
    return out
