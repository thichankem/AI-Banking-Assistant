"""Language normalization for search keys, separate from displayed or cited text."""

from unicodedata import category, normalize

from agent_banking.config.settings import settings

_PROCEDURE_PHRASES = tuple(settings.get("core.search_text.procedure_query_phrases"))


def search_key(value: str) -> str:
    """Fold text to lowercase ASCII alphanumeric words for diacritic-insensitive matching."""
    decomposed = normalize("NFKD", value.casefold()).replace("đ", "d")
    chars = []
    for character in decomposed:
        if category(character) != "Mn":
            if character.isalnum():
                chars.append(character)
            else:
                chars.append(" ")
    return " ".join("".join(chars).split())


def is_procedure_query(value: str) -> bool:
    """Return True when the normalized query contains a configured procedure phrase."""
    key = " " + search_key(value) + " "
    return any(phrase in key for phrase in _PROCEDURE_PHRASES)


def leading_step_number(value: str) -> int | None:
    """Read the numbered step in a guide heading, including a common OCR variant."""
    parts = search_key(value).split()
    if len(parts) >= 2 and parts[0] in ("buoc", "bdoc") and parts[1].isascii() and parts[1].isdecimal():
        if 1 <= len(parts[1]) <= 2 and int(parts[1]) > 0:
            return int(parts[1])
    return None


def source_stem(source_path: str) -> str:
    """Return normalized file basename without extension."""
    name = str(source_path or "").replace("\\", "/").rsplit("/", 1)[-1]
    if "." in name:
        return name.rsplit(".", 1)[0]
    return name


def extract_chunk_pages(raw_or_meta: dict) -> list[int]:
    """Extract sorted 1-based page numbers from citation or provenance metadata."""
    if not isinstance(raw_or_meta, dict):
        return []
    meta = raw_or_meta.get("business_metadata")
    if not isinstance(meta, dict):
        meta = raw_or_meta
    cit = meta.get("citation")
    if isinstance(cit, dict) and isinstance(cit.get("page_numbers"), list) and cit["page_numbers"]:
        cit_pages = sorted({p for p in cit["page_numbers"] if type(p) is int and p > 0})
        if cit_pages:
            return cit_pages
    prov = meta.get("provenance")
    if not isinstance(prov, dict) or not isinstance(prov.get("locations"), list):
        return []
    pages = set()
    for loc in prov["locations"]:
        if not isinstance(loc, dict):
            continue
        pnum = loc.get("page_number")
        if type(pnum) is not int and type(loc.get("page_index")) is int and loc["page_index"] >= 0:
            pnum = loc["page_index"] + 1
        if type(pnum) is int and pnum > 0:
            pages.add(pnum)
    return sorted(pages)
