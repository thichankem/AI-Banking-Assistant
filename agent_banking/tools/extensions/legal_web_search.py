"""Search public Vietnamese legal documents with a per-provider request budget."""

from contextlib import closing
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from html import unescape
import json
import sqlite3
import time
from urllib.error import HTTPError
from urllib.parse import quote, unquote, urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from agent_banking.config.settings import settings
from agent_banking.core.search_text import search_key
from agent_banking.core.policy_dates import extract_policy_dates, policy_query_date
from agent_banking.guardrails.indirect_injection_guardrail import get_indirect_injection_guardrail

_LWS_CFG = settings.get("tools.legal_web_search")

TOOL_NAME = "search_legal_web"
PROVIDERS = ("brave", "tavily")
DOMAIN = str(_LWS_CFG["domain"])
_HOSTS = {DOMAIN, f"www.{DOMAIN}", f"m.{DOMAIN}"}
_QUOTA_DB = settings.path(_LWS_CFG["quota_db_relpath"])
_MONTHLY_LIMIT = int(_LWS_CFG["monthly_limit"])
_VIETNAM_TIME = timezone(timedelta(hours=7))
_RESULT_COUNT = int(_LWS_CFG["result_count"])
_LEGAL_TERMS = (
    "luat", "bo luat", "nghi dinh", "thong tu", "nghi quyet", "phap lenh", "chi thi",
    "quyet dinh", "van ban hop nhat", "van ban phap ly", "van ban phap quy", "phap luat",
    "law", "decree", "circular", "legislation",
)
_ARTICLE_EXCERPT_LIMIT = int(_LWS_CFG["article_excerpt_limit"])
_GAZETTE_SEARCH = str(_LWS_CFG["gazette_search_url"])
_GAZETTE_ORIGIN = str(_LWS_CFG["gazette_origin_url"])
_GAZETTE_FILE_HOST = str(_LWS_CFG["gazette_file_host"])
_GAZETTE_PDF_LIMIT = int(_LWS_CFG["gazette_pdf_limit"])
_CACHE_TTL_SECONDS = int(_LWS_CFG["cache_ttl_seconds"])
_TAVILY_SEARCH_URL = str(_LWS_CFG["tavily_search_url"])
_BRAVE_SEARCH_URL = str(_LWS_CFG["brave_search_url"])
_REQUEST_TIMEOUT_SEC = int(_LWS_CFG["request_timeout_sec"])
_ARTICLE_READ_LIMIT = int(_LWS_CFG["article_read_limit_bytes"])
_DEFAULT_READ_LIMIT = int(_LWS_CFG["default_read_limit_bytes"])
_GAZETTE_STOPWORDS = frozenset({
    "dieu", "thong", "tu", "nghi", "dinh", "luat", "quyet", "cua", "va", "ve",
    "cho", "cac", "quy", "theo", "trong", "tai", "voi", "nhung", "nay", "nao",
})
MAX_SEARCHES_PER_TURN = int(_LWS_CFG["max_searches_per_turn"])


def _is_word_char(ch: str) -> bool:
    """Return True if ch is alphanumeric or an underscore."""
    return ch.isalnum() or ch == "_"


def _is_code_letter(ch: str) -> bool:
    """Return True if ch is an ASCII letter or Vietnamese D-with-stroke."""
    upper = ch.upper()
    return ("A" <= upper <= "Z") or ch in ("Đ", "đ")


def _is_code_alnum(ch: str) -> bool:
    """Return True if ch is a valid legal document code letter or ASCII digit."""
    return _is_code_letter(ch) or ("0" <= ch <= "9")


def _extract_document_codes(text: str) -> list[str]:
    """Extract Vietnamese legal document code identifiers (e.g., 2345/QD-NHNN) without regex."""
    if not isinstance(text, str) or "/" not in text:
        return []
    codes = []
    n = len(text)
    idx = 0
    while idx < n:
        if ("0" <= text[idx] <= "9") and (idx == 0 or not _is_word_char(text[idx - 1])):
            d_end = idx
            while d_end < n and ("0" <= text[d_end] <= "9"):
                d_end += 1
            if 1 <= (d_end - idx) <= 6 and (d_end == n or not _is_word_char(text[d_end])):
                pos = d_end
                while pos < n and text[pos].isspace():
                    pos += 1
                if pos < n and text[pos] == "/":
                    pos += 1
                    while pos < n and text[pos].isspace():
                        pos += 1
                    year_end = pos
                    while year_end < n and ("0" <= text[year_end] <= "9"):
                        year_end += 1
                    if (year_end - pos) == 4 and (year_end == n or not _is_word_char(text[year_end])):
                        after_year = year_end
                        while after_year < n and text[after_year].isspace():
                            after_year += 1
                        if after_year < n and text[after_year] == "/":
                            after_slash = after_year + 1
                            while after_slash < n and text[after_slash].isspace():
                                after_slash += 1
                            pos = after_slash
                    tok_end = pos
                    while tok_end < n and _is_word_char(text[tok_end]):
                        tok_end += 1
                    first_seg = text[pos:tok_end]
                    if 1 <= len(first_seg) <= 11 and _is_code_letter(first_seg[0]) and all(_is_code_alnum(c) for c in first_seg):
                        match_end = tok_end
                        scan_pos = tok_end
                        while scan_pos < n:
                            ws_pos = scan_pos
                            while ws_pos < n and text[ws_pos].isspace():
                                ws_pos += 1
                            if ws_pos >= n or text[ws_pos] != "-":
                                break
                            sub_start = ws_pos + 1
                            while sub_start < n and text[sub_start].isspace():
                                sub_start += 1
                            sub_end = sub_start
                            while sub_end < n and _is_word_char(text[sub_end]):
                                sub_end += 1
                            sub_seg = text[sub_start:sub_end]
                            if 1 <= len(sub_seg) <= 10 and all(_is_code_alnum(c) for c in sub_seg):
                                match_end = sub_end
                                scan_pos = sub_end
                            else:
                                break
                        codes.append(text[idx:match_end])
                        idx = match_end
                        continue
            idx = d_end
            continue
        idx += 1
    return codes


def _is_valid_document_path(path: str) -> bool:
    """Validate that a URL path matches the allowlisted TVPL /van-ban/...-<id>.aspx format."""
    if not isinstance(path, str):
        return False
    lower = path.lower()
    if not lower.startswith("/van-ban/") or not lower.endswith(".aspx"):
        return False
    body = path[9:-5]
    if not body:
        return False
    parts = body.split("/")
    if len(parts) == 2:
        category, slug_and_id = parts[0], parts[1]
        if not category or not all(ch.isalnum() or ch in "_-" for ch in category):
            return False
    elif len(parts) == 1:
        slug_and_id = parts[0]
    else:
        return False
    if "-" not in slug_and_id:
        return False
    slug, doc_id = slug_and_id.rsplit("-", 1)
    if not slug or not all(ch.isalnum() or ch in "_-" for ch in slug):
        return False
    if not doc_id or not all("0" <= ch <= "9" for ch in doc_id):
        return False
    return True


def _has_private_number(text: str) -> bool:
    """Detect runs of 9+ digits indicative of private account or ID numbers, ignoring year ranges."""
    digit_run = 0
    for idx, ch in enumerate(text):
        if ch.isdigit():
            digit_run += 1
            if digit_run >= 9:
                return True
        elif ch in " .()-":
            # Do not concatenate adjacent calendar years like '2024 - 2025' into an 8+ digit run.
            if ch in " -":
                left = text[max(0, idx - 4):idx]
                right = text[idx + 1:].lstrip(" -")[:4]
                if len(left) == 4 and left.isdigit() and len(right) == 4 and right.isdigit():
                    digit_run = 0
                    continue
            continue
        else:
            digit_run = 0
    return False


def _has_private_code(folded_key: str) -> bool:
    """Detect OTP, PIN, CVV, or verification code keywords followed by 3+ digits."""
    words = folded_key.split()
    for idx, word in enumerate(words):
        if word in ("otp", "pin", "cvv") and idx + 1 < len(words):
            nxt = words[idx + 1]
            if len(nxt) >= 3 and nxt.isdigit():
                return True
        if word == "ma" and idx + 3 < len(words):
            if words[idx + 1] == "xac" and words[idx + 2] == "thuc":
                nxt = words[idx + 3]
                if len(nxt) >= 3 and nxt.isdigit():
                    return True
    return False


def _extract_articles(folded_key: str) -> list[str]:
    """Extract normalized article references such as 'dieu 12' or 'dieu 4a' from folded text."""
    words = folded_key.split()
    found = []
    for idx, word in enumerate(words):
        if word == "dieu" and idx + 1 < len(words):
            tok = words[idx + 1]
            if 1 <= len(tok) <= 3 and tok.isdigit():
                found.append("dieu " + tok)
            elif 2 <= len(tok) <= 4 and tok[:-1].isdigit() and ("a" <= tok[-1] <= "z"):
                found.append("dieu " + tok)
    return found


def _find_article_headings(text: str) -> list[tuple[int, str]]:
    """Locate line offsets and numbers for legal article headings ('Article <n>.') in text."""
    if not isinstance(text, str) or not text:
        return []
    headings = []
    offset = 0
    for raw_line in text.splitlines(keepends=True):
        line_start = offset
        offset += len(raw_line)
        line = raw_line.rstrip("\r\n")
        idx = 0
        ws_count = 0
        while idx < len(line) and ws_count < 8 and line[idx].isspace():
            idx += 1
            ws_count += 1
        while idx < len(line) and line[idx] in "#* ":
            idx += 1
        if line[idx:idx + 4].casefold() != "điều":
            continue
        idx += 4
        if idx >= len(line) or not line[idx].isspace():
            continue
        while idx < len(line) and line[idx].isspace():
            idx += 1
        num_start = idx
        while idx < len(line) and ("0" <= line[idx] <= "9"):
            idx += 1
        digit_len = idx - num_start
        if digit_len < 1 or digit_len > 3:
            continue
        if idx < len(line) and ("a" <= line[idx].lower() <= "z"):
            idx += 1
        article_num = line[num_start:idx]
        while idx < len(line) and line[idx].isspace():
            idx += 1
        if idx < len(line) and line[idx] == ".":
            headings.append((line_start, article_num))
    return headings


def provider_key(provider: str) -> str:
    """Return the configured API key environment value for Tavily or Brave Search."""
    if provider == "tavily":
        return settings.env("TAVILY_API_KEY", "").strip()
    return settings.env("BRAVE_SEARCH_API_KEY", "").strip() or settings.env("BRAVE_API_KEY", "").strip()


_TVPL_BOILERPLATE_MARKERS = (
    "bạn hãy nhập mật khẩu đang sử dụng",
    "nhập mật khẩu mới 2 lần",
    "bạn hãy nhập e-mail đã sử dụng",
    "để đăng ký thành viên",
    "có thể tài khoản của bạn đã bị rò rỉ mật khẩu",
    "xin vui lòng đổi mật khẩu tại đây",
    "xem thông tin chi tiết về gói dịch vụ và báo giá",
    "sơ đồ website thư viện pháp luật",
)


def _strip_benign_quotes(query: str) -> str:
    """Replace straight and curly quote marks with spaces and collapse whitespace."""
    cleaned = query
    for ch in ('"', "'", "“", "”", "‘", "’"):
        if ch in cleaned:
            cleaned = cleaned.replace(ch, " ")
    return " ".join(cleaned.split())


def _is_tvpl_boilerplate(text: str) -> bool:
    """Return True if text contains known TVPL account or site boilerplate prompts."""
    low = text.casefold()
    return any(marker in low for marker in _TVPL_BOILERPLATE_MARKERS)


def _query_is_public_legal(query: str) -> bool:
    """Validate that a search query asks about public legal documents without operators or PII."""
    query = _strip_benign_quotes(query)
    if not 3 <= len(query) <= 300:
        return False
    # Allow benign prose punctuation (including ': ') while blocking search operators like 'site:'.
    low_q = query.lower()
    for op_marker in ("site:", "inurl:", "intitle:", "filetype:", "ext:", "cache:", "related:"):
        if op_marker in low_q:
            return False
    for idx, ch in enumerate(query):
        if ch.isalnum() or ch in " -/.,()?;!%":
            continue
        if ch == ":" and idx + 1 < len(query) and query[idx + 1] == " ":
            continue
        return False
    if _has_private_number(query) or "www." in query.casefold() or "//" in query:
        return False
    if {"AND", "OR", "NOT"}.intersection(query.split()):
        return False
    folded = search_key(query)
    key = " " + folded + " "
    if _has_private_code(folded):
        return False
    return bool(_extract_document_codes(query)) or any(f" {term} " in key for term in _LEGAL_TERMS)


def _reserve_request(provider: str) -> bool:
    """Atomically reserve one monthly quota slot for provider in SQLite if under limit."""
    try:
        raw_limit = settings.env(f"LEGAL_WEB_SEARCH_{provider.upper()}_MONTHLY_LIMIT", "")
        if raw_limit:
            limit = int(raw_limit)
        else:
            limit = _MONTHLY_LIMIT
    except ValueError:
        limit = _MONTHLY_LIMIT
    limit = min(limit, _MONTHLY_LIMIT)
    if limit <= 0:
        return False
    month = datetime.now(_VIETNAM_TIME).strftime("%Y-%m")
    _QUOTA_DB.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(_QUOTA_DB, timeout=3)) as connection, connection:
        connection.execute("""CREATE TABLE IF NOT EXISTS provider_usage (
            provider TEXT NOT NULL, month TEXT NOT NULL, requests INTEGER NOT NULL,
            PRIMARY KEY (provider, month)
        )""")
        cursor = connection.execute("""INSERT INTO provider_usage (provider, month, requests)
            VALUES (?, ?, 1)
            ON CONFLICT (provider, month) DO UPDATE SET requests = requests + 1 WHERE requests < ?
        """, (provider, month, limit))
        return cursor.rowcount == 1


def _refund_request(provider: str) -> None:
    """Refund a monthly budget slot when a transient transport/server error aborted the call."""
    month = datetime.now(_VIETNAM_TIME).strftime("%Y-%m")
    try:
        with closing(sqlite3.connect(_QUOTA_DB, timeout=3)) as connection, connection:
            connection.execute(
                "UPDATE provider_usage SET requests = MAX(0, requests - 1) WHERE provider = ? AND month = ?",
                (provider, month),
            )
    except (OSError, sqlite3.Error):
        return


class _NoRedirects(HTTPRedirectHandler):
    """HTTP redirect handler that refuses all redirects."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        """Return None to prevent urllib from following HTTP redirects."""
        return None


def _provider_results(provider: str, query: str, key: str) -> list:
    """Execute a bounded, non-redirecting search request against Tavily or Brave and return rows."""
    include_articles = provider == "tavily" and bool(_extract_articles(search_key(query)))
    if provider == "tavily":
        if include_articles:
            max_results = 4
            raw_content_mode = "markdown"
        else:
            max_results = _RESULT_COUNT
            raw_content_mode = False
        request = Request(_TAVILY_SEARCH_URL, headers={
            "Authorization": f"Bearer {key}", "Content-Type": "application/json",
        }, data=json.dumps({
            "query": query, "include_domains": [DOMAIN], "search_depth": "basic",
            "auto_parameters": False, "max_results": max_results, "country": "vietnam",
            "language": "vi", "include_answer": False, "include_raw_content": raw_content_mode,
        }).encode("utf-8"))
    else:
        params = urlencode({
            "q": f"{query} site:{DOMAIN}/van-ban/", "country": "ALL", "search_lang": "vi",
            "count": _RESULT_COUNT, "result_filter": "web", "extra_snippets": "true",
            "text_decorations": "false", "operators_fallback": "false",
        })
        request = Request(f"{_BRAVE_SEARCH_URL}?{params}", headers={
            "X-Subscription-Token": key, "Accept": "application/json",
        })
    if include_articles:
        read_limit = _ARTICLE_READ_LIMIT
    else:
        read_limit = _DEFAULT_READ_LIMIT
    with build_opener(_NoRedirects()).open(request, timeout=_REQUEST_TIMEOUT_SEC) as response:
        payload = json.loads(response.read(read_limit))
    if not isinstance(payload, dict):
        raise ValueError("Invalid search response")
    if provider == "brave":
        payload = payload.get("web") or {}
        if not isinstance(payload, dict):
            raise ValueError("Invalid web search response")
    rows = payload.get("results", [])
    if not isinstance(rows, list):
        raise ValueError("Invalid search response")
    return rows


def legal_document_url(raw_url: str) -> str:
    """Return a canonical, allowlisted TVPL document URL for indexing and linking."""
    if not isinstance(raw_url, str):
        return ""
    try:
        parsed = urlsplit(raw_url)
    except ValueError:
        return ""
    path = unquote(parsed.path)
    if parsed.scheme != "https" or parsed.netloc.lower() not in _HOSTS or not _is_valid_document_path(path):
        return ""
    return f"https://{DOMAIN}{quote(path, safe='/-_.')}"


def _clean_text(value, limit: int) -> str:
    """HTML-unescape, collapse whitespace, and truncate text to limit characters."""
    if not isinstance(value, str):
        return ""
    return " ".join(unescape(value).split())[:limit].strip()


def _article_passages(value, articles):
    """Extract the longest body passage for each requested article heading in raw text."""
    if not isinstance(value, str) or not articles:
        return []
    clean = unescape(value).replace("**", "")
    headings = _find_article_headings(clean)
    passages = {}
    for index, (start_pos, article_num) in enumerate(headings):
        article = "dieu " + article_num.casefold()
        if article not in articles:
            continue
        if index + 1 < len(headings):
            end = headings[index + 1][0]
        else:
            end = len(clean)
        fragment = clean[start_pos:end].strip().lstrip("# ")
        # Ignore the table of contents and require body text after the heading.
        if len(fragment.splitlines()) < 2 or len(fragment) < 100:
            continue
        bounded = "\n".join(line.strip() for line in fragment.splitlines() if line.strip())[:_ARTICLE_EXCERPT_LIMIT]
        if len(bounded) > len(passages.get(article, "")):
            passages[article] = bounded
    return [(article, passages[article]) for article in sorted(passages)]


def _documents(provider: str, rows: list, query: str) -> list[dict]:
    """Filter, sanitize, deduplicate, and rank provider rows into legal evidence documents."""
    expected_codes = {search_key(code) for code in _extract_document_codes(query)}
    articles = set(_extract_articles(search_key(query)))
    scored_docs = []
    seen = set()
    scan = get_indirect_injection_guardrail().scan_text
    for row_idx, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        url = legal_document_url(row.get("url"))
        title = _clean_text(row.get("title"), 320)
        if not url or not title:
            continue
        document_id = url.rsplit("-", 1)[-1].split(".", 1)[0]
        if document_id in seen:
            continue
        if provider == "tavily":
            snippets = [row.get("content")]
        else:
            snippets = [row.get("description")]
            if isinstance(row.get("extra_snippets"), list):
                snippets.extend(row["extra_snippets"][:5])
        excerpts = []
        seen_excerpts = set()
        for snippet in snippets:
            cleaned = _clean_text(snippet, 1600)
            if not cleaned or _is_tvpl_boilerplate(cleaned):
                continue
            if cleaned not in seen_excerpts:
                seen_excerpts.add(cleaned)
                excerpts.append(cleaned)
        url_path = unquote(urlsplit(url).path)
        if expected_codes:
            document_text = " " + search_key(title + " " + url_path) + " "
            if not any(f" {code} " in document_text for code in expected_codes):
                continue
        title_codes = [search_key(c) for c in _extract_document_codes(title)]
        path_codes = [search_key(c) for c in _extract_document_codes(url_path)]
        if title_codes:
            first_code = title_codes[0]
        elif path_codes:
            first_code = path_codes[0]
        else:
            first_code = ""
        is_primary = bool(expected_codes and first_code in expected_codes)
        url_low = url.casefold()
        is_english = (
            "/circular-" in url_low
            or "/decree-" in url_low
            or "/law-" in url_low
            or "amending-to-" in url_low
        )
        raw_content = row.get("raw_content")
        passages = _article_passages(raw_content, articles)
        validity = {}
        if isinstance(raw_content, str):
            validity = extract_policy_dates([{"source": url, "content": raw_content}])
        if not passages:
            merged_excerpt = "\n\n".join(excerpts)[:3500].strip()
            passages = [("", merged_excerpt)]
        for article, content in passages:
            if len(content) < 40 or not scan(title + "\n" + content)["is_safe"]:
                continue
            seen.add(document_id)
            biz_meta = {
                "document_name": title,
                "source_url": url,
                "category": "Đoạn trích tìm kiếm web",
                "legal_evidence_kind": "search_excerpt",
            }
            if article:
                biz_meta["legal_article"] = article
                biz_meta["legal_evidence_kind"] = "article_body"
            if validity.get("effective_from"):
                biz_meta["legal_validity_window"] = validity
            scored_docs.append((
                is_primary,
                not is_english,
                row_idx,
                {
                    "chunk_id": "tvpl-" + sha256((document_id + "\n" + content).encode("utf-8")).hexdigest()[:24],
                    "source": url, "content": content, "chunk_type": "text",
                    "business_metadata": biz_meta,
                },
            ))
    if expected_codes and any(entry[0] and entry[1] for entry in scored_docs):
        scored_docs = [entry for entry in scored_docs if entry[0] and entry[1]]
    elif any(entry[1] for entry in scored_docs):
        scored_docs = [entry for entry in scored_docs if entry[1]]
    scored_docs.sort(key=lambda entry: (not entry[0], not entry[1], entry[2]))
    return [entry[3] for entry in scored_docs]


def _cache_get(provider: str, query_key: str) -> list[dict] | None:
    """Return unexpired cached web search documents for (provider, query_key) from SQLite."""
    try:
        if not _QUOTA_DB.exists():
            return None
        with closing(sqlite3.connect(_QUOTA_DB, timeout=3)) as connection:
            connection.execute("""CREATE TABLE IF NOT EXISTS search_cache (
                provider TEXT NOT NULL, query_key TEXT NOT NULL,
                payload TEXT NOT NULL, cached_at INTEGER NOT NULL,
                PRIMARY KEY (provider, query_key)
            )""")
            row = connection.execute(
                "SELECT payload, cached_at FROM search_cache WHERE provider = ? AND query_key = ?",
                (provider, query_key),
            ).fetchone()
        if not row:
            return None
        payload_text, cached_at = row
        if (time.time() - int(cached_at)) > _CACHE_TTL_SECONDS:
            return None
        parsed = json.loads(payload_text)
        if isinstance(parsed, list) and parsed:
            return parsed
        return None
    except (OSError, sqlite3.Error, ValueError, TypeError):
        return None


def _cache_put(provider: str, query_key: str, documents: list[dict]) -> None:
    """Persist non-empty web search documents in SQLite with the current timestamp."""
    if not documents:
        return
    try:
        _QUOTA_DB.parent.mkdir(parents=True, exist_ok=True)
        payload_text = json.dumps(documents, ensure_ascii=False)
        now_ts = int(time.time())
        with closing(sqlite3.connect(_QUOTA_DB, timeout=3)) as connection, connection:
            connection.execute("""CREATE TABLE IF NOT EXISTS search_cache (
                provider TEXT NOT NULL, query_key TEXT NOT NULL,
                payload TEXT NOT NULL, cached_at INTEGER NOT NULL,
                PRIMARY KEY (provider, query_key)
            )""")
            connection.execute(
                """INSERT INTO search_cache (provider, query_key, payload, cached_at)
                   VALUES (?, ?, ?, ?)
                   ON CONFLICT (provider, query_key) DO UPDATE SET
                   payload = excluded.payload, cached_at = excluded.cached_at""",
                (provider, query_key, payload_text, now_ts),
            )
    except (OSError, sqlite3.Error, ValueError, TypeError):
        return


def _gazette_cache_get(code_key: str) -> tuple[str, str, str] | None:
    """Return unexpired cached gazette (url, title, content) for code_key from SQLite."""
    try:
        if not _QUOTA_DB.exists():
            return None
        with closing(sqlite3.connect(_QUOTA_DB, timeout=3)) as connection:
            connection.execute("""CREATE TABLE IF NOT EXISTS gazette_cache (
                code_key TEXT PRIMARY KEY,
                url TEXT NOT NULL, title TEXT NOT NULL,
                content TEXT NOT NULL, cached_at INTEGER NOT NULL
            )""")
            row = connection.execute(
                "SELECT url, title, content, cached_at FROM gazette_cache WHERE code_key = ?",
                (code_key,),
            ).fetchone()
        if not row:
            return None
        url, title, content, cached_at = row
        if (time.time() - int(cached_at)) > _CACHE_TTL_SECONDS:
            return None
        if isinstance(url, str) and url and isinstance(content, str) and content:
            return url, str(title or ""), content
        return None
    except (OSError, sqlite3.Error, ValueError, TypeError):
        return None


def _gazette_cache_put(code_key: str, url: str, title: str, content: str) -> None:
    """Persist extracted official gazette PDF text in SQLite with the current timestamp."""
    if not url or not content:
        return
    try:
        _QUOTA_DB.parent.mkdir(parents=True, exist_ok=True)
        now_ts = int(time.time())
        with closing(sqlite3.connect(_QUOTA_DB, timeout=3)) as connection, connection:
            connection.execute("""CREATE TABLE IF NOT EXISTS gazette_cache (
                code_key TEXT PRIMARY KEY,
                url TEXT NOT NULL, title TEXT NOT NULL,
                content TEXT NOT NULL, cached_at INTEGER NOT NULL
            )""")
            connection.execute(
                """INSERT INTO gazette_cache (code_key, url, title, content, cached_at)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT (code_key) DO UPDATE SET
                   url = excluded.url, title = excluded.title,
                   content = excluded.content, cached_at = excluded.cached_at""",
                (code_key, url, title, content, now_ts),
            )
    except (OSError, sqlite3.Error, ValueError, TypeError):
        return


def search_provider(provider: str, query: str) -> dict:
    """Run one provider only, using the same validation and quota as the agent."""
    if provider not in PROVIDERS:
        raise ValueError("Unknown legal search provider")
    query = _strip_benign_quotes(" ".join(query.split()))
    outcome = {"provider": provider, "documents": []}
    if not _query_is_public_legal(query):
        return {**outcome, "status": "invalid_legal_query"}
    key = provider_key(provider)
    if not key:
        return {**outcome, "status": "not_configured"}
    cache_key = query.casefold()
    cached = _cache_get(provider, cache_key)
    if cached:
        return {**outcome, "documents": cached, "status": "ok"}
    try:
        if not _reserve_request(provider):
            return {**outcome, "status": "monthly_limit"}
    except (OSError, sqlite3.Error):
        return {**outcome, "status": "quota_unavailable"}
    try:
        rows = _provider_results(provider, query, key)
    except HTTPError as error:
        status_code = getattr(error, "code", 0)
        error.close()
        if isinstance(status_code, int) and status_code >= 500:
            _refund_request(provider)
        return {**outcome, "status": f"http_{error.code}"}
    except (OSError, ValueError):
        _refund_request(provider)
        return {**outcome, "status": "provider_error"}
    outcome["documents"] = _documents(provider, rows, query)
    if outcome["documents"]:
        _cache_put(provider, cache_key, outcome["documents"])
        return {**outcome, "status": "ok"}
    return {**outcome, "status": "no_documents"}


def _gazette_pdf_url(value, document_id) -> str:
    """Validate that value is an allowlisted Official Gazette PDF URL matching document_id."""
    if not isinstance(value, str) or type(document_id) is not int or document_id <= 0:
        return ""
    try:
        url = urlsplit(value)
    except ValueError:
        return ""
    if url.scheme != "https" or url.netloc != _GAZETTE_FILE_HOST or url.query or url.fragment:
        return ""
    parts = url.path.split("/")
    if len(parts) != 7 or parts[:3] != ["", "CongBaoCP", "VanBan"]:
        return ""
    year, month, doc, name = parts[3:]
    if (len(year) != 4 or not year.isascii() or not year.isdigit()
            or not 1 <= len(month) <= 2 or not month.isascii() or not month.isdigit()
            or doc != str(document_id) or not name.endswith(".pdf") or len(name) <= 4
            or not all(ch.isascii() and (ch.isalnum() or ch in "_.-") for ch in name)):
        return ""
    return value


def _gazette_page_text(page) -> str:
    """Extract non-empty lines from a PDF page while removing Official Gazette running headers."""
    lines = [line.strip() for line in page.get_text().splitlines() if line.strip()]
    for index, line in enumerate(lines[:4]):
        if search_key(line).startswith("cong bao so "):
            if index + 1 < len(lines) and lines[index + 1].isdigit():
                del lines[index + 1]
            del lines[index]
            if index > 0 and lines[index - 1].isdigit():
                del lines[index - 1]
            break
    return "\n".join(lines)


def _gazette_code_key(text: str) -> str:
    """Normalize a legal document code for case- and diacritic-insensitive matching."""
    return _clean_text(text, 100).upper().replace(" ", "").replace("Đ", "D")


def _gazette_query_variants(code: str) -> list[str]:
    """Generate accented and unaccented ND/QD spelling variants for gazette API lookup."""
    variants = [code]
    for src, dst in (("/ND-", "/NĐ-"), ("/QD-", "/QĐ-"), ("/NĐ-", "/ND-"), ("/QĐ-", "/QD-")):
        if src in code:
            cand = code.replace(src, dst)
            if cand not in variants:
                variants.append(cand)
    return variants


def _fetch_gazette_pdf(code: str) -> tuple[str, str, str, str]:
    """Fetch and cache the exact numbered official PDF from the Official Gazette portal."""
    import pymupdf

    code_key = "v2:" + _gazette_code_key(code)
    exact_key = _gazette_code_key(code)
    cached = _gazette_cache_get(code_key)
    if cached is not None:
        return cached[0], cached[1], cached[2], "ok"

    opener = build_opener(_NoRedirects())
    matched_rows = []
    try:
        for variant in _gazette_query_variants(code):
            request = Request(_GAZETTE_SEARCH, headers={
                "Accept": "application/json", "Content-Type": "application/json", "Origin": _GAZETTE_ORIGIN,
            }, data=json.dumps({
                "filters": {}, "page": 1, "page_size": 4, "query": variant,
            }).encode("utf-8"))
            with opener.open(request, timeout=5) as response:
                payload = json.loads(response.read(1_000_000))
            if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
                return "", "", "", "provider_error"
            rows = payload["data"]
            matched_rows = [
                row for row in rows[:4]
                if isinstance(row, dict) and _gazette_code_key(row.get("so_ky_hieu")) == exact_key
            ]
            if len(matched_rows) == 1:
                break
        if len(matched_rows) != 1:
            return "", "", "", "no_documents"
        row = matched_rows[0]
        files = row.get("danh_sach_tep_van_ban")
        if not isinstance(files, list):
            return "", "", "", "no_documents"
        raw_urls = [
            _gazette_pdf_url(file.get("duong_dan"), row.get("id_van_ban"))
            for file in files[:6]
            if isinstance(file, dict) and file.get("file_extension") == "pdf"
        ]
        valid_urls = list(dict.fromkeys(u for u in raw_urls if u))
        if not valid_urls:
            return "", "", "", "no_documents"
        url = valid_urls[0]
        with opener.open(Request(url, headers={"Accept": "application/pdf"}), timeout=6) as response:
            data = response.read(_GAZETTE_PDF_LIMIT + 1)
        if len(data) > _GAZETTE_PDF_LIMIT or not data.startswith(b"%PDF-"):
            return "", "", "", "invalid_pdf"
        content_parts = []
        total_pages = 0
        total_bytes = len(data)
        with pymupdf.open(stream=data, filetype="pdf") as document:
            total_pages = len(document)
            if not 0 < total_pages <= 180 or document.needs_pass:
                return "", "", "", "invalid_pdf"
            content_parts.append("\n".join(_gazette_page_text(page) for page in document))
        for extra_url in valid_urls[1:2]:
            if total_pages >= 180 or total_bytes >= _GAZETTE_PDF_LIMIT:
                break
            try:
                with opener.open(Request(extra_url, headers={"Accept": "application/pdf"}), timeout=6) as response:
                    extra_data = response.read(_GAZETTE_PDF_LIMIT + 1)
                if len(extra_data) > _GAZETTE_PDF_LIMIT or not extra_data.startswith(b"%PDF-"):
                    continue
                total_bytes += len(extra_data)
                with pymupdf.open(stream=extra_data, filetype="pdf") as doc2:
                    pages2 = len(doc2)
                    if not doc2.needs_pass and 0 < pages2 and (total_pages + pages2) <= 180:
                        total_pages += pages2
                        content_parts.append("\n".join(_gazette_page_text(page) for page in doc2))
            except (HTTPError, OSError, ValueError, RuntimeError):
                continue
        content = "\n".join(content_parts)
    except HTTPError as error:
        error.close()
        return "", "", "", f"http_{error.code}"
    except (OSError, ValueError, RuntimeError):
        return "", "", "", "provider_error"
    display_code = _clean_text(row.get("so_ky_hieu"), 100) or code
    title = " ".join(filter(None, (
        _clean_text(row.get("loai_van_ban"), 40), display_code, _clean_text(row.get("trich_yeu"), 240),
    )))
    _gazette_cache_put(code_key, url, title, content)
    return url, title, content, "ok"


def _gazette_articles(code: str, articles: set[str]) -> tuple[list[dict], str]:
    """Fetch the exact numbered original from the official gazette's public search."""
    url, title, content, status = _fetch_gazette_pdf(code)
    if status != "ok":
        return [], status
    scan = get_indirect_injection_guardrail().scan_text
    documents = [{
        "chunk_id": "congbao-" + sha256(f"{url}\n{article}\n{passage}".encode("utf-8")).hexdigest()[:24],
        "source": url, "content": passage, "chunk_type": "text",
        "business_metadata": {
            "document_name": title, "source_url": url, "category": "Công báo Chính phủ",
            "legal_article": article, "legal_evidence_kind": "article_body", "legal_version": "as_published",
        },
    } for article, passage in _article_passages(content, articles) if scan(title + "\n" + passage)["is_safe"]]
    found = {doc["business_metadata"]["legal_article"] for doc in documents}
    if articles <= found:
        return documents, "ok"
    return documents, "incomplete_article_evidence"


def _all_article_passages(value: str, limit: int = 3500) -> list[tuple[int, str, str]]:
    """Parse and return all legal article body passages ordered by first appearance."""
    if not isinstance(value, str) or not value:
        return []
    clean = unescape(value).replace("**", "")
    headings = _find_article_headings(clean)
    by_article = {}
    for index, (start_pos, article_num) in enumerate(headings):
        article = "dieu " + article_num.casefold()
        if index + 1 < len(headings):
            end = headings[index + 1][0]
        else:
            end = len(clean)
        fragment = clean[start_pos:end].strip().lstrip("# ")
        if len(fragment.splitlines()) < 2 or len(fragment) < 100:
            continue
        bounded = "\n".join(line.strip() for line in fragment.splitlines() if line.strip())[:limit]
        prev = by_article.get(article)
        if prev is None or len(bounded) > len(prev[1]):
            by_article[article] = (index, bounded)
    items = [(order_idx, art, text) for art, (order_idx, text) in by_article.items()]
    items.sort(key=lambda entry: entry[0])
    return items


def _gazette_general(code: str, query: str) -> tuple[list[dict], str]:
    """Fetch official gazette scope articles + top heading/bigram matches for substantive duties."""
    url, title, content, status = _fetch_gazette_pdf(code)
    if status != "ok":
        return [], status
    all_passages = _all_article_passages(content, limit=3500)
    chosen = []
    chosen_articles = set()
    if all_passages:
        dieu1_text = ""
        for _, art, text in all_passages:
            if art == "dieu 1":
                dieu1_text = text
                chosen.append((art, text))
                chosen_articles.add(art)
                break
        dieu1_has_subjects = "doi tuong ap dung" in search_key(dieu1_text)
        for _, art, text in all_passages:
            if art == "dieu 2" and art not in chosen_articles:
                head2_key = search_key(text.splitlines()[0])
                if "doi tuong ap dung" in head2_key or not dieu1_has_subjects:
                    chosen_articles.add(art)
                    if dieu1_text and chosen and (len(dieu1_text) + len(text) <= 2600):
                        merged_open = (dieu1_text + "\n\n" + text)[:3500]
                        chosen[0] = ("dieu 1", merged_open)
                    else:
                        chosen.append((art, text))
                break

        raw_q_tokens = [
            tok for tok in search_key(query).split()
            if len(tok) >= 2 and tok not in _GAZETTE_STOPWORDS
        ]
        query_terms = set(raw_q_tokens)
        query_bigrams = []
        for idx in range(len(raw_q_tokens) - 1):
            bg = raw_q_tokens[idx] + " " + raw_q_tokens[idx + 1]
            if bg not in query_bigrams:
                query_bigrams.append(bg)

        admin_skip_headings = (
            "giai thich tu ngu",
            "to chuc thuc hien",
            "hieu luc thi hanh",
            "trach nhiem thi hanh",
            "chanh van phong",
        )
        scored_rest = []
        for order_idx, art, text in all_passages:
            if art in chosen_articles:
                continue
            head_raw = text.splitlines()[0]
            head_key = search_key(head_raw)
            if any(skip_cue in head_key for skip_cue in admin_skip_headings):
                continue
            head_padded = " " + head_key + " "
            head_terms = set(head_key.split())
            body_key = search_key(text[:2500])
            body_padded = " " + body_key + " "
            body_terms = set(body_key.split())

            score = 0
            score += 3 * len(query_terms.intersection(head_terms))
            score += len(query_terms.intersection(body_terms))
            for bg in query_bigrams:
                bg_pad = " " + bg + " "
                if bg_pad in head_padded:
                    score += 6
                elif bg_pad in body_padded:
                    score += 2
            scored_rest.append((score, order_idx, art, text))
        scored_rest.sort(key=lambda entry: (-entry[0], entry[1]))
        for score, _, art, text in scored_rest:
            if len(chosen) >= 4:
                break
            if score > 0:
                chosen.append((art, text))
                chosen_articles.add(art)
        if len(chosen) < 2:
            for fallback_art in ("dieu 2", "dieu 3", "dieu 4"):
                if len(chosen) >= 4:
                    break
                for _, art, text in all_passages:
                    if art == fallback_art and art not in chosen_articles:
                        chosen.append((art, text))
                        chosen_articles.add(art)
                        break
    else:
        excerpt = content[:3500].strip()
        if len(excerpt) >= 40:
            chosen.append(("", excerpt))
    scan = get_indirect_injection_guardrail().scan_text
    documents = []
    for article, passage in chosen:
        if len(passage) < 40 or not scan(title + "\n" + passage)["is_safe"]:
            continue
        if article:
            evidence_kind = "article_body"
        else:
            evidence_kind = "gazette_excerpt"
        biz_meta = {
            "document_name": title,
            "source_url": url,
            "category": "Công báo Chính phủ",
            "legal_evidence_kind": evidence_kind,
            "legal_version": "as_published",
        }
        if article:
            biz_meta["legal_article"] = article
        documents.append({
            "chunk_id": "congbao-" + sha256(f"{url}\n{article}\n{passage}".encode("utf-8")).hexdigest()[:24],
            "source": url,
            "content": passage,
            "chunk_type": "text",
            "business_metadata": biz_meta,
        })
    if documents:
        return documents, "ok"
    return [], "no_documents"


def _select_legal_evidence(pool: list, articles: set[str]) -> tuple[list, set[str]]:
    """Greedily select up to 4 evidence entries maximizing coverage of requested articles."""
    remaining = pool.copy()
    uncovered = articles.copy()
    selected = []
    while remaining and len(selected) < 4:
        item = max(remaining, key=lambda entry: (len(entry[1] & uncovered), len(entry[2] & uncovered)))
        if articles and not (item[1] & uncovered) and selected:
            break
        remaining.remove(item)
        uncovered -= item[1]
        selected.append(item)
    return selected, uncovered


def _query_needs_scope_articles(query: str) -> bool:
    """Return True if the query asks about regulation scope or applicable subjects."""
    folded = " " + search_key(query) + " "
    return " pham vi dieu chinh " in folded or " doi tuong ap dung " in folded


def _selected_lacks_scope_articles(selected: list) -> bool:
    """Return True if none of the selected documents includes article bodies or scope cues."""
    for entry in selected:
        doc = entry[0]
        meta = doc.get("business_metadata") or {}
        if meta.get("legal_evidence_kind") == "article_body":
            return False
        folded = " " + search_key(str(doc.get("content") or "")) + " "
        if (
            " pham vi dieu chinh " in folded
            or " doi tuong ap dung " in folded
            or " dieu 1 " in folded
        ):
            return False
    return True


def search_legal_web(query: str, as_of=None) -> dict:
    """Use alternate providers and the gazette for missing numbered articles."""
    providers = PROVIDERS
    try:
        requested_date, _ = policy_query_date(query, as_of)
    except ValueError as error:
        return {"status": str(error), "provider": "", "documents": [], "attempts": []}
    if settings.env("LEGAL_WEB_SEARCH_PRIMARY", "").strip().lower() == "tavily":
        providers = ("tavily", "brave")
    articles = set(_extract_articles(search_key(query)))
    attempts = []
    pool = []
    selected = []
    uncovered = articles.copy()
    seen = set()
    for provider in providers:
        outcome = search_provider(provider, query)
        status = outcome["status"]
        if status == "ok":
            for doc in outcome["documents"]:
                article = doc["business_metadata"].get("legal_article")
                identity = (doc.get("source"), article, doc["content"])
                if identity in seen:
                    continue
                seen.add(identity)
                headings = {"dieu " + num.casefold() for _, num in _find_article_headings(doc["content"])}
                pool.append((doc, articles.intersection({article}), headings, provider))
            selected, uncovered = _select_legal_evidence(pool, articles)
            if uncovered:
                status = "incomplete_article_evidence"
        attempts.append({"provider": provider, "status": status})
        if status in {"ok", "invalid_legal_query"}:
            break
    cleaned_query = _strip_benign_quotes(query)
    code_list = []
    for raw_code in _extract_document_codes(cleaned_query):
        norm_code = "".join(raw_code.split()).upper()
        if norm_code and norm_code not in code_list:
            code_list.append(norm_code)
    if uncovered and 1 <= len(code_list) <= 2 and _query_is_public_legal(cleaned_query):
        for code in code_list:
            documents, status = _gazette_articles(code, uncovered)
            attempts.append({"provider": "congbao", "status": status})
            for doc in documents:
                article = doc["business_metadata"]["legal_article"]
                pool.append((doc, {article}, {article}, "congbao"))
            selected, uncovered = _select_legal_evidence(pool, articles)
            if not uncovered:
                break
    elif (
        not articles
        and 1 <= len(code_list) <= 2
        and _query_is_public_legal(cleaned_query)
        and (
            not selected
            or (_query_needs_scope_articles(cleaned_query) and _selected_lacks_scope_articles(selected))
        )
    ):
        gazette_pool = []
        for code in code_list:
            documents, status = _gazette_general(code, cleaned_query)
            attempts.append({"provider": "congbao", "status": status})
            if len(code_list) == 2:
                cap = 2
            else:
                cap = len(documents)
            for doc in documents[:cap]:
                gazette_pool.append((doc, set(), set(), "congbao"))
        if gazette_pool:
            if selected:
                pool = gazette_pool + pool
            else:
                pool.extend(gazette_pool)
            selected, uncovered = _select_legal_evidence(pool, articles)
    if selected:
        providers_used = list(dict.fromkeys(item[3] for item in selected))
        result_status = "ok"
        if uncovered:
            result_status = "incomplete_article_evidence"
        documents = [item[0] for item in selected]
        if requested_date is not None:
            day = requested_date.isoformat()
            for doc in documents:
                metadata = doc["business_metadata"]
                validity = metadata.get("legal_validity_window") or {}
                status = "reference_only"
                start, end = validity.get("effective_from"), validity.get("effective_to")
                if start and start <= day and (not end or day <= end):
                    status = "effective"
                metadata["temporal"] = {"status": status, "as_of": day, "requested_date": True}
        return {"status": result_status, "provider": providers_used[0], "providers": providers_used,
                "documents": documents, "attempts": attempts}
    status = attempts[-1]["status"]
    if uncovered and attempts[-1]["provider"] == "congbao":
        status = "incomplete_article_evidence"
    return {"status": status, "provider": "", "documents": [], "attempts": attempts}
