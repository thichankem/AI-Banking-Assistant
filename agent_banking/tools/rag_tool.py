# -*- coding: utf-8 -*-
"""Banking RAG Tool for LangGraph / Agentic Workflows."""

from pathlib import Path
import time

from agent_banking.chunking.universal.planning.schema import payload_index_key
from agent_banking.config.settings import settings
from agent_banking.core.numeric_tokens import extract_canonical_numeric_tokens
from agent_banking.core.policy_dates import policy_query_date
from agent_banking.core.search_text import extract_chunk_pages, is_procedure_query, search_key
from agent_banking.retrieval.hybrid_retriever import HybridRetriever, RetrievalUnavailable
from agent_banking.retrieval.policy_graph import GRAPH_FILENAME, expand_links
from agent_banking.retrieval.policy_versions import PolicyVersions
from agent_banking.tools.excel_fee_search import (
    _FEE_TABLE_CUES,
    _PIN_STOPWORDS,
    _source_stem,
    chunk_excel_sheet_key as _chunk_excel_sheet_key,
    exact_excel_fee_evidence as _exact_excel_fee_evidence,
    maybe_auto_excel_summary as _maybe_auto_excel_summary,
)
from agent_banking.tools.excel_rows import lookup_excel_rows
from agent_banking.tools.extensions.banking_query import decompose_subqueries
from agent_banking.tracing.tracer import trace_span
from agent_banking.vector_db.qdrant_store import QdrantBankingStore, compute_corpus_table_paths

RAG_TOOL_DESCRIPTION = settings.prompt("tools.rag_description")
TOOL_TEMPLATES = settings.prompt_data("tools.templates")
_RAG_CFG = settings.get("tools.runtime.rag_tool")
_HEADER_CFG = _RAG_CFG["guide_header"]
_LOGO_CFG = _RAG_CFG["guide_logo"]
_NEIGHBOR_CFG = _RAG_CFG["neighbors"]
_SOURCE_CFG = _RAG_CFG["source_matching"]

_FEE_DOMAIN_TRIGGER_CUES = (
    " bieu phi ", " muc phi ", " tinh phi ", " phi chuyen ", " phi nop ", " phi rut ",
    " nop tien mat ", " rut tien mat ", " sec ", " sec trang ", " bao chi ", " tai quay ",
    " chuyen tien nhanh ", " so tiet kiem ", " tien gui tiet kiem ", " ngoai te mat ",
    " cung ung sec ", " huy lenh chuyen tien ", " xac nhan so du ",
    " chuyen quyen so huu so ", " cap lai so tiet kiem ", " rut ngoai te ",
    " nop ngoai te ", " phan hang ",
)
_SCHEDULE_TABLE_CUES = (
    " phi ban dau ", " ty le ", " lo trinh ", " muc tran ", " han muc ",
    " bang 1 ", " table 1 ", " khau tru ", " phan bo ", " so sanh ",
)
_APP_STEP_ONLY_CUES = (
    " cac buoc ", " huong dan su dung ", " thao tac tren app ", " tren ung dung ",
    " quy trinh ", " nuot tien ", " nuot the ", " thoi han tra soat ", " tiep nhan tra soat ",
)
_DIAGRAM_CUES = (" hinh 1 ", " hinh 2 ", " hinh 3 ", " so do ", " luu do ", " chu trinh ", " lo trinh ", " thap ")
_DIAGRAM_CHUNK_MARKERS = (" hinh 1 ", " hinh 2 ", " hinh 3 ", " so do ", " quy trinh chuan ", " ma tran ")
_WORKFLOW_DISCRIMINATORS = ("lan dau", "dinh ky", "sau khi kich hoat", "truoc han", "toan bo", "mot phan")
_DIGITAL_RESERVE_CUES = (
    " truc tuyen ", " online ", " a pay ", " apay ", " napas 247 ", " 24 7 ",
    " a smart ", " virtual card ", " chung khoan ", " a digi ", " lan dau ",
    " kich hoat tam thoi ",
)
_STRUCTURAL_UNITS = ("dieu", "buoc", "hinh", "bang")
_DOC_CODE_PREFIXES = frozenset(("bc", "bh", "bp", "gd", "hdsd", "ml", "nv", "pl", "td", "the", "vh"))


def _unwrap_chunk(item):
    """Return the inner chunk dictionary when item wraps it under the 'chunk' key."""
    if isinstance(item, dict):
        return item.get("chunk", item)
    return item


def _chunks_linked(left: dict, right: dict) -> bool:
    """Return True when left and right are doubly linked adjacent chunks."""
    return (
        left.get("next_chunk_id") == right.get("chunk_id")
        and right.get("prev_chunk_id") == left.get("chunk_id")
    )


def _scopes_compatible(ch_a: dict, ch_b: dict) -> bool:
    """Return True if two chunks share a publication scope or both omit scope metadata."""
    scopes_a = set((ch_a.get("business_metadata") or {}).get("publication_scopes", ()))
    scopes_b = set((ch_b.get("business_metadata") or {}).get("publication_scopes", ()))
    if not scopes_a and not scopes_b:
        return True
    return bool(scopes_a.intersection(scopes_b))


def _table_id_of(chunk: dict) -> str:
    """Return the table_id string from chunk.table_data, or an empty string."""
    td = chunk.get("table_data")
    if isinstance(td, dict):
        return str(td.get("table_id") or "")
    return ""


def _parse_source_code(text: str):
    """Parse leading document code such as 'hdsd 38', 'hdsd 03', or 'hdsd38' without regex."""
    if not text:
        return None
    parts = text.split()
    if not parts:
        return None
    first = parts[0]
    alpha_len = 0
    while alpha_len < len(first) and "a" <= first[alpha_len] <= "z":
        alpha_len += 1
    if not 2 <= alpha_len <= 5:
        return None
    prefix = first[:alpha_len]
    if alpha_len == len(first):
        if len(parts) < 2 or not parts[1].isascii() or not parts[1].isdecimal():
            return None
        raw_digits = parts[1]
    else:
        tail = first[alpha_len:]
        if not tail.isascii() or not tail.isdecimal():
            return None
        raw_digits = tail
    trimmed = raw_digits[:-1].lstrip("0") + raw_digits[-1]
    if not 1 <= len(trimmed) <= 3:
        return None
    return (prefix, trimmed)


def _is_structural_number_token(token: str) -> bool:
    """Return True if token is 1-3 ASCII digits optionally followed by a single lowercase letter."""
    if not token or not token.isascii():
        return False
    digit_len = 0
    while digit_len < len(token) and token[digit_len].isdigit():
        digit_len += 1
    if not 1 <= digit_len <= 3:
        return False
    rest = token[digit_len:]
    if not rest:
        return True
    return len(rest) == 1 and "a" <= rest <= "z"


def _extract_structural_targets(folded_key: str) -> set:
    """Extract targets like 'dieu 6', 'buoc 2', 'phu luc 1a' from search_key text without regex."""
    targets = set()
    if not folded_key:
        return targets
    tokens = folded_key.split()
    count = len(tokens)
    for idx, tok in enumerate(tokens):
        if tok in _STRUCTURAL_UNITS and idx + 1 < count and _is_structural_number_token(tokens[idx + 1]):
            targets.add(f"{tok} {tokens[idx + 1]}")
        elif tok == "phu" and idx + 2 < count and tokens[idx + 1] == "luc" and _is_structural_number_token(tokens[idx + 2]):
            targets.add(f"phu luc {tokens[idx + 2]}")
    return targets


def _find_query_page_spans(text: str) -> list:
    """Locate 'trang [so] N' or 'page N' spans (1 <= N <= 9999) without regex."""
    if not text:
        return []
    tokens = []
    n_chars, cursor = len(text), 0
    while cursor < n_chars:
        while cursor < n_chars and text[cursor].isspace():
            cursor += 1
        if cursor >= n_chars:
            break
        start = cursor
        while cursor < n_chars and not text[cursor].isspace():
            cursor += 1
        tokens.append((start, cursor, text[start:cursor]))

    spans, idx, n_toks = [], 0, len(tokens)
    punct = ",.;:!?()[]{}\"'"
    while idx < n_toks:
        s0, _, w0 = tokens[idx]
        lead0 = len(w0) - len(w0.lstrip(punct))
        clean0 = w0.strip(punct).lower()
        if clean0 in ("trang", "page") and idx + 1 < n_toks:
            num_tok_idx = idx + 1
            if tokens[idx + 1][2].strip(punct).lower() in ("số", "so") and idx + 2 < n_toks:
                num_tok_idx = idx + 2
            s_num, _, w_num = tokens[num_tok_idx]
            trail_trimmed = w_num.rstrip(punct)
            lead_trimmed = trail_trimmed.lstrip(punct)
            if (
                lead_trimmed and lead_trimmed == trail_trimmed and 1 <= len(lead_trimmed) <= 4
                and lead_trimmed.isascii() and lead_trimmed.isdecimal() and lead_trimmed[0] != "0"
            ):
                spans.append((s0 + lead0, s_num + len(trail_trimmed), lead_trimmed))
                idx = num_tok_idx + 1
                continue
        idx += 1
    return spans


def _extract_query_pages(text: str) -> set:
    """Return the set of page number strings explicitly referenced in text."""
    return {page_str for _, _, page_str in _find_query_page_spans(text)}


def _strip_query_page_mentions(text: str) -> str:
    """Replace explicit page-reference spans in text with single spaces."""
    spans = _find_query_page_spans(text)
    if not spans:
        return text
    parts, last = [], 0
    for s_idx, e_idx, _ in spans:
        parts.extend((text[last:s_idx], " "))
        last = e_idx
    parts.append(text[last:])
    return "".join(parts)


class AmbiguousSource(ValueError):
    """Raised when a requested source basename matches multiple indexed documents."""

    def __init__(self, sources):
        """Store the sorted list of ambiguous source identifiers."""
        super().__init__("Source basename is ambiguous; use the complete source label")
        self.sources = sorted(sources)


def _extract_explicit_doc_codes(query_key: str) -> list[str]:
    """Extract normalized 2-token corpus codes like 'bp 08', 'bc 01', 'the 14' from query_key."""
    words = str(query_key or "").split()
    codes = []
    for idx, tok in enumerate(words):
        if tok in _DOC_CODE_PREFIXES and idx + 1 < len(words):
            num = words[idx + 1]
            if num.isascii() and num.isdecimal() and 1 <= len(num) <= 2:
                if len(num) == 1:
                    num = "0" + num
                code = f"{tok} {num}"
                if code not in codes:
                    codes.append(code)
    return codes


def _score_explicit_code_chunk(
    ch: dict, q_words: set[str], q_bigrams: set[str], q_num_tokens: set[str],
    wants_numbers: bool, code: str, in_candidates: bool = False,
) -> tuple[int, set[str]]:
    """Score a chunk from an explicitly requested document code against query terms and numbers."""
    sec_title = str(ch.get("section_title") or "")
    full_text = sec_title + " " + str(ch.get("content") or "")[:900]
    sec_key = search_key(sec_title)
    c_key = search_key(full_text)
    c_padded = " " + c_key + " "
    score = len(q_words.intersection(set(c_key.split()))) + 2 * len(q_words.intersection(set(sec_key.split())))
    matched_bgs = set()
    for bg in q_bigrams:
        if (" " + bg + " ") in c_padded:
            score += 4
            matched_bgs.add(bg)
    if q_num_tokens:
        score += 6 * len(q_num_tokens.intersection(set(extract_canonical_numeric_tokens(full_text, max_tokens=24))))
    if wants_numbers:
        if any(c.isdigit() for c in full_text):
            score += 2
        if ch.get("chunk_type") == "table" or bool(ch.get("table_data")):
            score += 3
    if code.startswith("the ") and any(cue in sec_key for cue in ("dieu kien", "bieu phi", "han muc", "phi thuong nien")):
        score += 2
    if in_candidates:
        score += 1
    return score, matched_bgs


def _pin_explicit_doc_codes(query_key, candidates, ranked, related, seen, policy, labels, exact, reranked=None, top_k: int = 0):
    """Ensure every explicitly named corpus document code appears in primary retrieved evidence."""
    explicit_codes = _extract_explicit_doc_codes(query_key)
    if not explicit_codes:
        return
    if reranked is not None:
        anchor_chunks = ranked
    else:
        anchor_chunks = [*ranked, *(_unwrap_chunk(it) for it in related)]
    present_stems = [
        search_key(_source_stem(str(ch["source"])))
        for ch in anchor_chunks if isinstance(ch, dict) and ch.get("source")
    ]
    ranked_keys = {
        (ch.get("source"), payload_index_key(ch))
        for ch in anchor_chunks if isinstance(ch, dict) and ch.get("source")
    }
    q_word_seq = [w for w in query_key.split() if len(w) >= 2]
    q_words = {w for w in query_key.split() if len(w) >= 2 or w.isdecimal()}
    q_bigrams = {q_word_seq[i] + " " + q_word_seq[i + 1] for i in range(len(q_word_seq) - 1)}
    q_num_tokens = set(extract_canonical_numeric_tokens(query_key, max_tokens=16))
    wants_numbers = any(
        cue in query_key
        for cue in (" ty ", " trieu ", " % ", " tang ", " giam ", " so sanh ", " chi tieu ", " loi nhuan ", " tong tai san ", " car ", " casa ")
    )

    def _evict_index(src_counts: dict) -> int | None:
        """Choose the lowest-ranked non-essential reranked index to evict for a pinned chunk."""
        for idx in range(len(reranked) - 1, -1, -1):
            r_ch = _unwrap_chunk(reranked[idx])
            if isinstance(r_ch, dict) and src_counts.get(str(r_ch.get("source") or ""), 0) >= 2:
                return idx
        for idx in range(len(reranked) - 1, 0, -1):
            r_ch = _unwrap_chunk(reranked[idx])
            if not isinstance(r_ch, dict):
                continue
            r_stem = search_key(_source_stem(str(r_ch.get("source") or "")))
            if not any(r_stem.startswith(ec + " ") or r_stem == ec for ec in explicit_codes):
                return idx
        return None

    def _add_pinned_chunk(picked_ch: dict) -> bool:
        """Insert a pinned explicit-code chunk into reranked (evicting if full) or related results."""
        identity = (picked_ch.get("source"), payload_index_key(picked_ch))
        if reranked is not None:
            if identity in ranked_keys:
                return False
            for r_idx in range(len(related) - 1, -1, -1):
                r_ch = _unwrap_chunk(related[r_idx])
                if isinstance(r_ch, dict) and (r_ch.get("source"), payload_index_key(r_ch)) == identity:
                    related.pop(r_idx)
            if top_k > 0 and len(reranked) >= top_k:
                src_counts: dict[str, int] = {}
                for it in reranked:
                    r_ch = _unwrap_chunk(it)
                    if isinstance(r_ch, dict):
                        r_src = str(r_ch.get("source") or "")
                        src_counts[r_src] = src_counts.get(r_src, 0) + 1
                evict_idx = _evict_index(src_counts)
                if evict_idx is not None:
                    ev_ch = _unwrap_chunk(reranked.pop(evict_idx))
                    if isinstance(ev_ch, dict):
                        related.append({"chunk": ev_ch})
            reranked.append({"chunk": picked_ch, "relevance_score": 0.85, "rerank_score": 0.85, "rerank_method": "explicit_code_pin"})
            ranked_keys.add(identity)
            seen.add(identity)
            ranked.append(picked_ch)
            present_stems.append(search_key(_source_stem(str(picked_ch.get("source") or ""))))
            return True
        if identity not in seen:
            related.append({"chunk": picked_ch})
            seen.add(identity)
            present_stems.append(search_key(_source_stem(str(picked_ch.get("source") or ""))))
            return True
        return False

    added = 0
    for code in explicit_codes:
        if added >= 3:
            break
        if any(stem.startswith(code + " ") or stem == code for stem in present_stems):
            continue
        best_score, picked, picked_bgs, seen_scored = -1, None, set(), set()
        for item in candidates:
            ch = _unwrap_chunk(item)
            if not isinstance(ch, dict):
                continue
            src = str(ch.get("source") or "")
            stem = search_key(_source_stem(src))
            if (stem.startswith(code + " ") or stem == code) and policy.allows(ch, labels):
                if not exact or matches_exact({"chunk": ch}, exact):
                    seen_scored.add((src, payload_index_key(ch)))
                    sc, bgs = _score_explicit_code_chunk(ch, q_words, q_bigrams, q_num_tokens, wants_numbers, code, in_candidates=True)
                    if sc > best_score:
                        best_score, picked, picked_bgs = sc, ch, bgs
        scored_corpus = []
        for src, src_chunks in policy.chunks_by_source.items():
            stem = search_key(_source_stem(str(src)))
            if not (stem.startswith(code + " ") or stem == code):
                continue
            for ch in src_chunks:
                ch_id = (ch.get("source"), payload_index_key(ch))
                if ch_id in seen_scored or not policy.allows(ch, labels) or (exact and not matches_exact({"chunk": ch}, exact)):
                    continue
                sc, bgs = _score_explicit_code_chunk(ch, q_words, q_bigrams, q_num_tokens, wants_numbers, code, in_candidates=False)
                scored_corpus.append((sc, bgs, ch))
                if sc > best_score:
                    best_score, picked, picked_bgs = sc, ch, bgs
        if picked is not None and _add_pinned_chunk(picked):
            added += 1
            if code == "ml 01" and added < 3 and q_bigrams:
                best_second_sc, picked_second = 3, None
                for sc, bgs, ch in scored_corpus:
                    if ch is not picked and (bgs - picked_bgs) and sc > best_second_sc:
                        best_second_sc, picked_second = sc, ch
                if picked_second is not None and _add_pinned_chunk(picked_second):
                    added += 1


def _merge_subquery_candidates(primary_items, sub_batches, limit, secondary_weight: float = 0.70):
    """Fuse multi-subquery hybrid pools using weighted RRF without extra rerank calls."""
    if not sub_batches:
        return primary_items
    merged = {}
    for rank, item in enumerate(primary_items, start=1):
        raw = _unwrap_chunk(item)
        if not isinstance(raw, dict):
            continue
        key = (str(raw.get("source") or ""), payload_index_key(raw))
        entry = dict(item)
        base_rrf = entry.get("rrf_score")
        if not isinstance(base_rrf, (int, float)):
            base_rrf = 1.0 / (60.0 + rank)
        entry["_fusion_score"] = float(base_rrf) + (0.015 / (60.0 + rank))
        merged[key] = entry
    for batch_info in sub_batches:
        if isinstance(batch_info, tuple) and len(batch_info) == 2:
            batch, b_weight = batch_info
        else:
            batch, b_weight = batch_info, secondary_weight
        for rank, item in enumerate(batch, start=1):
            raw = _unwrap_chunk(item)
            if not isinstance(raw, dict):
                continue
            key = (str(raw.get("source") or ""), payload_index_key(raw))
            add_score = b_weight / (60.0 + rank)
            if key in merged:
                merged[key]["_fusion_score"] += add_score
            else:
                merged[key] = {**item, "_fusion_score": add_score}
    ranked_pool = sorted(merged.values(), key=lambda x: x.get("_fusion_score", 0.0), reverse=True)
    for item in ranked_pool:
        item.pop("_fusion_score", None)
    return ranked_pool[:limit]


def _reserve_query_targets(candidates, ranked, seen, query):
    """Keep bounded, structurally aligned and digital-channel evidence that the reranker missed."""
    query_key = search_key(query)
    padded_q = f" {query_key} "
    targets = _extract_structural_targets(query_key)
    workflow = {term for term in _WORKFLOW_DISCRIMINATORS if f" {term} " in padded_q}
    need_digital_slot = any(cue in padded_q for cue in _DIGITAL_RESERVE_CUES) and not any(_app_guide(ch) for ch in ranked)
    if not targets and not workflow and not need_digital_slot:
        return []
    q_words = {tok for tok in query_key.split() if (len(tok) >= 3 or tok.isdigit()) and tok not in _PIN_STOPWORDS}
    ranked_sources = {chunk.get("source") for chunk in ranked}
    chosen, digital_added = [], False
    for item in candidates[:18]:
        if not isinstance(item, dict):
            continue
        chunk = item.get("chunk", item)
        source = chunk.get("source")
        identity = (source, payload_index_key(chunk))
        if identity in seen or not source:
            continue
        heading = search_key(str(chunk.get("section_title") or "") + " " + str(chunk.get("content") or "")[:180])
        title = search_key(_source_stem(source))
        is_target = bool(targets.intersection(_extract_structural_targets(heading)))
        is_workflow = source not in ranked_sources and any(f" {term} " in f" {title} " for term in workflow)
        is_digital = False
        if need_digital_slot and not digital_added and _app_guide(chunk):
            cand_words = set((title + " " + search_key(str(chunk.get("content") or "")[:320])).split())
            if len(q_words.intersection(cand_words)) >= 2:
                is_digital = True
        if is_target or is_workflow or is_digital:
            chosen.append(item)
            seen.add(identity)
            ranked_sources.add(source)
            if is_digital:
                digital_added = True
            if len(chosen) == 2:
                break
    return chosen


def matches_exact(item: dict, exact: str) -> bool:
    """Return True if the normalized exact phrase appears in any core text or metadata field."""
    raw = _unwrap_chunk(item)
    meta = raw.get("business_metadata") or {}
    fields = [raw.get(f) for f in ("source", "section_title", "breadcrumb", "content")]
    fields += [meta.get(f) for f in ("document_name", "product_name", "service_code")]
    needle = " " + search_key(exact) + " "
    return any(needle in " " + search_key(v) + " " for v in fields if isinstance(v, str))


def _relevant_result(item):
    """Apply method-specific lexical, cross-encoder, and dense relevance thresholds to a result."""
    if "relevance_score" not in item:
        return True
    method = item.get("rerank_method")
    score = float(item.get("relevance_score") or 0.0)
    dense = float(item.get("dense_score") or 0.0)
    min_dense = float(_RAG_CFG.get("min_dense_evidence_score", 0.42))
    if method == "local_lexical":
        return score > 0.0 or dense >= min_dense
    if method == "cloud_cross_encoder":
        return score >= float(_RAG_CFG.get("min_rerank_evidence_score", 0.02)) or dense >= min_dense
    return True


def _extract_item_pages(raw: dict) -> list:
    """Delegate extraction of page numbers from a raw chunk dictionary."""
    return extract_chunk_pages(raw)


def _summarize_rag_items(items, limit=15):
    """Build compact score, bounded content, and snippet previews for tracing."""
    if not isinstance(items, list):
        return []
    summary = []
    for idx, item in enumerate(items[:limit], 1):
        if not isinstance(item, dict):
            continue
        raw = item.get("chunk", item)
        if not isinstance(raw, dict):
            raw = {}
        full_text = str(raw.get("content") or raw.get("original_text") or raw.get("text") or "").strip()
        if len(full_text) > 600:
            snippet = full_text[:597] + "..."
        else:
            snippet = full_text
        summary.append({
            "rank": idx,
            "chunk_id": str(raw.get("chunk_id") or item.get("chunk_id") or ""),
            "source": str(raw.get("source") or ""),
            "section_title": str(raw.get("section_title") or ""),
            "breadcrumb": str(raw.get("breadcrumb") or ""),
            "chunk_type": str(raw.get("chunk_type") or "text"),
            "rrf_score": item.get("rrf_score"), "dense_score": item.get("dense_score"),
            "bm25_score": item.get("bm25_score"), "dense_rank": item.get("dense_rank"),
            "bm25_rank": item.get("bm25_rank"), "rerank_score": item.get("rerank_score"),
            "rerank_method": item.get("rerank_method"), "page_numbers": _extract_item_pages(raw),
            "char_count": len(full_text), "snippet": snippet, "content": full_text[:4000],
        })
    return summary


def _context_section(chunk, procedure):
    """Return the enclosing section breadcrumb used to group neighboring chunks."""
    breadcrumb = str(chunk.get("breadcrumb") or "")
    title_key = search_key(str(chunk.get("section_title") or ""))
    step_prefixes = tuple(_RAG_CFG["step_prefixes"])
    separator_token = str(_RAG_CFG["breadcrumb_separator"])
    if procedure and any(title_key.startswith(prefix) for prefix in step_prefixes):
        parent, separator, _ = breadcrumb.rpartition(separator_token)
        if separator:
            return parent
    return breadcrumb or str(chunk.get("section_title") or "")


def _app_guide(chunk):
    """Return True if the chunk belongs to an app user-guide document."""
    name = str(chunk.get("source") or "").replace("\\", "/").rsplit("/", 1)[-1]
    return search_key(name).startswith(str(_RAG_CFG["app_guide_prefix"]))


def _guide_header(chunk):
    """Return True if the chunk matches the configured app-guide header signature."""
    body = str(chunk.get("content") or "")
    key = search_key(body)
    return (
        len(body) <= int(_HEADER_CFG["max_length"])
        and all(term in key for term in _HEADER_CFG["required_terms"])
        and all(term not in body for term in _HEADER_CFG["excluded_terms"])
    )


def _guide_logo(chunk):
    """Return True if the chunk matches the configured app-guide logo banner signature."""
    title = search_key(str(chunk.get("section_title") or ""))
    body = str(chunk.get("content") or "")
    return (
        title in tuple(_LOGO_CFG["titles"])
        and len(body) <= int(_LOGO_CFG["max_length"])
        and str(_LOGO_CFG["body_term"]) in search_key(body)
    )


def _source_neighbors(anchor, ordered, positions, procedure):
    """Collect compatible adjacent chunks within the anchor's section up to configured hop limits."""
    position = positions.get(payload_index_key(anchor))
    section = _context_section(anchor, procedure)
    if position is None or not section:
        return []
    anchor_scopes = set(anchor.get("business_metadata", {}).get("publication_scopes", []))
    found = []
    app_steps = procedure and _app_guide(anchor)
    if app_steps:
        hop_limit = int(_NEIGHBOR_CFG["app_guide_hop_limit"])
        step_limit = int(_NEIGHBOR_CFG["app_guide_step_limit"])
    else:
        hop_limit = int(_NEIGHBOR_CFG["default_hop_limit"])
        step_limit = int(_NEIGHBOR_CFG["default_step_limit"])
    separator = str(_RAG_CFG["breadcrumb_separator"])
    section_prefix = section + separator
    step_prefixes = tuple(_RAG_CFG["step_prefixes"])
    seen_texts = set()
    anchor_norm = " ".join(str(anchor.get("content") or "").split()).casefold()
    if anchor_norm:
        seen_texts.add(anchor_norm)

    for direction in (-1, 1):
        previous, scopes, logical_distance = anchor, anchor_scopes, 0
        for hop in range(1, hop_limit + 1):
            index = position + direction * hop
            if not 0 <= index < len(ordered):
                break
            chunk = ordered[index]
            if direction == -1:
                left, right = chunk, previous
            else:
                left, right = previous, chunk
            if not _chunks_linked(left, right):
                break
            nb_scopes = set(chunk.get("business_metadata", {}).get("publication_scopes", []))
            if (scopes or nb_scopes) and not scopes.intersection(nb_scopes):
                break
            if scopes:
                scopes = scopes.intersection(nb_scopes)
            previous = chunk
            current_section = _context_section(chunk, procedure)
            if app_steps:
                child_heading = current_section.removeprefix(section_prefix).split(separator, 1)[0]
                if (current_section.startswith(section_prefix) and search_key(child_heading).startswith(step_prefixes)) or _guide_logo(chunk) or (current_section == section and _guide_header(chunk)):
                    continue
            if current_section != section:
                break
            chunk_norm = " ".join(str(chunk.get("content") or "").split()).casefold()
            if chunk_norm:
                if chunk_norm in seen_texts:
                    continue
                seen_texts.add(chunk_norm)
            logical_distance += 1
            found.append((logical_distance, index, chunk))
            if logical_distance == step_limit:
                break
    return sorted(found, key=lambda item: (item[0], item[1]))


def _attach_table_hierarchy_view(items, table_paths, table_notes):
    """Attach transient inherited table path and note metadata on shallow chunk copies."""
    if not items or (not table_paths and not table_notes):
        return items
    enriched = []
    for item in items:
        raw = _unwrap_chunk(item)
        if not isinstance(item, dict) or not isinstance(raw, dict):
            enriched.append(item)
            continue
        key = payload_index_key(raw)
        if table_paths:
            path_val = str(table_paths.get(key) or "").strip()
        else:
            path_val = ""
        if table_notes:
            note_val = str(table_notes.get(key) or "").strip()
        else:
            note_val = ""
        if not path_val and not note_val:
            enriched.append(item)
            continue
        meta_copy = dict(raw.get("business_metadata") or {})
        chunk_copy = dict(raw)
        if path_val:
            chunk_copy["_inherited_table_path"] = path_val
            if not meta_copy.get("table_group_path"):
                meta_copy["table_group_path"] = path_val
        if note_val and not meta_copy.get("table_notes"):
            meta_copy["table_notes"] = note_val
        chunk_copy["business_metadata"] = meta_copy
        if "chunk" in item:
            enriched.append({**item, "chunk": chunk_copy})
        else:
            enriched.append(chunk_copy)
    return enriched


def _pin_intra_document_targets(ranked, ordered, seen, clean_query, related, related_limit):
    """Pin high-signal same-document tables, diagrams, or app steps missed by top_k."""
    if not ranked or len(related) >= related_limit:
        return
    query_key = " " + search_key(clean_query) + " "
    q_tokens = []
    for tok in query_key.split():
        if (len(tok) >= 3 or tok.isdigit()) and tok not in _PIN_STOPWORDS and tok not in q_tokens:
            q_tokens.append(tok)
    if not q_tokens:
        return

    wants_fee_table = any(cue in query_key for cue in (*_FEE_TABLE_CUES, *_SCHEDULE_TABLE_CUES))
    wants_diagram = any(cue in query_key for cue in _DIAGRAM_CUES)
    fee_terms = set()
    if wants_fee_table:
        words = query_key.split()
        fee_terms = {" ".join(words[i:i + 3]) for i, w in enumerate(words[:-2]) if w == "phi" and all(p not in _PIN_STOPWORDS for p in words[i:i + 3])}
    time_prefix = str(_RAG_CFG["guide_header"].get("excluded_terms", ["09:41"])[0])

    sibling_keys, anchor_table_ids, primary_sources, seen_sources = {}, {}, [], set()
    for anchor in ranked[:2]:
        src = anchor.get("source")
        if not src or src not in ordered:
            continue
        if src not in seen_sources:
            seen_sources.add(src)
            primary_sources.append((src, anchor))
        tid = _table_id_of(anchor)
        if tid:
            anchor_table_ids.setdefault(src, set()).add(tid)
        passages, positions = ordered[src]
        pos = positions.get(payload_index_key(anchor))
        anchor_sec = str(anchor.get("section_title") or "").strip()
        if pos is not None and anchor_sec:
            src_sibs = sibling_keys.setdefault(src, set())
            for delta in (-1, 1):
                sib_idx = pos + delta
                if 0 <= sib_idx < len(passages):
                    sib = passages[sib_idx]
                    if delta == -1:
                        linked = _chunks_linked(sib, anchor)
                    else:
                        linked = _chunks_linked(anchor, sib)
                    if linked and str(sib.get("section_title") or "").strip() == anchor_sec:
                        src_sibs.add(payload_index_key(sib))

    if wants_fee_table or wants_diagram:
        threshold = 3
    else:
        threshold = 4
    table_slice_counts, ref_targets = {}, set()
    for _, anchor in primary_sources:
        for pch in ordered[anchor.get("source")][0]:
            tid = _table_id_of(pch)
            if tid:
                table_slice_counts[tid] = table_slice_counts.get(tid, 0) + 1
        ref_targets.update(_extract_structural_targets(search_key(str(anchor.get("content") or ""))))

    note_cues = (" luu y ", " ghi chu ", " mien phi ", " toi thieu ", " toi da ")
    pinned = []
    for src, anchor in primary_sources:
        passages, _ = ordered[src]
        wants_app_subflow = _app_guide(anchor)
        src_sibs, src_tbl_ids = sibling_keys.get(src, set()), anchor_table_ids.get(src, set())
        for idx, cand in enumerate(passages):
            cand_key_id = payload_index_key(cand)
            ident = (cand.get("source"), cand_key_id)
            if ident in seen or not _scopes_compatible(anchor, cand):
                continue
            if wants_app_subflow and (_guide_logo(cand) or _guide_header(cand)):
                continue
            sec_str = str(cand.get("section_title") or "") + " " + str(cand.get("breadcrumb") or "")
            sec_key = " " + search_key(sec_str) + " "
            content_str = str(cand.get("content") or "")
            neighbor_ctx = ""
            if cand.get("chunk_type") == "table" or bool(cand.get("table_data")):
                cand_sec_title = str(cand.get("section_title") or "").strip()
                for n_delta in (-1, 1):
                    n_idx = idx + n_delta
                    if 0 <= n_idx < len(passages):
                        nb = passages[n_idx]
                        if str(nb.get("section_title") or "").strip() == cand_sec_title or (nb.get("next_chunk_id") == cand.get("chunk_id") or cand.get("next_chunk_id") == nb.get("chunk_id")):
                            neighbor_ctx += " " + str(nb.get("section_title") or "") + " " + str(nb.get("content") or "")[:200]
                if cand_sec_title:
                    for p_idx in range(idx - 1, max(-1, idx - 8), -1):
                        p_ch = passages[p_idx]
                        if str(p_ch.get("section_title") or "").strip() != cand_sec_title:
                            break
                        if p_ch.get("chunk_type") != "table" and not p_ch.get("table_data"):
                            neighbor_ctx += " " + str(p_ch.get("content") or "")[:200]
                    for p_idx in range(idx + 1, min(len(passages), idx + 8)):
                        p_ch = passages[p_idx]
                        if str(p_ch.get("section_title") or "").strip() != cand_sec_title:
                            break
                        if p_ch.get("chunk_type") != "table" and not p_ch.get("table_data"):
                            neighbor_ctx += " " + str(p_ch.get("content") or "")[:200]
            cand_key = " " + search_key(content_str + " " + sec_str + " " + str(cand.get("table_data") or "") + " " + neighbor_ctx) + " "
            cand_tokens = set(cand_key.split())
            token_hits = sum(1 for tok in q_tokens if tok in cand_tokens)
            sec_targets = _extract_structural_targets(sec_key.strip())
            matches_intra_ref = bool(ref_targets and sec_targets and ref_targets.intersection(sec_targets))
            if token_hits == 0 and not matches_intra_ref:
                continue

            score = token_hits
            cand_tbl_id = _table_id_of(cand)
            is_table_chunk = cand.get("chunk_type") == "table" or bool(cand.get("table_data")) or " phu luc " in sec_key or " bieu phi " in sec_key
            if wants_fee_table and is_table_chunk:
                score += 3
                body_key = " " + search_key(content_str) + " "
                for fee_term in fee_terms:
                    if f" {fee_term} " in body_key:
                        score += 4
                        if extract_canonical_numeric_tokens(content_str, max_tokens=1):
                            score += 2
                if anchor is ranked[0]:
                    score += 1
            if cand_tbl_id and cand_tbl_id in src_tbl_ids:
                slice_total = table_slice_counts.get(cand_tbl_id, 0)
                if 2 <= slice_total <= 5 and (token_hits >= 1 or any(nc in cand_key for nc in note_cues)):
                    score += 3
                elif token_hits >= 2:
                    score += 2
            if matches_intra_ref:
                score += 4
            has_diagram_cue = any(marker in cand_key for marker in _DIAGRAM_CHUNK_MARKERS)
            if wants_diagram and has_diagram_cue:
                score += 3
            if wants_app_subflow:
                instr_lines = []
                for line in content_str.splitlines():
                    if line.strip().startswith(time_prefix):
                        break
                    instr_lines.append(line)
                instr_tokens = set(search_key(" ".join(instr_lines)).split())
                if sum(1 for tok in q_tokens if tok in instr_tokens) >= 2:
                    score += 2
            if cand_key_id in src_sibs and (token_hits >= 1 or is_table_chunk or has_diagram_cue):
                score += 2
            if score >= threshold:
                pinned.append((score, token_hits, idx, ident, cand, anchor["chunk_id"]))

    pinned.sort(key=lambda item: (-item[0], -item[1], item[2]))
    for _, _, _, ident, cand, anchor_id in pinned:
        if len(related) >= related_limit:
            break
        if ident not in seen:
            related.append({"chunk": cand, "context_for": anchor_id})
            seen.add(ident)


class BankingRAGTool:
    """Tool for retrieving banking knowledge and regulatory policies."""

    name: str = str(_RAG_CFG["name"])
    description: str = RAG_TOOL_DESCRIPTION

    def __init__(self, pipeline_instance=None, config=None, use_memory: bool = False):
        """Attach an existing BankingRAGPipeline or construct a new one from config."""
        if pipeline_instance is not None:
            self.pipeline = pipeline_instance
        else:
            from agent_banking.pipeline import BankingRAGPipeline
            self.pipeline = BankingRAGPipeline(config=config, use_memory=use_memory)

    def _source_chunks(self, source, scope):
        """Resolve a unique source label or code and return its chunks ordered by linked-list pointers."""
        store = getattr(self.pipeline, "vector_store", None)
        if isinstance(store, QdrantBankingStore):
            grouped = store.source_groups(scope)
        else:
            grouped = None
        corpus = getattr(store, "_bm25_corpus", [])
        source = source.replace("\\", "/").casefold()
        path_requested = "/" in source
        entries = grouped
        if entries is None:
            entries = {}
            for chunk in corpus:
                name = chunk.get("source", "")
                if name and (not scope or scope in chunk.get("business_metadata", {}).get("publication_scopes", [])):
                    entries.setdefault(name, []).append(chunk)
        matches = []
        for raw_name, chunks in sorted(entries.items()):
            name = raw_name.replace("\\", "/").casefold()
            basename = name.rsplit("/", 1)[-1]
            if path_requested:
                ok = name == source or name.endswith("/" + source)
            else:
                ok = name == source or basename == source or _source_stem(basename) == source
            if ok:
                matches.extend(chunks)

        min_key_len = int(_SOURCE_CFG["min_key_length"])
        min_non_digit_len = int(_SOURCE_CFG["min_non_digit_key_length"])
        if not matches and not path_requested:
            src_key = search_key(_source_stem(source))
            if src_key:
                labels = {name: search_key(_source_stem(name)) for name in entries}
                matched_names = [n for n, lbl in labels.items() if lbl == src_key or lbl.startswith(src_key + " ")]
                source_code = _parse_source_code(src_key)
                if not matched_names and source_code is not None:
                    matched_names = [n for n, lbl in labels.items() if _parse_source_code(lbl) == source_code]
                if not matched_names and len(src_key) >= min_key_len and (any(c.isdigit() for c in src_key) or len(src_key) >= min_non_digit_len):
                    matched_names = [n for n, lbl in labels.items() if f" {src_key} " in f" {lbl} "]
                    terms = set(src_key.split())
                    if not matched_names and len(terms) >= 3:
                        matched_names = [n for n, lbl in labels.items() if terms <= set(lbl.split())]
                matches = [ch for n in matched_names for ch in entries[n]]

        matched_sources = {chunk["source"] for chunk in matches}
        if len(matched_sources) > 1:
            raise AmbiguousSource(matched_sources)
        by_id = {chunk["chunk_id"]: chunk for chunk in matches}
        ordered, seen = [], set()
        for start in [ch for ch in matches if ch.get("prev_chunk_id") not in by_id] + matches:
            ch = start
            while ch and ch["chunk_id"] not in seen:
                ordered.append(ch)
                seen.add(ch["chunk_id"])
                ch = by_id.get(ch.get("next_chunk_id"))
        return ordered

    def _ordered_passages_for(self, source: str, scope: str, policy, all_labels):
        """Return policy-allowed ordered chunks for source along with their payload-key positions."""
        passages = self._source_chunks(source, scope)
        if policy.enabled:
            passages = [p for p in passages if policy.allows(p, all_labels)]
        return passages, {payload_index_key(p): i for i, p in enumerate(passages)}

    def _resolve_source_scope(self, source: str, scope: str, policy, search_query: str, offset, page, reading: bool):
        """Resolve source filters, ambiguity candidates, policy labels, and reading mode state."""
        filters = {}
        if scope:
            filters["business_metadata.publication_scopes"] = scope
        source_chunks, source_status, source_candidates = [], "", []
        if source:
            try:
                source_chunks = self._source_chunks(source, scope)
            except AmbiguousSource as error:
                eligible = {name for name, _ in policy.labels} & set(error.sources)
                families = {
                    ch.get("business_metadata", {}).get("policy_revision", {}).get("policy_id")
                    for ch in policy.corpus if ch["source"] in error.sources
                }
                if len(eligible) == 1 and len(families) == 1 and None not in families:
                    source_chunks = self._source_chunks(next(iter(eligible)), scope)
                else:
                    source_status = "source_ambiguous"
                    terms = set(search_key(search_query).split()) - _PIN_STOPWORDS
                    source_candidates = sorted(
                        error.sources,
                        key=lambda n: (-len(terms.intersection(search_key(_source_stem(n)).split())), n not in eligible, n),
                    )[:8]
            if not source_chunks and not source_status:
                folder = source.strip().replace("\\", "/").rstrip("/").casefold()
                if folder:
                    corpus = getattr(getattr(self.pipeline, "vector_store", None), "_bm25_corpus", ())
                    source_chunks = [
                        ch for ch in corpus
                        if str(ch.get("source", "")).replace("\\", "/").casefold().startswith(folder + "/")
                        and (not scope or scope in ch.get("business_metadata", {}).get("publication_scopes", ()))
                    ]
                    if source_chunks and offset == 0 and page is None:
                        offset, reading = None, False
                    elif source_chunks and reading:
                        source_status = "source_ambiguous"
                        source_candidates = sorted({ch["source"] for ch in source_chunks})[:8]
                        source_chunks = []
            if source_chunks:
                names = sorted({ch["source"] for ch in source_chunks})
                if len(names) == 1:
                    filters["source"] = names[0]
                else:
                    filters["source"] = names
            elif not source_status:
                source_status = "source_not_found"

        labels = policy.labels
        if source and source_chunks and policy.enabled:
            if len({ch["source"] for ch in source_chunks}) == 1:
                labels = policy.with_sources(source_chunks)
            source_chunks = [ch for ch in source_chunks if policy.allows(ch, labels)]
            selected_names = {ch["source"] for ch in source_chunks}
            labels = {ed: st for ed, st in labels.items() if ed[0] in selected_names}
        filters = policy.search_filters(filters, labels, policy.corpus)
        return filters, labels, source_chunks, source_status, source_candidates, offset, reading

    def _apply_llm_query_plan(self, clean_query: str, parsed_q, llm_plan: dict) -> None:
        """Augment parsed_q's expanded query and BM25 keywords with LLM-planned rewrites and terms."""
        rewritten = str(llm_plan.get("rewritten_query") or "").strip()
        sem_terms = [str(t).strip() for t in (llm_plan.get("semantic_terms") or ()) if str(t).strip()]
        exp_base = str(getattr(parsed_q, "expanded_query", "") or clean_query)
        extra_dense = []
        if rewritten and rewritten.casefold() not in exp_base.casefold():
            extra_dense.append(rewritten)
        if sem_terms:
            extra_dense.append(" ".join(sem_terms))
        if extra_dense:
            parsed_q.expanded_query = (exp_base + " " + " ".join(extra_dense)).strip()
        parsed_q.intent, parsed_q.sub_intent, parsed_q.domain, parsed_q.suggested_filters = "general", "", "", {}
        bm25_add = []
        if rewritten:
            bm25_add.append(rewritten)
        if sem_terms:
            bm25_add.append(" ".join(sem_terms))
        if bm25_add:
            extra_kws = self.pipeline.parse_query(" ".join(bm25_add)).keywords
            cur_kws = list(getattr(parsed_q, "keywords", []) or [])
            for ek in extra_kws:
                if ek not in cur_kws:
                    cur_kws.append(ek)
            parsed_q.keywords = cur_kws
            existing_kw_str = str(getattr(parsed_q, "keywords_str", "") or "").strip()
            add_tokens = [ek for ek in extra_kws if f" {ek} " not in f" {existing_kw_str} "]
            if add_tokens:
                parsed_q.keywords_str = (existing_kw_str + " " + " ".join(add_tokens)).strip()

    @staticmethod
    def _ensure_decomposed_coverage(reranked: list, candidates: list, decomposed_batches: list, top_k: int) -> None:
        """Ensure each decomposed sub-query batch contributes at least one entry in reranked results."""
        def _cand_ident(item):
            """Return the (source, payload_index_key) identity tuple for a candidate item."""
            raw = _unwrap_chunk(item)
            if isinstance(raw, dict):
                return (str(raw.get("source") or ""), payload_index_key(raw))
            return None

        cand_by_ident = {}
        for item in candidates:
            cid = _cand_ident(item)
            if cid is not None and cid not in cand_by_ident:
                cand_by_ident[cid] = item
        reranked_ids = {cid for it in reranked if (cid := _cand_ident(it)) is not None}
        batch_id_sets = [{cid for it in batch if (cid := _cand_ident(it)) is not None} for batch in decomposed_batches]

        for b_idx in (0, 1):
            if any(rid in batch_id_sets[b_idx] for rid in reranked_ids):
                continue
            pick_item = None
            for b_item in decomposed_batches[b_idx]:
                bid = _cand_ident(b_item)
                if bid is None or bid in reranked_ids:
                    continue
                cand_entry = cand_by_ident.get(bid, b_item)
                if _relevant_result(cand_entry):
                    pick_item = dict(cand_entry)
                    break
            if pick_item is None:
                for b_item in decomposed_batches[b_idx]:
                    bid = _cand_ident(b_item)
                    if bid is not None and bid not in reranked_ids:
                        pick_item = dict(cand_by_ident.get(bid, b_item))
                        break
            if pick_item is not None:
                pick_id = _cand_ident(pick_item)
                if len(reranked) < top_k:
                    reranked.append(pick_item)
                else:
                    other_ids = batch_id_sets[1 - b_idx]
                    other_count = sum(1 for item in reranked if _cand_ident(item) in other_ids)
                    replace_pos = len(reranked) - 1
                    for pos in range(len(reranked) - 1, -1, -1):
                        if _cand_ident(reranked[pos]) not in other_ids or other_count > 1:
                            replace_pos = pos
                            break
                    removed_id = _cand_ident(reranked[replace_pos])
                    if removed_id is not None:
                        reranked_ids.discard(removed_id)
                    reranked[replace_pos] = pick_item
                if pick_id is not None:
                    reranked_ids.add(pick_id)

    def _expand_neighbors_and_tables(
        self, ranked, related, ordered, seen, procedure, top_k, related_limit, contact, query_key, policy, all_labels, scope
    ):
        """Populate related chunks with app-guide headers, linked table slices, section neighbors, and VAT notes."""
        if related_limit and contact and ranked:
            anchor = ranked[0]
            name = anchor.get("source")
            if name in ordered and _app_guide(anchor):
                passages, positions = ordered[name]
                if payload_index_key(anchor) in positions:
                    for header in passages[:int(_RAG_CFG["guide_header_scan_limit"])]:
                        if _guide_header(header) and _scopes_compatible(anchor, header):
                            identity = (name, payload_index_key(header))
                            if identity not in seen:
                                related.append({"chunk": header, "context_for": anchor["chunk_id"], "document_contact": True})
                                seen.add(identity)
                            break

        if top_k >= 3 and not procedure and related_limit > 2:
            neighbor_cap = related_limit - 2
        else:
            neighbor_cap = related_limit
        deferred_neighbors = []

        def _add_or_defer(chunk_obj: dict, anchor_id: str) -> None:
            """Append a neighbor chunk while under neighbor_cap, or defer it for backfill."""
            ident = (chunk_obj.get("source"), payload_index_key(chunk_obj))
            if ident in seen:
                return
            if len(related) < neighbor_cap:
                related.append({"chunk": chunk_obj, "context_for": anchor_id})
                seen.add(ident)
            else:
                deferred_neighbors.append((ident, chunk_obj, anchor_id))

        for anchor in ranked[:int(_RAG_CFG["neighbor_anchor_limit"])]:
            if anchor.get("source") not in ordered:
                continue
            is_table = anchor.get("chunk_type") == "table" or bool(anchor.get("table_data"))
            passages, positions = ordered[anchor["source"]]
            pos = positions.get(payload_index_key(anchor))

            if not (procedure or is_table) and pos is not None:
                for delta in (-1, 1):
                    nb_idx = pos + delta
                    if not 0 <= nb_idx < len(passages):
                        continue
                    nb = passages[nb_idx]
                    if delta == -1:
                        linked = _chunks_linked(nb, anchor)
                    else:
                        linked = _chunks_linked(anchor, nb)
                    if linked and _scopes_compatible(anchor, nb) and (nb.get("chunk_type") == "table" or bool(nb.get("table_data"))):
                        _add_or_defer(nb, anchor["chunk_id"])
                        nb_tid = _table_id_of(nb)
                        cont_idx = nb_idx + delta
                        if nb_tid and 0 <= cont_idx < len(passages):
                            cont_ch = passages[cont_idx]
                            if delta == 1:
                                cont_linked = _chunks_linked(nb, cont_ch)
                            else:
                                cont_linked = _chunks_linked(cont_ch, nb)
                            if cont_linked and _table_id_of(cont_ch) == nb_tid:
                                _add_or_defer(cont_ch, anchor["chunk_id"])
                continue

            anchor_tid = _table_id_of(anchor)
            is_excel_tbl = bool((anchor.get("business_metadata") or {}).get("excel_table_id"))
            if is_table and not is_excel_tbl and anchor_tid and pos is not None:
                added_slices = 0
                for direction in (1, -1):
                    prev_ch = anchor
                    for hop in range(1, 3):
                        s_idx = pos + direction * hop
                        if not 0 <= s_idx < len(passages):
                            break
                        cand_ch = passages[s_idx]
                        if direction == 1:
                            linked = _chunks_linked(prev_ch, cand_ch)
                        else:
                            linked = _chunks_linked(cand_ch, prev_ch)
                        if not linked or not _scopes_compatible(anchor, cand_ch) or _table_id_of(cand_ch) != anchor_tid:
                            break
                        prev_ch = cand_ch
                        _add_or_defer(cand_ch, anchor["chunk_id"])
                        added_slices += 1
                        if added_slices >= 2:
                            break
                    if added_slices >= 2:
                        break

            for _, _, chunk in _source_neighbors(anchor, passages, positions, procedure):
                _add_or_defer(chunk, anchor["chunk_id"])
                if len(related) >= related_limit and not (top_k >= 3 and not procedure):
                    break

        if top_k >= 3 and len(related) < related_limit:
            _pin_intra_document_targets(ranked, ordered, seen, query_key.strip(), related, related_limit)
        for ident, chunk, anchor_id in deferred_neighbors:
            if len(related) >= related_limit:
                break
            if ident not in seen:
                related.append({"chunk": chunk, "context_for": anchor_id})
                seen.add(ident)
        if top_k >= 3 and any(cue in query_key for cue in (" phi ", " thue ", " vat ", " gtgt ", " bao nhieu ", " tinh phi ")):
            self._attach_vat_note(ranked, related, ordered, seen, policy, all_labels, scope)

    def _attach_vat_note(self, ranked, related, ordered, seen, policy, all_labels, scope) -> None:
        """Attach the fee-schedule VAT note chunk when fee results lack an explicit GTGT/10% mention."""
        all_chunks = [*ranked, *(_unwrap_chunk(it) for it in related)]
        for ch in all_chunks:
            if isinstance(ch, dict) and ("gtgt" in search_key(str(ch.get("content") or "")) or "10%" in str(ch.get("content") or "")):
                return
        bp_sources = []
        for ch in all_chunks:
            if isinstance(ch, dict):
                ex_src = str(ch.get("source") or "")
                if ex_src and ex_src not in bp_sources and search_key(_source_stem(ex_src)).startswith("bp "):
                    bp_sources.append(ex_src)
        for bp_src in bp_sources:
            if bp_src not in ordered:
                ordered[bp_src] = self._ordered_passages_for(bp_src, scope, policy, all_labels)
            for note_ch in ordered[bp_src][0]:
                if _chunk_excel_sheet_key(note_ch) != "luu y su dung bieu phi":
                    continue
                note_txt = str(note_ch.get("content") or "")
                if "gtgt" in search_key(note_txt) or "10%" in note_txt:
                    ident = (note_ch.get("source"), payload_index_key(note_ch))
                    if ident not in seen:
                        related.append({"chunk": note_ch})
                        seen.add(ident)
                        return

    def _format_docs_and_citations(self, reranked, related, ordered, graph_annotations, policy, all_labels, score_precision):
        """Normalize primary and related chunk items into output document dicts, source set, and citations."""
        default_source = TOOL_TEMPLATES["rag_default_source_label"]
        docs, sources, citations = [], set(), []
        for idx, item in enumerate([*reranked, *related]):
            if isinstance(item, dict):
                raw_chunk = item.get("chunk", item)
                score = float(item.get("relevance_score", item.get("rerank_score", item.get("score", 0.0))))
                rerank_score = float(item.get("rerank_score", score))
                rerank_rank = item.get("rerank_rank", idx + 1)
                rrf_score = float(item.get("rrf_score", 0.0))
            else:
                raw_chunk, score, rerank_score, rerank_rank, rrf_score = item, 0.0, 0.0, idx + 1, 0.0

            if not isinstance(raw_chunk, dict):
                chunk_id, parent_id, source, chunk_type, breadcrumb, section_title = f"chunk_{idx}", "", default_source, "text", "", ""
                content, parent_content, business_metadata, prev_chunk_id, next_chunk_id, table_data, images = str(raw_chunk), "", {}, "", "", None, []
            else:
                chunk_id = str(raw_chunk.get("chunk_id") or f"chunk_{idx}")
                parent_id = str(raw_chunk.get("parent_id") or "")
                source = str(raw_chunk.get("source") or default_source)
                chunk_type = str(raw_chunk.get("chunk_type") or "text")
                breadcrumb = str(raw_chunk.get("breadcrumb") or "")
                section_title = str(raw_chunk.get("section_title") or "")
                content = str(raw_chunk.get("content") or "")
                parent_content = str(raw_chunk.get("parent_content") or "")
                if isinstance(raw_chunk.get("business_metadata"), dict):
                    business_metadata = policy.annotate(raw_chunk, all_labels)
                else:
                    business_metadata = {}
                prev_chunk_id = str(raw_chunk.get("prev_chunk_id") or "")
                next_chunk_id = str(raw_chunk.get("next_chunk_id") or "")
                table_data = raw_chunk.get("table_data")
                raw_images = raw_chunk.get("images")
                if isinstance(raw_images, list):
                    images = raw_images
                else:
                    images = []

            doc_name = str(business_metadata.get("document_name") or source or "")
            if source:
                sources.add(source)
            if isinstance(raw_chunk, dict):
                graph_link = graph_annotations.get((source, payload_index_key(raw_chunk)))
            else:
                graph_link = None
            if graph_link:
                business_metadata = {**business_metadata, "graph_link": graph_link}

            excel_citation = business_metadata.get("citation", {})
            excel_location = {}
            if isinstance(excel_citation, dict) and excel_citation.get("sheet_name"):
                excel_location = {"sheet_name": excel_citation["sheet_name"], "cell_ranges": excel_citation.get("cell_ranges", [])}
                ranges = ", ".join(excel_location["cell_ranges"])
                if ranges:
                    label = f"{excel_location['sheet_name']}!{ranges}"
                else:
                    label = excel_location["sheet_name"]
                cite_label = f"[{doc_name} · {label}]"
            elif breadcrumb:
                cite_label = f"[{breadcrumb}]"
            elif section_title:
                cite_label = f"[{section_title}]"
            else:
                cite_label = f"[{source}]"

            citation = {
                "index": idx + 1, "label": cite_label, "source": source, "document_name": doc_name,
                "breadcrumb": breadcrumb, "section_title": section_title, "chunk_id": chunk_id,
                "chunk_type": chunk_type, "relevance_score": round(score, score_precision), **excel_location,
            }
            if isinstance(raw_chunk, dict) and (cited_pages := _extract_item_pages(raw_chunk)):
                citation["page_numbers"] = cited_pages
            if "temporal" in business_metadata:
                citation["temporal"] = business_metadata["temporal"]
            if graph_link:
                citation["graph_link"] = graph_link
            citations.append(citation)

            doc_entry = {
                "rank": idx + 1, "chunk_id": chunk_id, "parent_id": parent_id, "source": source,
                "chunk_type": chunk_type, "breadcrumb": breadcrumb, "section_title": section_title,
                "content": content, "parent_content": parent_content, "business_metadata": business_metadata,
                "prev_chunk_id": prev_chunk_id, "next_chunk_id": next_chunk_id, "table_data": table_data,
                "images": images, "relevance_score": score, "rerank_score": rerank_score,
                "rerank_rank": rerank_rank, "rrf_score": rrf_score,
            }
            if source in ordered and isinstance(raw_chunk, dict):
                pos = ordered[source][1].get(payload_index_key(raw_chunk))
                if pos is not None:
                    doc_entry["source_offset"] = pos
            if isinstance(item, dict):
                if item.get("context_for"):
                    doc_entry["context_for"] = item["context_for"]
                if item.get("document_contact"):
                    doc_entry["document_contact"] = True
            docs.append(doc_entry)
        return docs, sources, citations

    def execute(
        self, query: str, top_k: int | None = None, exact: str = "", candidate_k: int | None = None,
        source: str = "", offset: int | None = None, excel: dict | None = None,
        page: int | None = None, as_of: str | None = None, expand_graph: bool = True,
        *, include_candidates: bool = False,
    ) -> dict:
        """Execute banking knowledge retrieval via Hybrid Retrieval & Reranker."""
        if top_k is None:
            top_k = int(_RAG_CFG["default_top_k"])
        start_t = time.perf_counter()
        clean_query = query.strip()
        vector_store_ref = getattr(self.pipeline, "vector_store", None)
        if isinstance(vector_store_ref, QdrantBankingStore):
            vector_store_ref.refresh_if_changed()

        if excel is not None:
            excel_date = excel.get("as_of")
            if as_of is not None and excel_date is not None and as_of != excel_date:
                return {"status": "excel_conflicting_dates", "documents": [], "sources": [], "citations": [], "latency_ms": (time.perf_counter() - start_t) * 1000}
            if not excel_date:
                try:
                    req_date, _ = policy_query_date(clean_query, as_of)
                except ValueError as error:
                    return {"status": str(error), "documents": [], "sources": [], "citations": [], "latency_ms": (time.perf_counter() - start_t) * 1000}
                if req_date is not None:
                    excel = {**excel, "as_of": req_date.isoformat()}
            scope = getattr(self.pipeline.config, "KNOWLEDGE_PUBLICATION_SCOPE", "")
            corpus = getattr(self.pipeline.vector_store, "_bm25_corpus", ())
            result = lookup_excel_rows(corpus, excel, scope=scope, source=source, limit=top_k, offset=offset or 0)
            result["latency_ms"] = (time.perf_counter() - start_t) * 1000
            return result

        if not clean_query:
            return {"status": "empty_query", "documents": [], "sources": [], "citations": [], "latency_ms": 0.0}
        if page is not None and (not source or type(page) is not int or page < 1):
            raise ValueError("Reading a page requires a source and a positive page number")
        reading = offset is not None or page is not None
        if offset is not None and (not source or type(offset) is not int or offset < 0):
            raise ValueError("Reading a document requires source and a nonnegative offset")
        try:
            requested_date, today = policy_query_date(clean_query, as_of)
        except ValueError as error:
            if not reading or as_of is not None:
                status = str(error)
                return {"status": status, "documents": [], "sources": [], "citations": [], "latency_ms": (time.perf_counter() - start_t) * 1000, "retrieval_quality": {"temporal": {"status": status}}}
            requested_date, today = policy_query_date("")

        search_text = clean_query
        exact = exact.strip()
        if exact and not search_key(exact):
            raise ValueError("Exact search requires a product name or service code")
        if exact and search_key(exact) not in search_key(clean_query):
            search_text += " " + exact

        with trace_span("query_parser", run_type="parser", raw_query=search_text) as qp_span:
            parsed_q = self.pipeline.parse_query(search_text)
            search_query = parsed_q.normalized_query
            qp_span.update(
                normalized_query=search_query,
                keywords=list(getattr(parsed_q, "keywords", []) or []),
                legal_references=list(getattr(parsed_q, "legal_references", []) or []),
                detected_acronyms=list(getattr(parsed_q, "detected_acronyms", []) or []),
                financial_amounts=list(getattr(parsed_q, "financial_amounts", []) or []),
                banks_mentioned=list(getattr(parsed_q, "banks_mentioned", []) or []),
                parsed_intent=str(getattr(parsed_q, "intent", "") or ""),
                parsed_sub_intent=str(getattr(parsed_q, "sub_intent", "") or ""),
                parsed_domain=str(getattr(parsed_q, "domain", "") or ""),
                expanded_query=str(getattr(parsed_q, "expanded_query", "") or ""),
                suggested_filters=dict(getattr(parsed_q, "suggested_filters", {}) or {}),
                exact_filter=exact, source_filter=source,
            )

        candidate_count = candidate_k or self.pipeline.config.HYBRID_CANDIDATE_K
        top_candidates = max(candidate_count, top_k)
        if exact:
            candidate_count = max(int(_RAG_CFG["exact_candidate_min_k"]), candidate_count)
            top_candidates = candidate_count

        scope = getattr(self.pipeline.config, "KNOWLEDGE_PUBLICATION_SCOPE", "")
        corpus = getattr(vector_store_ref, "_bm25_corpus", ())
        graph_path = getattr(self.pipeline.config, "KNOWLEDGE_GRAPH_PATH", None)
        storage = getattr(self.pipeline.config, "STORAGE_DIR", None)
        if graph_path is None and storage:
            graph_path = Path(storage) / GRAPH_FILENAME
        if isinstance(vector_store_ref, QdrantBankingStore):
            policy = vector_store_ref.policy_catalog(scope, requested_date, today, graph_path)
        else:
            policy = PolicyVersions(corpus, scope, requested_date, today, graph_path=graph_path)

        filters, labels, source_chunks, source_status, source_candidates, offset, reading = self._resolve_source_scope(
            source, scope, policy, search_query, offset, page, reading
        )
        single_file_source = bool(source) and len({ch.get("source") for ch in source_chunks}) == 1
        plan_fn = getattr(self.pipeline, "plan_query", None)
        llm_plan = None
        if not reading and not (source and (single_file_source or not source_chunks)) and callable(plan_fn):
            try:
                llm_plan = plan_fn(clean_query)
            except Exception:
                llm_plan = None
        if isinstance(llm_plan, dict) and llm_plan.get("method") == "llm_model":
            self._apply_llm_query_plan(clean_query, parsed_q, llm_plan)

        reading_chunks, start_offset = source_chunks, offset or 0
        if page is None and source_chunks and offset is not None:
            pages = _extract_query_pages(clean_query)
            if len(pages) == 1:
                page = int(pages.pop())
        if page is not None and source_chunks:
            reading_chunks = [ch for ch in source_chunks if page in _extract_item_pages(ch)]
            if not reading_chunks:
                source_status = "page_not_found"
        if reading and exact:
            reading_chunks = [ch for ch in reading_chunks if matches_exact(ch, exact)]

        allowed = {(ch["source"], payload_index_key(ch)) for ch in source_chunks}
        retriever, retrieval_errors, query_embeddings = self.pipeline.retriever, [], {}

        def _retrieve_with_weight(query_obj, eff_top, eff_cand, fdict, d_weight=None):
            """Run the hybrid retriever with policy filtering, optional dense weight, and error capture."""
            if policy.enabled and not labels:
                return []
            opts = {}
            if policy.enabled:
                opts["strict_filters"] = True
            if isinstance(retriever, HybridRetriever):
                opts.update(source_restricted=bool(source), prefer_query_filters=not source and not exact, query_embeddings=query_embeddings)
            if d_weight is not None:
                opts["dense_weight"] = d_weight
            try:
                items = retriever.retrieve(query=query_obj, top_k=eff_top, candidate_k=eff_cand, filter_dict=fdict, **opts)
            except RetrievalUnavailable as error:
                retrieval_errors.append(error)
                return []
            if policy.enabled:
                return [it for it in items if policy.allows(it.get("chunk", it), labels)]
            return items

        def search(query_obj):
            """Retrieve candidates using the LLM-planned dense weight and restrict to allowed source chunks."""
            d_w = None
            if isinstance(llm_plan, dict) and llm_plan.get("method") == "llm_model":
                d_w = llm_plan.get("dense_weight")
            items = _retrieve_with_weight(query_obj, top_candidates, candidate_count, filters, d_weight=d_w)
            if not source:
                return items
            return [
                it for it in items
                if (it.get("chunk", it).get("source"), payload_index_key(it.get("chunk", it))) in allowed
                and (not scope or scope in it.get("chunk", it).get("business_metadata", {}).get("publication_scopes", ()))
            ]

        with trace_span("top_k_hybrid_retrieval", run_type="retriever", query=search_query, top_k=top_candidates) as ret_span:
            decomposed_batches = []
            if reading:
                candidates = [{"chunk": ch} for ch in reading_chunks[start_offset:start_offset + top_k]]
            elif source and not source_chunks:
                candidates = []
            else:
                candidates = search(parsed_q)
                if not source and not exact:
                    has_llm_plan = isinstance(llm_plan, dict) and llm_plan.get("method") == "llm_model"
                    if has_llm_plan:
                        sub_queries = list(llm_plan.get("sub_queries") or ())
                    else:
                        sub_queries = decompose_subqueries(clean_query)
                    sub_batches = []
                    if sub_queries:
                        sub_k = min(24, candidate_count)
                        for sq in sub_queries:
                            sq_items = _retrieve_with_weight(self.pipeline.parse_query(sq), sub_k, sub_k, filters)
                            if sq_items:
                                sub_batches.append(sq_items)
                                decomposed_batches.append(sq_items)
                    track_domains = []
                    if has_llm_plan:
                        if llm_plan.get("needs_app_guide"):
                            track_domains.append(("ngan_hang_so", 12, 8, 0.35))
                        if llm_plan.get("needs_fee_schedule"):
                            track_domains.append(("bieu_phi_dich_vu", 10, 8, 0.35))
                        if llm_plan.get("needs_network_lookup"):
                            track_domains.append(("mang_luoi_hoat_dong", 10, 8, 0.35))
                    elif candidates and not any((it.get("chunk", it).get("business_metadata") or {}).get("domain") == "bieu_phi_dich_vu" for it in candidates[:8]):
                        q_pad = " " + search_key(clean_query) + " "
                        if any(c in q_pad for c in _FEE_DOMAIN_TRIGGER_CUES) and not any(c in q_pad for c in _APP_STEP_ONLY_CUES):
                            track_domains.append(("bieu_phi_dich_vu", 12, 10, 0.40))
                    for dom_name, dom_k, take_k, dom_weight in track_domains:
                        dom_items = _retrieve_with_weight(parsed_q, dom_k, dom_k, {**filters, "business_metadata.domain": dom_name})
                        if dom_items:
                            sub_batches.append((dom_items[:take_k], dom_weight))
                    if sub_batches:
                        candidates = _merge_subquery_candidates(candidates, sub_batches, top_candidates)
            relaxed = any(item.get("retrieval_meta", {}).get("fallback_unfiltered") for item in candidates)
            if exact:
                candidates = [it for it in candidates if matches_exact(it, exact)]
            source_fallback = bool((source_chunks or (exact and not source)) and not reading and not candidates)
            if source_fallback:
                terms = set(search_key(search_query).split()) - _PIN_STOPWORDS
                scored = []
                for ch in (source_chunks or policy.corpus):
                    if policy.allows(ch, labels) and (not exact or matches_exact(ch, exact)):
                        ov = len(terms.intersection(search_key(str(ch.get("section_title") or "") + " " + str(ch.get("content") or "")).split()))
                        if ov or exact:
                            scored.append((ov, ch))
                scored.sort(key=lambda pair: pair[0], reverse=True)
                candidates = [{"chunk": ch} for _, ch in scored[:top_candidates]]
            ret_span.update(
                candidate_count=len(candidates), candidate_k=candidate_count, filters=dict(filters), offset=offset, page=page,
                relaxed_filters=relaxed, source_fallback=source_fallback, candidates_preview=_summarize_rag_items(candidates, limit=15),
            )

        local_names = {ed[0] for ed in labels}
        all_labels = {ed: st for ed, st in policy.labels.items() if ed[0] not in local_names}
        all_labels.update(labels)
        table_paths_map = getattr(vector_store_ref, "_bm25_table_paths", None)
        table_notes_map = getattr(vector_store_ref, "_bm25_table_notes", None)
        if not reading and (table_paths_map or table_notes_map):
            candidates = _attach_table_hierarchy_view(candidates, table_paths_map, table_notes_map)

        rerank_query = parsed_q.normalized_query or clean_query
        with trace_span("top_k_cross_encoder_reranker", run_type="retriever", query=clean_query, rerank_query=rerank_query, input_count=len(candidates), top_k=top_k) as rr_span:
            if reading:
                reranked = candidates
            else:
                reranked = self.pipeline.reranker.rerank(query=rerank_query, candidates=candidates, top_k=top_k)
                if not exact:
                    reranked = [item for item in reranked if _relevant_result(item)]
                if not source and not exact and len(decomposed_batches) == 2 and top_k >= 3:
                    self._ensure_decomposed_coverage(reranked, candidates, decomposed_batches, top_k)
            rr_span.update(reranked_count=len(reranked), reranked_preview=_summarize_rag_items(reranked, limit=15))

        expansions, graph_annotations = [], {}
        if expand_graph and not reading and reranked:
            expansions = expand_links(graph_path, reranked, policy, all_labels, clean_query)
            if exact:
                expansions = [exp for exp in expansions if all(matches_exact(ch, exact) for ch in exp[:3])]
            for _, target, evidence, details in expansions:
                for raw in (target, evidence):
                    graph_annotations.setdefault((raw["source"], payload_index_key(raw)), details)

        primary_count, ordered, related = len(reranked), {}, []
        if page is not None and source_chunks and start_offset == 0:
            topic = " ".join(_strip_query_page_mentions(search_text).split())
            if len({w for w in search_key(topic).split() if w.isalpha()} - _PIN_STOPWORDS) >= 3:
                with trace_span("source_page_alternatives", run_type="retriever", page=page) as span:
                    parsed_topic = self.pipeline.parse_query(topic)
                    off_page = [
                        it for it in search(parsed_topic)
                        if (pgs := _extract_item_pages(_unwrap_chunk(it))) and page not in pgs and (not exact or matches_exact(it, exact))
                    ]
                    if off_page:
                        related = self.pipeline.reranker.rerank(query=parsed_topic.normalized_query, candidates=off_page, top_k=3)
                        positions = {payload_index_key(ch): i for i, ch in enumerate(source_chunks)}
                        included = {payload_index_key(_unwrap_chunk(it)) for it in related}
                        for it in list(related):
                            anchor = _unwrap_chunk(it)
                            if anchor.get("chunk_type") == "table" or anchor.get("table_data"):
                                continue
                            for _, _, nb in _source_neighbors(anchor, source_chunks, positions, procedure=False):
                                key = payload_index_key(nb)
                                if (nb.get("chunk_type") == "table" and key not in included
                                        and set(_extract_item_pages(anchor)).intersection(_extract_item_pages(nb))
                                        and (not exact or matches_exact(nb, exact))):
                                    related.append({"chunk": nb, "context_for": anchor["chunk_id"]})
                                    included.add(key)
                                    break
                    span.update(candidate_count=len(off_page), alternatives=_summarize_rag_items(related, limit=6))

        ranked = [ch for item in reranked if isinstance(item, dict) and isinstance((ch := item.get("chunk", item)), dict)]
        seen = {(ch.get("source"), payload_index_key(ch)) for ch in ranked}
        ranked_sources = {ch.get("source") for ch in ranked}
        graph_related = []
        for anchor, target, evidence, details in expansions:
            if not {anchor["source"], target["source"]} & ranked_sources:
                continue
            for raw in (target, evidence, anchor):
                identity = (raw["source"], payload_index_key(raw))
                if identity not in seen:
                    graph_related.append({"chunk": raw})
                    graph_annotations.setdefault(identity, details)
                    seen.add(identity)

        query_key = " " + search_key(clean_query) + " "
        procedure = is_procedure_query(clean_query)
        contact = any(phrase in query_key for phrase in tuple(_RAG_CFG["contact_phrases"]))
        for ch in [*ranked, *(_unwrap_chunk(it) for it in related)]:
            name = ch.get("source")
            if name and name not in ordered:
                ordered[name] = self._ordered_passages_for(name, scope, policy, all_labels)

        if not reading:
            if procedure and ranked and _app_guide(ranked[0]):
                related_limit = int(_RAG_CFG["app_procedure_related_limit"])
            else:
                related_limit = int(_RAG_CFG["related_limit"])
            if top_k >= 3 and related_limit > 1:
                fee_rows = _exact_excel_fee_evidence(candidates, query_key, policy, all_labels)
                explicit_row_q = " dong " in query_key or " hang " in query_key
                promoted = []
                for row in fee_rows:
                    if exact and not matches_exact(row, exact):
                        continue
                    row_ch = _unwrap_chunk(row)
                    if explicit_row_q and isinstance(row_ch, dict) and str(row_ch.get("content") or "").startswith(("Excel row location:", "Vị trí dòng Excel:")):
                        promoted.append({"chunk": row_ch, "relevance_score": 1.0, "rerank_score": 1.0, "rerank_method": "exact_excel_row"})
                    else:
                        related.append(row)
                    if isinstance(row_ch, dict):
                        seen.add((row_ch.get("source"), payload_index_key(row_ch)))
                if promoted:
                    prom_keys = {(it["chunk"].get("source"), payload_index_key(it["chunk"])) for it in promoted}
                    kept = [it for it in reranked if not (isinstance(ch := _unwrap_chunk(it), dict) and (ch.get("source"), payload_index_key(ch)) in prom_keys)]
                    reranked = (promoted + kept)[:top_k]
                    ranked = [ch for it in reranked if isinstance(it, dict) and isinstance((ch := it.get("chunk", it)), dict)]
            if top_k >= 3:
                _pin_explicit_doc_codes(query_key, candidates, ranked, related, seen, policy, all_labels, exact, reranked=reranked, top_k=top_k)
                primary_count = len(reranked)
                ranked = [ch for it in reranked if isinstance(it, dict) and isinstance((ch := it.get("chunk", it)), dict)]
                for pin_ch in ranked:
                    pin_src = pin_ch.get("source")
                    if pin_src and pin_src not in ordered:
                        ordered[pin_src] = self._ordered_passages_for(pin_src, scope, policy, all_labels)
            if top_k >= 3 and related_limit > 1 and any(cue in query_key for cue in (*_FEE_TABLE_CUES, *_SCHEDULE_TABLE_CUES)):
                _pin_intra_document_targets(ranked, ordered, seen, clean_query, related, len(related) + 2)
            reserved = []
            if top_k >= 3 and ranked:
                reserved = _reserve_query_targets(candidates, ranked, seen, clean_query)[:related_limit - len(related)]
                related_limit -= len(reserved)
            self._expand_neighbors_and_tables(ranked, related, ordered, seen, procedure, top_k, related_limit, contact, query_key, policy, all_labels, scope)
            related = graph_related + related + reserved

        for name, (passages, _) in ordered.items():
            src_paths, src_notes = compute_corpus_table_paths(passages)
            if src_paths or src_notes:
                reranked = _attach_table_hierarchy_view(reranked, src_paths, src_notes)
                related = _attach_table_hierarchy_view(related, src_paths, src_notes)
        if not reading and ranked and not exact:
            corpus_ref = getattr(getattr(self.pipeline, "vector_store", None), "_bm25_corpus", ())
            as_of_day = None
            if policy.dated:
                as_of_day = policy.day
            auto_sum = _maybe_auto_excel_summary(clean_query, ranked, ordered, corpus_ref, scope, as_of=as_of_day)
            if auto_sum is not None:
                related.insert(0, auto_sum)
        if exact:
            related = [item for item in related if matches_exact(item, exact)]

        score_precision = int(_RAG_CFG["score_precision"])
        docs, sources, citations = self._format_docs_and_citations(
            reranked, related, ordered, graph_annotations, policy, all_labels, score_precision
        )
        latency_ms = round((time.perf_counter() - start_t) * 1000.0, 2)
        inventory = [{"source": n, "chunks": len(ordered[n][0])} for n in sorted(ordered) if ordered[n][0]]
        if reading:
            if page is not None:
                method = "page_order"
            else:
                method = "source_order"
        elif reranked:
            method = reranked[0].get("rerank_method", "unknown")
        else:
            method = "none"

        reading_offset = None
        if reading:
            reading_offset = start_offset
        retrieval_quality = {
            "relaxed_filters": relaxed,
            "reranker": method,
            "exact_match_missing": bool(exact and not docs),
            "searched_candidates": len(candidates),
            "top_scores": [round(item["relevance_score"], score_precision) for item in docs[:primary_count]],
            "source_chunk_count": len(source_chunks),
            "next_offset": self._next_offset(reading_offset, top_k, len(reading_chunks)),
            "source_inventory": inventory,
        }
        if source_status:
            retrieval_quality["source_status"] = source_status
            retrieval_quality["source_candidates"] = source_candidates
        if retrieval_errors or any(item.get("retrieval_meta", {}).get("dense_degraded") for item in candidates):
            retrieval_quality["dense_degraded"] = True
        if page is not None:
            retrieval_quality["page"] = page
            retrieval_quality["page_chunk_count"] = len(reading_chunks)
            retrieval_quality["other_page_matches"] = len(related)
        temporal_statuses = sorted({d["business_metadata"]["temporal"]["status"] for d in docs if "temporal" in d["business_metadata"]})
        if policy.dated or temporal_statuses:
            retrieval_quality["temporal"] = {"as_of": policy.day, "statuses": temporal_statuses}
            if policy.reference_only and "effective" not in temporal_statuses:
                retrieval_quality["temporal"]["status"] = "unverified_as_of"
        if graph_related or any("graph_link" in c for c in citations[:primary_count]):
            retrieval_quality["graph_related_count"] = len(graph_related)
        excel_tables, seen_excel_ids = [], set()
        for doc_item in docs[:primary_count]:
            bm = doc_item.get("business_metadata")
            if isinstance(bm, dict):
                tbl_id = str(bm.get("excel_table_id") or "")
            else:
                tbl_id = ""
            if not tbl_id or tbl_id in seen_excel_ids:
                continue
            seen_excel_ids.add(tbl_id)
            td_item = doc_item.get("table_data")
            if isinstance(td_item, dict) and isinstance(td_item.get("excel"), dict):
                excel_blk = td_item.get("excel")
            else:
                excel_blk = {}
            sheet_item = str(excel_blk.get("sheet") or (bm.get("citation") or {}).get("sheet_name") or "")
            entry = {"source": doc_item.get("source", ""), "excel_table_id": tbl_id, "columns": excel_blk.get("columns") or {}}
            if sheet_item:
                entry["sheet_name"] = sheet_item
            excel_tables.append(entry)
        if excel_tables:
            retrieval_quality["excel_tables_available"] = excel_tables

        if docs:
            status = "success"
        elif retrieval_errors:
            status = "retrieval_unavailable"
        else:
            status = "no_results"
        result = {
            "status": status, "query": clean_query, "normalized_query": search_query,
            "total_found": primary_count, "documents": docs[:primary_count], "related_documents": docs[primary_count:],
            "sources": sorted(sources),
            "citations": citations[:primary_count] + [c for c in citations[primary_count:] if "graph_link" in c or str(c.get("chunk_id") or "").endswith(":summary")],
            "latency_ms": latency_ms, "retrieval_quality": retrieval_quality,
        }
        if include_candidates:
            result["candidate_documents"] = [_unwrap_chunk(it) for it in candidates]
        return result

    @staticmethod
    def _next_offset(offset, count, total):
        """Return the next pagination offset when more items remain, or None."""
        if offset is not None and offset + count < total:
            return offset + count
        return None
