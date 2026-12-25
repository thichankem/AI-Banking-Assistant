# -*- coding: utf-8 -*-
"""Exact Excel fee-schedule matching and automatic table aggregation helpers."""

from agent_banking.core.numeric_tokens import extract_canonical_numeric_tokens
from agent_banking.core.search_text import search_key
from agent_banking.tools.excel_rows import canonical_excel_text, lookup_excel_rows

_PIN_STOPWORDS = frozenset({
    "cua", "cho", "trong", "theo", "quy", "dinh", "ngan", "hang", "abank",
    "khach", "va", "hay", "hoac", "nhu", "the", "nao", "bao", "nhieu",
    "cac", "nhung", "mot", "duoc", "khong", "khi", "sau", "truoc", "tai",
    "ve", "tu", "den", "la", "gi", "co", "voi", "tren", "duoi", "nay", "do",
})
_FEE_TABLE_CUES = (
    " bieu phi ", " bang phi ", " muc phi ", " phi chuyen doi ",
    " phi thuong nien ", " phu luc ", " ma phi ",
)
_CORPORATE_FEE_QUERY_CUES = (
    " khdn ", " doanh nghiep ", " cong ty ", " to chuc ", " phap nhan ",
    " xuat khau ", " nhap khau ", " nho thu ", " thu tin dung ",
    " standby ", " bao lanh ", " chi ho luong ", " lc ", " l c ",
    " hop dong ngoai thuong ",
)
_ROMAN_HIERARCHY_TOKENS = frozenset({"i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xi", "xii"})
_FEE_GENERIC_WORDS = _PIN_STOPWORDS | {
    "phi", "muc", "giao", "dich", "thuc", "hien", "bieu", "bang", "tien", "lai", "suat",
    "ngan", "bao", "nhieu", "phan", "tram", "dong", "vnd",
}
_SERVICE_TARIFF_CUES = (
    " phi ", " rut tien ", " nop tien ", " chuyen khoan ", " chuyen tien ",
    " tiet kiem ", " ngoai te ", " sec ", " bao chi ", " xac nhan so du ",
    " cap lai so ", " phong toa ", " chuyen quyen ", " huy lenh ",
    " hoan tra ", " thanh toan ",
)
_FEE_QUALIFIERS = (
    "usd", "eur", "vnd", "ngoai te", "khac tinh", "cung tinh", "cung noi", "khac noi",
    "co ky han", "khong ky han", "24 7", "napas", "citad", "tai quay", "online",
    "cung chu", "khac chu", "uy quyen", "50", "5000", "menh gia", "mat so", "cap lai",
    "chuyen quyen", "phong toa", "cam co", "huy lenh", "tra soat",
)
_AGGREGATION_CUES = (
    " bao nhieu ", " tong cong ", " tong so ", " so luong ", " danh sach ",
    " liet ke ", " nhung tinh ", " tinh thanh ", " hien dien ", " toan quoc ",
    " phan bo ", " co may ", " may diem ", " gom nhung ",
)
_FEE_NAME_COL_CUES = (" khoan muc ", " dich vu ", " loai phi ", " ten phi ")


def _source_stem(value: str) -> str:
    """Return the casefolded basename of a document path without its known file extension."""
    name = str(value or "").replace("\\", "/").rsplit("/", 1)[-1].casefold()
    for extension in (".pdf", ".docx", ".xlsx"):
        if name.endswith(extension):
            return name.removesuffix(extension)
    return name


def is_corporate_fee_query(query_key: str) -> bool:
    """Return True if the normalized query targets corporate (KHDN) fee schedules."""
    return any(cue in query_key for cue in _CORPORATE_FEE_QUERY_CUES)


def chunk_excel_sheet_key(chunk: dict) -> str:
    """Extract and normalize the Excel sheet name from chunk citation or table metadata."""
    if not isinstance(chunk, dict):
        return ""
    meta = chunk.get("business_metadata")
    sheet_name = ""
    if isinstance(meta, dict) and isinstance(meta.get("citation"), dict):
        sheet_name = str(meta["citation"].get("sheet_name") or "").strip()
    if not sheet_name:
        td = chunk.get("table_data")
        if isinstance(td, dict) and isinstance(td.get("excel"), dict):
            sheet_name = str(td["excel"].get("sheet") or "").strip()
    if not sheet_name:
        return ""
    return search_key(sheet_name)


def excel_marker_depth(marker_raw: str) -> int | None:
    """Map an Excel hierarchy marker (Roman, numeric, dotted, letter, parenthesized) to depth."""
    marker = str(marker_raw or "").strip().lower().rstrip(".)")
    if not marker:
        return None
    if marker in _ROMAN_HIERARCHY_TOKENS:
        return 1
    if marker.isascii() and marker.isdecimal():
        return 2
    if "." in marker:
        parts = marker.split(".")
        if all(part.isascii() and part.isdecimal() for part in parts if part):
            return min(5, 1 + len(parts))
    if len(marker) == 1 and "a" <= marker <= "z":
        return 6
    stripped = marker_raw.strip()
    if stripped.startswith("(") and stripped.endswith(")") and len(stripped) <= 5:
        return 7
    return None


def _detect_fee_columns(columns: dict) -> tuple[list[str], list[str], str]:
    """Identify service-name columns, fee-price columns, and sequence-number column."""
    names = [
        col for col, title in columns.items()
        if any(cue in f" {search_key(title)} " for cue in _FEE_NAME_COL_CUES)
    ]
    prices = [
        col for col, title in columns.items()
        if col not in names
        and " phi " in f" {search_key(title)} "
        and " ma phi " not in f" {search_key(title)} "
    ]
    stt_col = ""
    for col_k, title_v in columns.items():
        if search_key(title_v) in ("stt", "so thu tu"):
            stt_col = col_k
            break
    return names, prices, stt_col


def _resolve_fee_candidate_tables(
    candidates: list, distinct_q_words: set[str], requested_codes: list[str], is_corp: bool, policy
) -> list[tuple[str, str, str]]:
    """Select up to 6 prioritized Excel fee sources and enumerate their tables."""
    inspected: list[str] = []
    if requested_codes:
        for src in policy.chunks_by_source:
            src_key = search_key(src) + " "
            if any(src_key.startswith(code) for code in requested_codes) and src not in inspected:
                inspected.append(src)
                if len(inspected) >= 6:
                    break
    if distinct_q_words and len(inspected) < 6:
        title_matched = []
        for src in policy.chunks_by_source:
            stem_key = search_key(_source_stem(src))
            if not stem_key.startswith("bp ") or src in inspected:
                continue
            ov = len(distinct_q_words.intersection(set(stem_key.split()) - _FEE_GENERIC_WORDS - {"bp"}))
            if ov > 0:
                title_matched.append((ov, src))
        title_matched.sort(key=lambda pair: (-pair[0], pair[1]))
        for _, src in title_matched:
            inspected.append(src)
            if len(inspected) >= 6:
                break
    for prefer_non_khdn in (True, False):
        if len(inspected) >= 6:
            break
        for item in candidates:
            seed = item.get("chunk", item)
            if not isinstance(seed, dict):
                continue
            source = seed.get("source")
            table_id = (seed.get("business_metadata") or {}).get("excel_table_id")
            if not source or not table_id or source in inspected:
                continue
            if prefer_non_khdn and not is_corp and chunk_excel_sheet_key(seed) == "bieu phi khdn":
                continue
            inspected.append(source)
            if len(inspected) >= 6:
                break

    candidate_tables = []
    seen_tables = set()
    for item in candidates:
        seed = item.get("chunk", item)
        if not isinstance(seed, dict):
            continue
        source = seed.get("source")
        table_id = (seed.get("business_metadata") or {}).get("excel_table_id")
        if source in inspected and table_id and (source, table_id) not in seen_tables:
            seen_tables.add((source, table_id))
            candidate_tables.append((source, table_id, chunk_excel_sheet_key(seed)))
    for source in inspected:
        for ch in policy.chunks_by_source.get(source, ()):
            tid = (ch.get("business_metadata") or {}).get("excel_table_id")
            if tid and (source, tid) not in seen_tables:
                seen_tables.add((source, tid))
                candidate_tables.append((source, tid, chunk_excel_sheet_key(ch)))

    def _table_sort_key(entry):
        """Prioritize corporate or personal fee sheets according to query scope."""
        sh_k = entry[2]
        if is_corp:
            if sh_k == "bieu phi khdn":
                return 0
            return 1
        if sh_k == "bieu phi khdn":
            return 2
        if sh_k == "luu y su dung bieu phi":
            return 3
        return 0

    candidate_tables.sort(key=_table_sort_key)
    return candidate_tables


def _build_sheet_col_map(candidate_tables: list[tuple[str, str, str]], policy, labels) -> dict:
    """Infer reusable fee name, price, and index column mappings for each (source, sheet)."""
    sheet_col_map = {}
    for s_src, s_tid, s_sh in candidate_tables:
        if not s_sh or (s_src, s_sh) in sheet_col_map:
            continue
        for ch in policy.chunks_by_source.get(s_src, ()):
            if ch.get("business_metadata", {}).get("excel_table_id") != s_tid or not policy.allows(ch, labels):
                continue
            cols_s = ((ch.get("table_data") or {}).get("excel") or {}).get("columns", {})
            c_names, c_prices, c_stt = _detect_fee_columns(cols_s)
            if c_names and c_prices:
                sheet_col_map[(s_src, s_sh)] = (c_names, c_prices, c_stt, dict(cols_s))
                break
    return sheet_col_map


def _resolve_row_columns(columns: dict, source: str, sheet_key: str, tbl_sheet_key: str, sheet_col_map: dict):
    """Resolve fee row columns, inheriting sheet headers or BP column defaults when missing."""
    names, prices, stt_col = _detect_fee_columns(columns)
    inherited_headers = False
    col_titles = dict(columns)
    if not names or not prices:
        inherited_headers = True
        inh = sheet_col_map.get((source, sheet_key or tbl_sheet_key))
        if inh is not None:
            inh_names, inh_prices, inh_stt, inh_titles = inh
            if not names:
                names = [c for c in inh_names if c in columns]
            if not prices:
                prices = [c for c in inh_prices if c in columns and c not in names]
            if not stt_col and inh_stt in columns:
                stt_col = inh_stt
            for col_k in columns:
                if col_k in inh_titles:
                    col_titles[col_k] = inh_titles[col_k]
        if (not names or not prices) and search_key(_source_stem(source)).startswith("bp "):
            if not names and "B" in columns:
                names = ["B"]
            if not prices:
                prices = [c for c in ("C", "D", "E", "F") if c in columns and c not in names]
            if not stt_col and "A" in columns:
                stt_col = "A"
    return names, prices, stt_col, inherited_headers, col_titles


def _row_is_priced(values: dict, prices: list[str], row_match: int) -> bool:
    """Return True if any fee column contains a numeric, free, or tariff-note value."""
    for col in prices:
        cell = values.get(col)
        if not cell:
            continue
        cell_txt = cell.get("text", "")
        if (cell.get("type") in {"currency", "number", "percent"}
                or search_key(cell_txt).startswith(("mien phi", "thu theo"))
                or extract_canonical_numeric_tokens(cell_txt, max_tokens=1)
                or (row_match and any(ch.isdigit() for ch in cell_txt))):
            return True
    return False


def _materialize_fee_row(
    chunks: list, source: str, table_id: str, column: str, value: str,
    matched_row_id: int, matched_sec_path: str, matched_col_titles: dict, policy,
) -> dict | None:
    """Build a retrieved document dict for one matched Excel fee row with location metadata."""
    spec = {"table_id": table_id, "filters": [{"column": column, "op": "eq", "value": value}]}
    if policy.dated:
        spec["as_of"] = policy.day
    result = lookup_excel_rows(chunks, spec, scope=policy.scope, source=source, limit=25)
    picked = None
    row_suffix = f":row:{matched_row_id}"
    res_status = result.get("status")
    if res_status == "success":
        docs = result.get("documents") or []
        for doc_cand in docs:
            if str(doc_cand.get("chunk_id") or "").endswith(row_suffix):
                picked = doc_cand
                break
        if picked is None and docs and result.get("excel_match_count") == 1:
            picked = docs[0]
    if picked is None and res_status in ("success", "excel_unit_ambiguous"):
        for ch_item in chunks:
            td_item = (ch_item.get("table_data") or {}).get("excel") or {}
            for row_item in td_item.get("rows", ()):
                if row_item["row"] != matched_row_id:
                    continue
                cols_item = td_item.get("columns", {})
                display = [
                    f"{cols_item.get(ck, ck)}: {cell.get('text')}"
                    for ck, cell in row_item["values"].items() if cell.get("text")
                ]
                sh_item = str(td_item.get("sheet") or (ch_item.get("business_metadata") or {}).get("citation", {}).get("sheet_name") or "")
                areas = [row_item["range"]]
                for cell in row_item["values"].values():
                    if cell.get("origin") and cell["origin"] not in areas:
                        areas.append(cell["origin"])
                meta_item = dict(ch_item.get("business_metadata") or {})
                meta_item["citation"] = {**meta_item.get("citation", {}), "sheet_name": sh_item, "cell_ranges": areas}
                picked = {
                    "chunk_id": f"{ch_item['chunk_id']}{row_suffix}", "source_chunk_id": ch_item["chunk_id"],
                    "source": ch_item["source"], "chunk_type": "table", "content": "\n".join(display),
                    "section_title": ch_item.get("section_title", ""), "breadcrumb": ch_item.get("breadcrumb", ""),
                    "business_metadata": meta_item,
                }
                break
            if picked is not None:
                break
    if picked is None:
        return None

    cit_meta = (picked.get("business_metadata") or {}).get("citation") or {}
    sh_label = str(cit_meta.get("sheet_name") or "").strip()
    ranges_list = cit_meta.get("cell_ranges") or []
    range_label = f"row {matched_row_id}"
    if ranges_list:
        range_label = str(ranges_list[0])
    loc_prefix = f"Excel row location: sheet '{sh_label}', row {matched_row_id} ({range_label})"
    matched_row_dict, raw_cols = None, {}
    for ch_item in chunks:
        td_item = (ch_item.get("table_data") or {}).get("excel") or {}
        for row_item in td_item.get("rows", ()):
            if row_item["row"] == matched_row_id:
                matched_row_dict = row_item
                raw_cols = td_item.get("columns", {})
                break
        if matched_row_dict is not None:
            break
    if matched_row_dict is not None and matched_col_titles and matched_col_titles != raw_cols:
        rebuilt = [loc_prefix]
        if matched_sec_path:
            rebuilt.append(f"Section group: {matched_sec_path}")
        for ck, cell in matched_row_dict["values"].items():
            if cell.get("text"):
                rebuilt.append(f"{matched_col_titles.get(ck, ck)}: {cell['text']}")
        return {**picked, "content": "\n".join(rebuilt)}
    cur_content = str(picked.get("content") or "")
    if not cur_content.startswith(("Excel row location:", "Vị trí dòng Excel:")):
        if matched_sec_path:
            return {**picked, "content": loc_prefix + "\nSection group: " + matched_sec_path + "\n" + cur_content}
        return {**picked, "content": loc_prefix + "\n" + cur_content}
    return picked


def exact_excel_fee_evidence(candidates, query_key, policy, labels):
    """Resolve service phrases, hierarchical Excel sections, sheet names, and row numbers."""
    has_fee_trigger = " phi " in query_key and any(
        cue in query_key for cue in (*_FEE_TABLE_CUES, " bao nhieu ", " mien phi ", " tinh phi ", " mat phi ", " chiu phi ", " so sanh ")
    )
    has_bp_table_cand = False
    for item in candidates[:12]:
        seed = item.get("chunk", item)
        if isinstance(seed, dict) and (seed.get("business_metadata") or {}).get("excel_table_id"):
            if search_key(_source_stem(str(seed.get("source") or ""))).startswith("bp "):
                has_bp_table_cand = True
                break
    if not has_fee_trigger and not (
        has_bp_table_cand and (" dong " in query_key or " hang " in query_key or any(cue in query_key for cue in _SERVICE_TARIFF_CUES))
    ):
        return []

    fee_query = query_key.replace(" chuyen khoan ", " chuyen tien ").replace(
        " chuyen tien lien ngan hang nhanh ", " chuyen tien nhanh lien ngan hang "
    )
    if " citad " in fee_query:
        fee_query += "kenh thanh toan dien tu lien ngan hang "
    operations = {op for op in ("mo tai khoan", "dong tai khoan", "chuyen tien", "nop tien", "rut tien", "tra no") if f" {op} " in fee_query}
    words = fee_query.split()
    requested_rows = set()
    requested_codes = []
    for idx, tok in enumerate(words):
        if tok in ("dong", "hang") and idx + 1 < len(words) and words[idx + 1].isdecimal():
            requested_rows.add(int(words[idx + 1]))
        if tok in ("bp", "ml", "gd") and idx + 1 < len(words) and words[idx + 1].isascii() and words[idx + 1].isdecimal():
            code_num = words[idx + 1]
            if len(code_num) == 1:
                code_num = "0" + code_num
            requested_codes.append(f"{tok} {code_num} ")

    min_phrase_size = 3
    if requested_rows:
        min_phrase_size = 2
    phrases = {}
    for size in range(7, min_phrase_size - 1, -1):
        for index in range(len(words) - size + 1):
            terms = words[index:index + size]
            if terms[0] not in _PIN_STOPWORDS and sum(term not in _PIN_STOPWORDS for term in terms) >= 2:
                phrases[" ".join(terms)] = size
    query_words = {tok for tok in words if tok not in _PIN_STOPWORDS and len(tok) >= 2}
    distinct_q_words = {tok for tok in words if tok not in _FEE_GENERIC_WORDS and (len(tok) >= 2 or tok.isdigit())}
    if not phrases and not requested_rows and len(distinct_q_words) < 2:
        return []

    is_corp = is_corporate_fee_query(fee_query)
    candidate_tables = _resolve_fee_candidate_tables(candidates, distinct_q_words, requested_codes, is_corp, policy)
    sheet_col_map = _build_sheet_col_map(candidate_tables, policy, labels)
    qualifiers = [qual for qual in _FEE_QUALIFIERS if f" {qual} " in fee_query]

    matches = []
    for source, table_id, tbl_sheet_key in candidate_tables:
        chunks = [ch for ch in policy.chunks_by_source.get(source, ())
                  if ch.get("business_metadata", {}).get("excel_table_id") == table_id and policy.allows(ch, labels)]
        if not chunks:
            continue
        ordered_rows = []
        seen_rows = set()
        for chunk in chunks:
            data = (chunk.get("table_data") or {}).get("excel") or {}
            for row in data.get("rows", ()):
                row_id = row["row"]
                if row_id not in seen_rows:
                    seen_rows.add(row_id)
                    ordered_rows.append((row_id, chunk, data, row))
        ordered_rows.sort(key=lambda entry: entry[0])

        sec_stack: dict[int, str] = {}
        seeded_subtable = False
        src_title_key = search_key(_source_stem(source))
        src_title_words = set(src_title_key.split()) - _FEE_GENERIC_WORDS - {"bp"}
        title_match = min(2, len(distinct_q_words.intersection(src_title_words)))

        for row_id, chunk, data, row in ordered_rows:
            sheet_name = str((chunk.get("business_metadata") or {}).get("citation", {}).get("sheet_name") or data.get("sheet") or "").strip()
            sheet_key = search_key(sheet_name)
            sheet_match = int(bool(sheet_key and f" {sheet_key} " in fee_query))
            if sheet_key == "bieu phi khdn":
                sheet_pref = int(is_corp)
            elif sheet_key and sheet_key != "luu y su dung bieu phi":
                sheet_pref = int(not is_corp)
            else:
                sheet_pref = 0

            columns = data.get("columns", {})
            names, prices, stt_col, inherited_headers, col_titles = _resolve_row_columns(
                columns, source, sheet_key, tbl_sheet_key, sheet_col_map
            )
            if not names or not prices:
                continue
            if inherited_headers and not seeded_subtable:
                seeded_subtable = True
                sub_title = str(columns.get(names[0]) or "").strip()
                if sub_title:
                    sub_marker = ""
                    if stt_col:
                        sub_marker = str(columns.get(stt_col) or "").strip()
                    sub_depth = excel_marker_depth(sub_marker)
                    if sub_depth is None:
                        sub_depth = 2
                    sec_stack = {lvl: txt for lvl, txt in sec_stack.items() if lvl < sub_depth}
                    sec_stack[sub_depth] = sub_title

            row_match = int(row_id in requested_rows)
            values = row["values"]
            priced = _row_is_priced(values, prices, row_match)
            first_name = ""
            for col in names:
                raw_v = str(values.get(col, {}).get("text", "") or "").strip()
                if raw_v:
                    first_name = raw_v.partition("\n")[0].strip()
                    break
            if not priced and first_name:
                marker_raw = ""
                if stt_col:
                    marker_raw = str(values.get(stt_col, {}).get("text", "") or "").strip()
                depth = excel_marker_depth(marker_raw)
                if depth is not None:
                    sec_stack = {lvl: txt for lvl, txt in sec_stack.items() if lvl < depth}
                    sec_stack[depth] = first_name
            if not priced and not row_match:
                continue

            sec_path_str = " ".join(sec_stack[lvl] for lvl in sorted(sec_stack))
            sec_key_str = (" " + search_key(sec_path_str) + " ").replace(" chuyen khoan ", " chuyen tien ")
            for column in names:
                value = values.get(column, {}).get("text", "")
                if not str(value).strip():
                    continue
                leaf_label = (" " + search_key(value.partition("\n")[0]) + " ").replace(" chuyen khoan ", " chuyen tien ")
                full_label = (" " + sec_key_str + " " + leaf_label + " ").strip()
                full_padded = " " + full_label + " "
                service = leaf_label.strip().removeprefix("phi ") + " "
                if operations and not any(f" {op} " in (" " + service + " " + sec_key_str + " ") for op in operations) and not (row_match and sheet_match):
                    continue

                best_leaf = (0, 0)
                best_full = (0, 0)
                for phrase, size in phrases.items():
                    if f" {phrase} " in leaf_label:
                        cand_p = (size, int(phrase == leaf_label.strip()))
                        if cand_p > best_leaf:
                            best_leaf = cand_p
                    elif f" {phrase} " in full_padded:
                        cand_p = (size, 0)
                        if cand_p > best_full:
                            best_full = cand_p
                leaf_hit = 0
                best_phrase = (0, 0)
                if best_leaf[0] > 0:
                    leaf_hit, best_phrase = 1, best_leaf
                elif best_full[0] > 0:
                    best_phrase = best_full

                row_tokens = set((full_label + " " + sheet_key + " " + src_title_key).split())
                core_row_tokens = set((full_label + " " + sheet_key).split())
                tok_overlap = len(distinct_q_words.intersection(core_row_tokens))
                qual_bonus = sum(1 for qual in qualifiers if f" {qual} " in full_padded or qual in core_row_tokens)
                if best_phrase[0] == 0 and row_match and (sheet_match or query_words.intersection(leaf_label.split())):
                    best_phrase = (1, 0)
                if best_phrase[0] == 0 and (tok_overlap >= 3 or (tok_overlap >= 2 and sheet_pref == 1 and len(distinct_q_words.intersection(row_tokens)) >= 2)):
                    best_phrase = (1, 0)
                if best_phrase[0]:
                    score = (row_match, sheet_match, sheet_pref, title_match, leaf_hit, best_phrase[0], best_phrase[1], tok_overlap, qual_bonus)
                    matches.append((score, leaf_label, chunks, source, table_id, column, value, row_id, sec_path_str, col_titles))

    if not matches:
        return []
    ranked_matches = sorted(matches, key=lambda match: match[0], reverse=True)
    top_score = ranked_matches[0][0]
    related, included_rows, included_labels = [], set(), set()
    compare = " so sanh " in query_key or " so voi " in query_key
    max_pick = 2
    if compare:
        max_pick = 3
    for score, label, chunks, source, table_id, column, value, m_row_id, m_sec_path, m_col_titles in ranked_matches[:8]:
        if (top_score[0] and score[0] < top_score[0]) or (top_score[1] and score[1] < top_score[1]):
            continue
        row_ident = (source, table_id, m_row_id)
        if row_ident in included_rows:
            continue
        same_table = (source, table_id) == (ranked_matches[0][3], ranked_matches[0][4])
        if len(related) >= 1 and not compare:
            close_phrase = score[5] >= top_score[5] - 1 and score[7] >= top_score[7] - 1
            if not same_table or not close_phrase or score[2] < top_score[2]:
                continue
        if label in included_labels and not score[0] and not compare and len(related) >= 1 and not same_table:
            continue
        picked = _materialize_fee_row(chunks, source, table_id, column, value, m_row_id, m_sec_path, m_col_titles, policy)
        if picked is not None:
            related.append({"chunk": picked})
            included_rows.add(row_ident)
            included_labels.add(label)
            if len(related) >= max_pick:
                break
    return related


def maybe_auto_excel_summary(clean_query, ranked, ordered, corpus, scope, as_of=None):
    """Compute an exact row-aggregation summary chunk for Excel count/list queries."""
    if not ranked or not clean_query:
        return None
    q_search = " " + search_key(clean_query) + " "
    q_search = q_search.replace(" tp hcm ", " ho chi minh ").replace(" tphcm ", " ho chi minh ").replace(" hcm ", " ho chi minh ")
    if not any(cue in q_search for cue in _AGGREGATION_CUES):
        return None

    anchor = None
    table_id = src = ""
    for cand in ranked[:2]:
        meta = cand.get("business_metadata")
        if isinstance(meta, dict) and meta.get("excel_table_id"):
            anchor, table_id, src = cand, str(meta["excel_table_id"]), str(cand.get("source") or "")
            break
    if anchor is None or not table_id or not src:
        return None

    table_chunks = []
    if src in ordered:
        table_chunks = [ch for ch in ordered[src][0] if (ch.get("business_metadata") or {}).get("excel_table_id") == table_id]
    elif corpus:
        for ch in corpus:
            meta = ch.get("business_metadata") or {}
            if ch.get("source") == src and meta.get("excel_table_id") == table_id:
                if not scope or scope in meta.get("publication_scopes", ()):
                    table_chunks.append(ch)
    if not table_chunks:
        return None

    col_labels, distinct_by_col = {}, {}
    for ch in table_chunks:
        excel_data = (ch.get("table_data") or {}).get("excel")
        if not isinstance(excel_data, dict):
            continue
        for c_key, c_lbl in (excel_data.get("columns") or {}).items():
            if c_key not in col_labels and c_lbl:
                col_labels[c_key] = str(c_lbl)
        for row in excel_data.get("rows") or ():
            vals = row.get("values") or {}
            for c_key in col_labels:
                txt = str((vals.get(c_key) or {}).get("text") or "").strip()
                if txt:
                    bucket = distinct_by_col.setdefault(c_key, set())
                    if len(bucket) < 120:
                        bucket.add(txt)

    filters, group_by = [], []
    tinh_col = quan_col = loai_col = ""
    for c_lbl in col_labels.values():
        lbl_key = search_key(c_lbl)
        if not lbl_key.startswith("ma ") and "tinh" in lbl_key and "thanh pho" in lbl_key:
            tinh_col = c_lbl
        elif not lbl_key.startswith("ma ") and "quan" in lbl_key and "huyen" in lbl_key:
            quan_col = c_lbl
        elif lbl_key == "loai":
            loai_col = c_lbl

    def _match_col_vals(target_col: str) -> list[str]:
        """Return distinct values for target_col mentioned in the query, longest match first."""
        for ck, clbl in col_labels.items():
            if clbl == target_col:
                hits = []
                for val in distinct_by_col.get(ck, ()):
                    c_val = canonical_excel_text(val)
                    if c_val and len(c_val) >= 3 and (" " + c_val + " ") in q_search:
                        hits.append((len(c_val), val))
                return [val for _, val in sorted(hits, reverse=True)]
        return []

    matched_quan = False
    if tinh_col:
        matched_location = False
        loc_vals = _match_col_vals(tinh_col)
        if loc_vals:
            filters.append({"column": tinh_col, "op": "in", "value": loc_vals})
            matched_location = True
        if quan_col:
            q_vals = _match_col_vals(quan_col)
            if q_vals:
                filters.append({"column": quan_col, "op": "in", "value": q_vals})
                matched_quan = True
        if not matched_location and not matched_quan and any(p in q_search for p in (" tai ", " o ", " tinh ", " thanh pho ")):
            return None
    if quan_col and not matched_quan and any(p in q_search for p in (" quan ", " huyen ", " theo quan ", " tung quan ")):
        group_by.append(quan_col)
    if loai_col:
        mentioned = []
        for label, cues in (
            ("Chi nhánh", (" chi nhanh ",)),
            ("Phòng giao dịch", (" phong giao dich ", " phong gd ", " pgd ")),
            ("ATM", (" atm ", " cay atm ")),
            ("CDM", (" cdm ", " may nop tien tu dong ")),
        ):
            if any(c in q_search for c in cues):
                mentioned.append(label)
        if mentioned:
            filters.append({"column": loai_col, "op": "in", "value": mentioned})
        group_by.append(loai_col)
    if tinh_col and not filters:
        group_by.append(tinh_col)

    src_key = search_key(src)
    if not group_by and not tinh_col and not loai_col and ("bp " in (" " + src_key + " ") or "bieu phi" in src_key):
        preferred = fallback = ""
        for c_lbl in col_labels.values():
            lbl_key = search_key(c_lbl)
            if not lbl_key or lbl_key == "stt" or lbl_key.startswith(("stt ", "ma ", "ghi chu", "don vi", "muc phi", "ty le")):
                continue
            if not fallback:
                fallback = c_lbl
            if any(tok in (" " + lbl_key + " ") for tok in (" nhom ", " dich vu ", " loai ", " san pham ", " nghiep vu ")):
                preferred = c_lbl
                break
        chosen = preferred or fallback
        if chosen:
            group_by.append(chosen)

    if not group_by:
        return None
    excel_spec = {"table_id": table_id, "filters": filters, "group_by": group_by}
    if as_of is not None:
        excel_spec["as_of"] = as_of
    res = lookup_excel_rows(table_chunks, excel_spec, scope=scope, source=src, limit=1, offset=0)
    if res.get("status") != "success" or res.get("excel_match_count", 0) <= 0:
        return None
    for doc_item in res.get("documents", []):
        if str(doc_item.get("chunk_id", "")).endswith(":summary"):
            return {"chunk": doc_item, "context_for": anchor["chunk_id"], "relevance_score": 0.99}
    return None
