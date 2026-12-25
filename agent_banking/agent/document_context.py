"""Shared formatting for agent retrieval context."""

from agent_banking.config.settings import settings
from agent_banking.core.search_text import is_procedure_query, search_key
from urllib.parse import quote, urlencode
from agent_banking.core.document_revisions import is_document_version
from agent_banking.core.search_text import leading_step_number

_AGT_CFG = settings.section("agent")

_GUIDE_SCREEN_FIELDS = tuple(_AGT_CFG["guide_screen_fields"])
_MAX_TABLES_PER_CHUNK = int(_AGT_CFG["max_tables_per_chunk"])
_MAX_TABLE_ROWS = int(_AGT_CFG["max_table_rows_per_table"])
_MAX_IMAGES_PER_CHUNK = int(_AGT_CFG["max_images_per_chunk"])
_TABLE_INTRO_MAX_CHARS = int(_AGT_CFG["table_intro_max_chars"])
_TABLE_INTRO_BUDGET_DIVISOR = int(_AGT_CFG["table_intro_budget_divisor"])
_TABLE_BUDGET_MARGIN_CHARS = int(_AGT_CFG["table_budget_margin_chars"])
_GUIDE_SCAN_LINES = int(_AGT_CFG["guide_scan_lines"])
_GUIDE_FRAGMENT_LINES = int(_AGT_CFG["guide_fragment_lines"])
_GUIDE_MIN_INSTRUCTION_WORDS = int(_AGT_CFG["guide_min_instruction_words"])
_GUIDE_TIME_PREFIX = str(_AGT_CFG["guide_time_prefix"])
_GUIDE_BRAND_MARKERS = tuple(_AGT_CFG["guide_brand_markers"])
_GUIDE_FOOTER_PREFIX = str(_AGT_CFG["guide_footer_prefix"])
_GUIDE_FOOTER_TOKEN = str(_AGT_CFG["guide_footer_token"])
_DOC_MESSAGES = settings.prompt_data("agent.messages.document_context", {})


def _unwrap_doc_dict(doc) -> dict:
    """Return canonical chunk dict whether wrapped in {'chunk': ...} or already flat."""
    if isinstance(doc, dict) and isinstance(doc.get("chunk"), dict):
        return doc["chunk"]
    if isinstance(doc, dict):
        return doc
    return {}


def _clean_md_cell(value) -> str:
    """Normalize whitespace and escape pipe characters for a Markdown table cell."""
    text = str(value).replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    text = " ".join(text.split())
    return text.replace("|", "\\|")


def _render_table_data_text(table_data, query="", budget=None) -> str:
    """Render canonical chunk table_data (str, dict, or list) into concise Markdown."""
    if not table_data:
        return ""
    if isinstance(table_data, str):
        return table_data.strip()

    tables = []
    if isinstance(table_data, dict):
        tables = [table_data]
    elif isinstance(table_data, list):
        if table_data and isinstance(table_data[0], dict):
            tables = table_data
        else:
            row_lines = []
            for row in table_data[:_MAX_TABLE_ROWS]:
                if isinstance(row, list):
                    cells = [_clean_md_cell(c) for c in row]
                    row_lines.append("| " + " | ".join(cells) + " |")
                elif row:
                    row_lines.append(" ".join(str(row).splitlines()).strip())
            return "\n".join(row_lines)

    rendered = []
    query_terms = {term for term in search_key(query).split() if len(term) >= 3 or term.isdigit()}
    for tbl in tables[:_MAX_TABLES_PER_CHUNK]:
        if not isinstance(tbl, dict):
            continue
        headers = tbl.get("headers") or tbl.get("header") or []
        rows = tbl.get("rows") or tbl.get("cells") or []
        if not headers and isinstance(tbl.get("header_grid"), list):
            grid_rows = [r for r in tbl["header_grid"] if isinstance(r, list) and any(str(c or "").strip() for c in r)]
            if grid_rows:
                width = max(len(r) for r in grid_rows)
                collapsed = []
                for col_idx in range(width):
                    col_parts = []
                    for g_row in grid_rows:
                        if col_idx < len(g_row):
                            val = " ".join(str(g_row[col_idx] or "").split())
                            if val and val not in col_parts:
                                col_parts.append(val)
                    collapsed.append(" - ".join(col_parts))
                if any(collapsed):
                    headers = collapsed
        if not rows and isinstance(tbl.get("excel"), dict):
            ex = tbl["excel"]
            ex_cols = ex.get("columns")
            ex_rows = ex.get("rows")
            if isinstance(ex_cols, dict) and ex_cols:
                col_keys = list(ex_cols.keys())
                if not headers:
                    headers = [str(ex_cols[k] or k) for k in col_keys]
                if isinstance(ex_rows, list):
                    built_rows = []
                    for r_item in ex_rows:
                        if not isinstance(r_item, dict):
                            continue
                        vals = r_item.get("values") or {}
                        row_cells = []
                        for ck in col_keys:
                            cell_obj = vals.get(ck)
                            if isinstance(cell_obj, dict):
                                row_cells.append(cell_obj.get("text", cell_obj.get("value", "")))
                            else:
                                row_cells.append(cell_obj or "")
                        built_rows.append(row_cells)
                    rows = built_rows
        lines = []
        for key in ("title", "caption", "units", "unit", "conditions", "notes", "footnotes"):
            value = tbl.get(key)
            if isinstance(value, str) and value.strip():
                clean_note = " ".join(value.splitlines()).strip()
                if clean_note not in lines:
                    lines.append(clean_note)
            elif isinstance(value, list):
                for note in value:
                    if isinstance(note, str) and note.strip():
                        clean_note = " ".join(note.splitlines()).strip()
                        if clean_note not in lines:
                            lines.append(clean_note)
        if isinstance(headers, list) and headers:
            h_cells = [_clean_md_cell(h) for h in headers]
            lines.append("| " + " | ".join(h_cells) + " |")
            lines.append("| " + " | ".join(["---"] * len(h_cells)) + " |")
        if isinstance(rows, list):
            row_lines = []
            for row in rows:
                if isinstance(row, list):
                    r_cells = [_clean_md_cell(c) for c in row]
                    row_lines.append("| " + " | ".join(r_cells) + " |")
                elif isinstance(row, dict):
                    r_vals = [_clean_md_cell(v) for v in row.values()]
                    row_lines.append("| " + " | ".join(r_vals) + " |")
            ranked = sorted(range(len(row_lines)), key=lambda i: -len(query_terms.intersection(search_key(row_lines[i]).split())))
            if budget is None:
                space = None
            else:
                space = budget - sum(len(line) + 1 for line in lines)
            selected = []
            for i in ranked:
                length = len(row_lines[i]) + 1
                if space is None or length <= space:
                    selected.append(i)
                    if space is not None:
                        space -= length
                if len(selected) == _MAX_TABLE_ROWS:
                    break
            if row_lines and not selected:
                continue
            lines.extend(row_lines[i] for i in sorted(selected))
        if lines:
            rendered.append("\n".join(lines))
        else:
            fallback_str = str(tbl.get("markdown") or tbl.get("summary") or tbl.get("caption") or "").strip()
            if fallback_str:
                rendered.append(fallback_str)
    return "\n\n".join(rendered)


def _render_images_text(images) -> str:
    """Extract readable image captions, descriptions, or OCR text from multimodal chunks."""
    if not isinstance(images, list) or not images:
        return ""
    parts = []
    for img in images[:_MAX_IMAGES_PER_CHUNK]:
        if isinstance(img, str):
            txt = img.strip()
            if txt:
                parts.append(txt)
            continue
        if not isinstance(img, dict):
            continue
        labels = []
        for key in ("caption", "description", "native_text", "ocr_text", "alt_text", "title"):
            val = str(img.get(key) or "").strip()
            if val and val not in labels:
                labels.append(val)
        if labels:
            parts.append(" - ".join(labels))
    return "; ".join(parts)


def _label_guide_screen(content, source, section, query):
    """Separate instructions from mock phone screen blocks in HDSD guide chunks."""
    name = source.replace("\\", "/").rsplit("/", 1)[-1]
    if not search_key(name).startswith("hdsd "):
        return content
    lines = content.splitlines()
    if not search_key(section).startswith("buoc "):
        # Multi-screen HDSD section: strip each inline mock phone screen block cleanly.
        kept = []
        idx = 0
        while idx < len(lines):
            line = lines[idx]
            if line.strip().startswith(_GUIDE_TIME_PREFIX):
                fragment = search_key(" ".join(lines[idx:idx + _GUIDE_FRAGMENT_LINES]))
                if any(marker in fragment for marker in _GUIDE_BRAND_MARKERS):
                    end_idx = idx + 1
                    while end_idx < len(lines):
                        sk = search_key(lines[end_idx])
                        if "xac nhan thao tac" in sk:
                            end_idx += 1
                            break
                        if sk.startswith("buoc "):
                            break
                        end_idx += 1
                    idx = end_idx
                    continue
            kept.append(line)
            idx += 1
        return "\n".join(kept).strip()
    for index, line in enumerate(lines[:_GUIDE_SCAN_LINES]):
        if index and line.strip().startswith(_GUIDE_TIME_PREFIX):
            fragment = search_key(" ".join(lines[index:index + _GUIDE_FRAGMENT_LINES]))
            if not any(marker in fragment for marker in _GUIDE_BRAND_MARKERS):
                continue
            instructions = "\n".join(lines[:index]).strip()
            if len(instructions.split()) >= _GUIDE_MIN_INSTRUCTION_WORDS:
                screen = "\n".join(lines[index:])
                label = _DOC_MESSAGES.get("offscreen_instructions_header", "") + instructions
                query_key = " " + search_key(query) + " "
                walkthrough = any(phrase in query_key for phrase in (" cac buoc ", " quy trinh ", " trinh tu "))
                screen_key = search_key(screen)
                repeated_template = all(field in screen_key for field in _GUIDE_SCREEN_FIELDS)
                if walkthrough or (is_procedure_query(query) and repeated_template):
                    # For a walkthrough, the numbered directions define the sequence.
                    footer = next(
                        (
                            line for line in lines[index:]
                            if search_key(line).startswith(_GUIDE_FOOTER_PREFIX)
                            and _GUIDE_FOOTER_TOKEN in search_key(line)
                        ),
                        "",
                    )
                    if footer:
                        label += _DOC_MESSAGES.get("footer_contact_header", "") + footer
                    return label
                return label + _DOC_MESSAGES.get("illustrative_screen_header", "") + screen
    return content


def _format_retrieved_doc_context(doc, max_chars=None, query="") -> str:
    """Format a 13-key universal chunk (or wrapper dict) for grading or grounded generation."""
    d = _unwrap_doc_dict(doc)
    if not d:
        return ""

    source_name = str(d.get("source") or "")
    breadcrumb = str(d.get("breadcrumb") or "")
    section_title = str(d.get("section_title") or "")
    chunk_type = str(d.get("chunk_type") or "text")
    meta = d.get("business_metadata")
    if not isinstance(meta, dict):
        meta = {}

    doc_name = str(meta.get("document_name") or "")
    domain = str(meta.get("domain") or "")
    category = str(meta.get("category") or "")
    retrieval_meta = meta.get("retrieval")
    if not isinstance(retrieval_meta, dict):
        retrieval_meta = {}
    situated = str(retrieval_meta.get("situated_context") or "").strip()

    display_source = doc_name
    if not display_source:
        display_source = source_name

    header_parts = []
    source_file = source_name.replace("\\", "/").rsplit("/", 1)[-1].strip()
    if display_source:
        header_parts.append(display_source)
    if source_file and source_file not in display_source and source_file.lower().endswith(".docx"):
        header_parts.append(source_file)
    if breadcrumb and breadcrumb != display_source:
        header_parts.append(breadcrumb)
    if section_title and section_title not in breadcrumb:
        header_parts.append(section_title)
    citation = meta.get("citation")
    if isinstance(citation, dict) and citation.get("sheet_name"):
        raw_ranges = [str(r) for r in (citation.get("cell_ranges") or ()) if r]
        if len(raw_ranges) > 6:
            ranges = ", ".join(raw_ranges[:6]) + ", ..."
        else:
            ranges = ", ".join(raw_ranges)
        if ranges:
            header_parts.append(f"{citation['sheet_name']}!{ranges}")
    pages = []
    if isinstance(citation, dict) and isinstance(citation.get("page_numbers"), list):
        for p_num in citation["page_numbers"]:
            if type(p_num) is int and p_num > 0 and p_num not in pages:
                pages.append(p_num)
    prov = meta.get("provenance")
    if not pages and isinstance(prov, dict):
        locs = prov.get("locations")
        if isinstance(locs, list):
            for loc in locs:
                if isinstance(loc, dict):
                    p_num = loc.get("page_number")
                    if type(p_num) is not int and type(loc.get("page_index")) is int and loc["page_index"] >= 0:
                        p_num = loc["page_index"] + 1
                    if type(p_num) is int and p_num > 0 and p_num not in pages:
                        pages.append(p_num)
    if pages:
        pages.sort()
        header_parts.append("Page " + ", ".join(str(p) for p in pages))
    elif source_name.lower().endswith(".docx"):
        header_parts.append("DOCX document (no physical page numbering)")
    temporal = meta.get("temporal") or {}
    if not isinstance(temporal, dict):
        temporal = {}
    status = temporal.get("status")
    as_of = temporal.get("as_of")
    requested_date = bool(temporal.get("requested_date"))
    if status == "effective":
        header_parts.append(f"Effective on {as_of}")
    elif status == "reference_only":
        header_parts.append(f"Reference only. Could not verify version effective on {as_of}")
        if not meta.get("legal_evidence_kind"):
            revision = meta.get("policy_revision") or {}
            if revision.get("uploaded_at"):
                header_parts.append(f"Uploaded at {revision['uploaded_at']}")
            elif revision.get("first_ingested_at"):
                header_parts.append(f"Ingested at {revision['first_ingested_at']}")
            else:
                header_parts.append("Could not determine latest version from upload or ingestion timestamp")
    elif status == "conflict":
        header_parts.append(f"Reference only. Conflicting effective dates for {as_of}")
    elif status == "latest_available" and requested_date:
        revision = meta.get("policy_revision") or {}
        if revision.get("uploaded_at"):
            header_parts.append(f"Latest version in store by upload timestamp {revision['uploaded_at']}. Effective date unknown")
        else:
            header_parts.append(f"Latest version in store by ingestion timestamp {revision.get('first_ingested_at')}. Effective date unknown")
    elif status == "order_unknown" and requested_date:
        header_parts.append("Version ordering and effective date are unknown")
    if meta.get("legal_evidence_kind") == "search_excerpt":
        header_parts.append("Web search excerpt. Verify clauses and effective status before concluding.")
    if meta.get("legal_version") == "as_published":
        header_parts.append("Original Official Gazette publication. Verify amendments and effective status before applying.")
    graph = meta.get("graph_link") or {}
    if not isinstance(graph, dict):
        graph = {}
    relation = {"amends": "amends", "replaces": "replaces", "references": "references"}.get(graph.get("relation"))
    if relation and graph.get("from_source") and graph.get("to_source"):
        header_parts.append(f"Verified link: {graph['from_source']} {relation} {graph['to_source']}")

    meta_tags = []
    if chunk_type and chunk_type != "text":
        meta_tags.append(chunk_type)
    if domain:
        meta_tags.append(domain)
    if category:
        meta_tags.append(category)

    body_parts = []
    original = str(d.get("content") or "").strip()
    parent_raw = str(d.get("parent_content") or "").strip()
    parent = parent_raw
    if original and original in parent:
        parent = parent.replace(original, "", 1).strip()
    table_prose = []
    if d.get("table_data"):
        for part in (original, parent):
            for line in part.splitlines():
                line = line.strip()
                if line and not line.startswith("|") and line not in table_prose:
                    table_prose.append(line)
    table_intro = ""
    if table_prose:
        table_intro = _DOC_MESSAGES.get("section_text_header", "") + "\n".join(table_prose)
        if max_chars is not None:
            intro_budget = min(_TABLE_INTRO_MAX_CHARS, max_chars // _TABLE_INTRO_BUDGET_DIVISOR)
            if len(table_intro) > intro_budget:
                table_intro = table_intro[:intro_budget].rsplit(maxsplit=1)[0] + "…"
    table_budget = None
    if max_chars is not None:
        table_budget = max_chars - len(table_intro) - _TABLE_BUDGET_MARGIN_CHARS
    table_text = _render_table_data_text(d.get("table_data"), query, table_budget)
    if not table_text and table_intro and table_budget is not None:
        table_text = _render_table_data_text(d.get("table_data"), query, max_chars - _TABLE_BUDGET_MARGIN_CHARS)
        if table_text:
            table_intro = ""
    if table_text:
        if table_intro:
            body_parts.append(table_intro)
        table_group_path = str(meta.get("table_group_path") or d.get("_inherited_table_path") or "").strip()
        if table_group_path and table_group_path.casefold() not in table_intro.casefold() and table_group_path.casefold() not in table_text.casefold():
            body_parts.append("[Table section]: " + table_group_path)
        body_parts.append(_DOC_MESSAGES.get("table_data_header", "") + table_text)
        table_notes = str(meta.get("table_notes") or "").strip()
        if table_notes and table_notes.casefold() not in table_text.casefold() and table_notes.casefold() not in table_intro.casefold():
            if max_chars is None or sum(len(bp) + 1 for bp in body_parts) + len(table_notes) + 20 <= max_chars - 32:
                body_parts.append("[Table notes]: " + table_notes)
        if parent_raw and "|" in parent_raw:
            parent_table_lines = []
            for p_line in parent_raw.splitlines():
                s_line = p_line.strip()
                if s_line and s_line not in table_text and s_line not in table_intro and s_line not in parent_table_lines:
                    parent_table_lines.append(s_line)
            if parent_table_lines:
                current_len = sum(len(bp) + 1 for bp in body_parts)
                extra_parent_table = "\n".join(parent_table_lines)
                if max_chars is None or current_len + len(extra_parent_table) <= max_chars - 64:
                    body_parts.append("[Full table context]:\n" + extra_parent_table)
                elif max_chars is not None and max_chars - current_len > 240:
                    rem_budget = max_chars - current_len - 40
                    q_terms = {term for term in search_key(query).split() if len(term) >= 3 or term.isdigit()}
                    ranked_p_indices = sorted(
                        range(len(parent_table_lines)),
                        key=lambda i_ln: (-len(q_terms.intersection(search_key(parent_table_lines[i_ln]).split())), i_ln)
                    )
                    chosen_p_indices = []
                    used_chars = 0
                    for i_ln in ranked_p_indices:
                        ln_cost = len(parent_table_lines[i_ln]) + 1
                        if used_chars + ln_cost <= rem_budget:
                            chosen_p_indices.append(i_ln)
                            used_chars += ln_cost
                    if chosen_p_indices:
                        chosen_p_indices.sort()
                        selected_parent_lines = "\n".join(parent_table_lines[i_ln] for i_ln in chosen_p_indices)
                        body_parts.append("[Full table context]:\n" + selected_parent_lines)
    if situated:
        body_parts.append(_DOC_MESSAGES.get("situated_context_prefix", "") + situated)

    if original and not table_text:
        text_source = original
        if parent_raw and len(parent_raw) > len(original) + 60 and len(original) < 1100:
            if max_chars is None or len(parent_raw) <= max_chars - 100:
                text_source = parent_raw
            else:
                text_source = original + "\n[Parent section context]:\n" + parent
        body_parts.append(_label_guide_screen(text_source, source_name, section_title, query))

    image_text = _render_images_text(d.get("images"))
    if image_text and image_text not in original:
        body_parts.append(_DOC_MESSAGES.get("image_context_prefix", "") + image_text)

    body_text = "\n".join(body_parts).strip()
    if max_chars is not None and len(body_text) > max_chars:
        clipped = body_text[:max_chars].rstrip()
        cut = max(clipped.rfind("\n"), clipped.rfind(" "))
        if cut >= (max_chars * 3) // 4:
            clipped = clipped[:cut].rstrip()
        body_text = clipped

    header_line = ""
    if header_parts:
        header_line = _DOC_MESSAGES.get("source_header_prefix", "") + " | ".join(header_parts)
        if meta_tags:
            header_line = header_line + " (" + ", ".join(meta_tags) + ")"
    quality = meta.get("quality")
    if not isinstance(quality, dict):
        quality = {}
    uncertain_pages = quality.get("ocr_uncertain_pages", [])
    if not isinstance(uncertain_pages, list):
        uncertain_pages = []
    uncertain_pages = [page for page in uncertain_pages if type(page) is int and page > 0]
    if uncertain_pages:
        pages_text = ", ".join(str(page) for page in uncertain_pages)
        warning = _DOC_MESSAGES.get("ocr_uncertain_pages_template", "").replace("{pages}", pages_text)
        header_line = header_line + "\n" + warning
    failed_pages = quality.get("ocr_failed_page_numbers", [])
    if failed_pages:
        header_line += "\nThis revision still has pages without OCR output: " + ", ".join(str(page) for page in failed_pages)
    if quality.get("ocr_uncertain_images") is True:
        header_line += _DOC_MESSAGES.get("ocr_uncertain_images_warning", "")
    if quality.get("excel_formula_cells_skipped"):
        header_line += "\nSome Excel formula cells do not have verified cached values."
    if d.get("document_contact") is True:
        header_line += _DOC_MESSAGES.get("document_contact_flag", "")

    if header_line and body_text:
        return f"{header_line}\n{body_text}"
    if header_line:
        return header_line
    return body_text


_SUPPORT_LINE_MARKERS = (
    "hotline", "tong dai", "1900", "cskh", "cham soc khach hang",
    "kenh ho tro", "lien he ho tro", "ho tro 24 7", "ho tro khach hang",
)
_ACTION_STEP_MARKERS = (
    "buoc ", "chon ", "nhan ", "nhap ", "bam ", "quet ", "chup ",
    "xac thuc", "dang nhap", "mo ung dung", "tai ung dung",
    "man hinh", "thao tac", "truy cap", "gat nut",
)
_APP_VISUAL_REGION_TYPES = ("app_step", "slide_visual")


def _as_dict(val) -> dict:
    """Return val if it is a dict, otherwise return an empty dict."""
    if isinstance(val, dict):
        return val
    return {}


def is_hex64(value: str) -> bool:
    """Return True when value is a 64-character lowercase hexadecimal string."""
    if not isinstance(value, str) or len(value) != 64:
        return False
    return all(ch in "0123456789abcdef" for ch in value)


def _parse_frame_index_from_caption(text: str) -> int:
    """Extract a 0-based frame index from a 'khung N/M' caption, or a sentinel."""
    if not text:
        return 999999
    lower_text = str(text).lower()
    pos = lower_text.find("khung ")
    if pos < 0:
        return 999999
    tail = lower_text[pos + 6:].strip()
    slash_idx = tail.find("/")
    if slash_idx <= 0:
        return 999999
    num_str = tail[:slash_idx].strip()
    if num_str.isdigit() and int(num_str) > 0:
        return int(num_str) - 1
    return 999999


def _image_order_key(img: dict) -> tuple:
    """Build a reading-order sort key from page, region index, and bounding box."""
    page_num = 999999
    raw_page, raw_page_idx = img.get("page_number"), img.get("page_index")
    if type(raw_page) is int and raw_page > 0:
        page_num = raw_page
    elif type(raw_page_idx) is int and raw_page_idx >= 0:
        page_num = raw_page_idx + 1

    raw_region_idx = img.get("region_index")
    if type(raw_region_idx) is int and raw_region_idx >= 0:
        region_idx = raw_region_idx
    else:
        region_idx = _parse_frame_index_from_caption(str(img.get("display_caption") or img.get("caption") or ""))

    bbox_x = bbox_y = 999999.0
    bbox = img.get("bbox")
    if isinstance(bbox, (list, tuple)) and len(bbox) >= 2:
        try:
            bbox_x = float(bbox[0])
            bbox_y = float(bbox[1])
        except (TypeError, ValueError):
            bbox_x = bbox_y = 999999.0
    return (page_num, region_idx, bbox_y, bbox_x)


def _normalize_image_entry(img: dict, citation: dict, doc_name: str):
    """Convert raw chunk image metadata into a frontend-safe asset entry dict."""
    if not isinstance(img, dict):
        return None
    asset_id = str(img.get("asset_id") or img.get("sha256") or "").strip().lower()
    if not is_hex64(asset_id):
        return None

    page_number = None
    raw_page, raw_page_idx = img.get("page_number"), img.get("page_index")
    if type(raw_page) is int and raw_page > 0:
        page_number = raw_page
    elif type(raw_page_idx) is int and raw_page_idx >= 0:
        page_number = raw_page_idx + 1

    raw_region_idx, raw_region_cnt = img.get("region_index"), img.get("region_count")
    region_index = None
    if type(raw_region_idx) is int and raw_region_idx >= 0:
        region_index = raw_region_idx
    region_count = None
    if type(raw_region_cnt) is int and raw_region_cnt > 0:
        region_count = raw_region_cnt

    caption = str(
        img.get("display_caption") or img.get("caption") or img.get("title")
        or citation.get("section_title") or doc_name
    ).strip()

    entry = {
        "asset_id": asset_id, "url": "/api/assets/" + asset_id,
        "citation_label": str(citation.get("label") or ""),
        "source": str(citation.get("source") or ""),
        "document_name": doc_name,
        "section_title": str(citation.get("section_title") or ""),
        "page_number": page_number, "region_index": region_index, "region_count": region_count,
        "region_type": str(img.get("region_type") or "figure"),
        "caption": caption, "width": int(img.get("width") or 0), "height": int(img.get("height") or 0),
    }
    step = img.get("step_number")
    if type(step) is int and step > 0:
        entry["step_number"] = step
    source = entry["source"]
    bbox = img.get("bbox")
    if (page_number and source.lower().endswith(".pdf") and isinstance(bbox, (list, tuple)) and len(bbox) == 4
            and all(type(c) in (int, float) for c in bbox) and 0 <= bbox[0] < bbox[2] <= 1 and 0 <= bbox[1] < bbox[3] <= 1):
        params = {"source": source, "page": page_number, "bbox": ",".join(map(str, bbox))}
        if is_document_version(citation.get("document_version")):
            params["version"] = citation["document_version"]
        entry["detail_url"] = "/api/documents/pdf/region?" + urlencode(params)
    return entry


def _extract_chunk_images(citation: dict, chunk: dict) -> list:
    """Deduplicate and sort normalized image entries linked to a cited chunk."""
    if not isinstance(chunk, dict) or not isinstance(chunk.get("images"), list) or not chunk["images"]:
        return []
    meta = _as_dict(chunk.get("business_metadata"))
    src = str(citation.get("source") or chunk.get("source") or "")
    doc_name = extract_document_name(src, meta)

    by_asset = {}
    for raw_img in chunk["images"]:
        entry = _normalize_image_entry(raw_img, citation, doc_name)
        if entry is None:
            continue
        direct_rank = 1
        if raw_img.get("match_strength") == "direct":
            direct_rank = 0
        existing = by_asset.get(entry["asset_id"])
        if existing is None or direct_rank < existing[0]:
            by_asset[entry["asset_id"]] = (direct_rank, _image_order_key(raw_img), entry)

    items = sorted(by_asset.values(), key=lambda pair: pair[1])
    return [pair[2] for pair in items]


def _line_citation_position(line: str, label: str, cit_index) -> int | None:
    """Find the character offset where a citation label or index appears in a line."""
    if type(cit_index) is not int or cit_index <= 0:
        if label and (offset := line.find(label)) >= 0:
            return offset
        return None
    target = str(cit_index)
    cursor = 0
    while (open_idx := line.find("[", cursor)) >= 0:
        close_idx = line.find("]", open_idx + 1)
        if close_idx < 0:
            break
        inner = line[open_idx + 1:close_idx]
        if label and line[open_idx:close_idx + 1] == label:
            return open_idx
        if inner.casefold().startswith(("nguồn", "nguon", "source")):
            part_offset = open_idx + 1
            for part in inner.replace(";", ",").split(","):
                token = part.strip().casefold()
                for prefix in ("nguồn", "nguon", "source"):
                    token = token.removeprefix(prefix)
                token = token.lstrip(" :")
                if token and token.split()[0] == target:
                    return part_offset
                part_offset += len(part) + 1
        cursor = close_idx + 1
    return None


def _citation_answer_context(citation: dict, answer_text: str) -> tuple:
    """Locate a citation's first mention and classify support vs. action context."""
    if not answer_text:
        return ((0, 0), False, False)
    label, cit_index = str(citation.get("label") or ""), citation.get("index")
    first_pos = None
    support_only = True
    shows_action = False
    for pos, line in enumerate(answer_text.splitlines()):
        offset = _line_citation_position(line, label, cit_index)
        if offset is None:
            continue
        if first_pos is None:
            first_pos = (pos, offset)
        key = " " + search_key(line) + " "
        action = any(marker in key for marker in _ACTION_STEP_MARKERS)
        shows_action = shows_action or action
        support_only = support_only and not action and any(marker in key for marker in _SUPPORT_LINE_MARKERS)
    return (first_pos, support_only, shows_action)


def _image_source_key(source) -> str:
    """Normalize a source path into a case-folded slash-delimited lookup key."""
    return str(source or "").replace("\\", "/").strip().casefold()


def _image_workflow(chunk: dict) -> tuple:
    """Extract breadcrumb segments preceding the first numbered step heading."""
    parts = str(chunk.get("breadcrumb") or "").split(" > ")
    for index, part in enumerate(parts):
        if leading_step_number(part) is not None:
            return tuple(parts[:index])
    return ()


def resolve_cited_images(
    citations: list, retrieved_chunks: list, status: str, max_images: int | None = None, answer_text: str = ""
) -> list:
    """Show answer-linked illustrations, with each workflow in document reading order."""
    if status == "BLOCKED" or not citations or not retrieved_chunks:
        return []
    by_chunk_id = {}
    by_source_section = {}
    for chunk in retrieved_chunks:
        if not isinstance(chunk, dict):
            continue
        cid = str(chunk.get("chunk_id") or "")
        if cid:
            by_chunk_id.setdefault(cid, chunk)
        skey = _image_source_key(chunk.get("source"))
        if skey:
            by_source_section.setdefault((skey, str(chunk.get("section_title") or "")), []).append(chunk)

    best_by_asset = {}
    for cit_pos, citation in enumerate(citations):
        if not isinstance(citation, dict):
            continue
        first_pos, support_only, shows_action = _citation_answer_context(citation, answer_text)
        if first_pos is None:
            continue
        skey = _image_source_key(citation.get("source"))
        sec = str(citation.get("section_title") or "")
        chunk = by_chunk_id.get(str(citation.get("chunk_id") or ""))
        if chunk is None and skey:
            matches = by_source_section.get((skey, sec), [])
            if len(matches) == 1:
                chunk = matches[0]
        if chunk is None:
            continue
        chunk_source = _image_source_key(chunk.get("source"))
        if (skey and chunk_source and skey != chunk_source) or not isinstance(chunk.get("images"), list) or not chunk["images"]:
            continue

        meta = _as_dict(chunk.get("business_metadata"))
        source = str(citation.get("source") or chunk.get("source") or "")
        doc_name = extract_document_name(source, meta)
        skey = _image_source_key(source or doc_name)
        section = str(chunk.get("section_title") or sec)
        step = leading_step_number(section)
        workflow = _image_workflow(chunk)
        source_pages = set(extract_page_numbers(meta))
        items, app_frames = [], {}
        for raw_img in chunk["images"]:
            entry = _normalize_image_entry(raw_img, {**citation, "source": source}, doc_name)
            if entry is None:
                continue
            is_app = entry["region_type"] in _APP_VISUAL_REGION_TYPES
            if is_app and entry["page_number"]:
                app_frames.setdefault(entry["page_number"], set()).add(entry["asset_id"])
            items.append((raw_img, entry, is_app))

        for raw_img, entry, is_app in items:
            if raw_img.get("match_strength") == "page_context":
                continue
            page = entry["page_number"]
            if page and source_pages and page not in source_pages:
                continue
            if is_app:
                if support_only or (answer_text and not shows_action and step is None):
                    continue
                frame_step = entry.get("step_number")
                if frame_step is not None and step is not None and frame_step != step:
                    continue
                count, region_count = len(app_frames.get(page, ())), entry["region_count"]
                if frame_step is None and (len(app_frames) > 1 or (count > 1 and (region_count is None or count >= region_count))):
                    continue
                if step is not None and frame_step is None and count <= 1:
                    entry["step_number"] = step
            direct = raw_img.get("match_strength") == "direct"
            app_workflow = ()
            if is_app:
                app_workflow = workflow
            group = (skey, app_workflow)
            preference = (not direct, -bool(entry.get("step_number")), len(items), first_pos, cit_pos)
            previous = best_by_asset.get(entry["asset_id"])
            if previous is None or preference < previous[0]:
                best_by_asset[entry["asset_id"]] = (preference, group, _image_order_key(raw_img), entry, is_app)

    surviving = list(best_by_asset.values())
    group_positions = {}
    for preference, group, _, _, _ in surviving:
        pos = preference[-2:]
        group_positions[group] = min(pos, group_positions.get(group, pos))
    surviving.sort(key=lambda item: (group_positions[item[1]], item[1], item[2], item[0][-2:], item[3]["asset_id"]))
    if max_images is None:
        max_images = 8
        if any(item[4] for item in surviving):
            max_images = 16
    return [item[3] for item in surviving[:max(0, max_images)]]


def extract_page_numbers(business_metadata: dict) -> list:
    """Collect sorted unique 1-based page numbers from citation or provenance metadata."""
    if not isinstance(business_metadata, dict):
        return []
    pages = set()
    cit_meta = business_metadata.get("citation")
    if isinstance(cit_meta, dict) and isinstance(cit_meta.get("page_numbers"), list):
        for p in cit_meta["page_numbers"]:
            if type(p) is int and p > 0:
                pages.add(p)
    if not pages:
        prov = _as_dict(business_metadata.get("provenance"))
        locs = prov.get("locations")
        if isinstance(locs, list):
            for loc in locs:
                if not isinstance(loc, dict):
                    continue
                p_num, p_idx = loc.get("page_number"), loc.get("page_index")
                if type(p_num) is int and p_num > 0:
                    pages.add(p_num)
                elif type(p_idx) is int and p_idx >= 0:
                    pages.add(p_idx + 1)
    return sorted(pages)


def extract_document_name(source: str, business_metadata: dict) -> str:
    """Resolve human-readable document name without extension when metadata omits it."""
    if isinstance(business_metadata, dict):
        doc_name = str(business_metadata.get("document_name") or "").strip()
        if doc_name:
            return doc_name
    clean = str(source or "").replace("\\", "/").rsplit("/", 1)[-1].strip()
    if "." in clean:
        return clean.rsplit(".", 1)[0]
    return clean


def build_pdf_url(source: str, page_numbers: list, version="") -> str:
    """Build browser-ready inline PDF URL with #page=N anchor for PDF sources."""
    clean = str(source or "").replace("\\", "/").strip().lstrip("/")
    if not clean or not clean.lower().endswith(".pdf"):
        return ""
    url = "/api/documents/pdf?source=" + quote(clean, safe="")
    if is_document_version(version):
        url += "&version=" + version
    if isinstance(page_numbers, list) and page_numbers and type(page_numbers[0]) is int and page_numbers[0] > 0:
        url = url + "#page=" + str(page_numbers[0])
    return url


def format_citation_excerpt(chunk: dict, max_chars: int = 4000) -> str:
    """Return literal chunk text or markdown table fallback, bounded to max_chars."""
    if not isinstance(chunk, dict):
        return ""
    text = str(chunk.get("content") or "").strip()
    if not text:
        table_data = chunk.get("table_data")
        rows = []
        if isinstance(table_data, dict):
            if isinstance(table_data.get("grid"), list):
                rows = table_data["grid"]
            else:
                if isinstance(table_data.get("header_grid"), list):
                    rows.extend(table_data["header_grid"])
                if isinstance(table_data.get("rows"), list):
                    rows.extend(table_data["rows"])
        elif isinstance(table_data, list):
            rows = table_data
        md_lines = []
        for idx, row in enumerate(rows):
            if not isinstance(row, (list, tuple)) or not row:
                continue
            cells = [str(cell).replace("|", "\\|").replace("\n", " ").strip() for cell in row]
            md_lines.append("| " + " | ".join(cells) + " |")
            if idx == 0:
                md_lines.append("| " + " | ".join(["---"] * len(cells)) + " |")
        text = "\n".join(md_lines).strip()

    if len(text) > max_chars:
        cutoff = text.rfind(" ", max(0, max_chars - 120), max_chars)
        if cutoff > max_chars // 2:
            return text[:cutoff].rstrip() + "..."
        return text[:max_chars].rstrip() + "..."
    return text


def extract_file_type(source: str, business_metadata: dict) -> str:
    """Resolve normalized file extension type (pdf, docx, xlsx) without leading dot."""
    clean_src = str(source or "").strip().lower()
    for ext in ("pdf", "docx", "xlsx"):
        if clean_src.endswith("." + ext):
            return ext
    if isinstance(business_metadata, dict):
        meta_ft = str(business_metadata.get("file_type") or "").strip().lower().removeprefix(".")
        if meta_ft in ("pdf", "docx", "xlsx"):
            return meta_ft
    return ""


def extract_citation_provenance(business_metadata: dict) -> dict:
    """Extract compact, frontend-safe location anchors from chunk business_metadata."""
    if not isinstance(business_metadata, dict):
        return {}
    prov = _as_dict(business_metadata.get("provenance"))
    allowed_loc_keys = (
        "part", "xpath", "region", "parent_cell", "sheet_name", "cell_range",
        "source_row", "page_number", "page_index", "page_asset_sha256",
    )
    compact_locs = []
    if isinstance(prov.get("locations"), list):
        for loc in prov["locations"][:24]:
            if isinstance(loc, dict):
                cleaned = {k: loc[k] for k in allowed_loc_keys if k in loc and loc[k] is not None and loc[k] != ""}
                if cleaned:
                    compact_locs.append(cleaned)
    compact_spans = []
    if isinstance(prov.get("source_spans"), list):
        for sp in prov["source_spans"][:12]:
            if isinstance(sp, dict):
                sp_entry = {k: sp[k] for k in ("start", "end", "chunk_start", "chunk_end") if type(sp.get(k)) is int}
                if sp_entry:
                    compact_spans.append(sp_entry)
    out = {}
    if prov.get("method"):
        out["method"] = str(prov["method"])
    if compact_locs:
        out["locations"] = compact_locs
    if compact_spans:
        out["source_spans"] = compact_spans
    if business_metadata.get("excel_table_id"):
        out["excel_table_id"] = str(business_metadata["excel_table_id"])
    return out


def enrich_citations(citations: list, retrieved_chunks: list, cited_images: list, status: str) -> list:
    """Attach source document metadata, page numbers, original excerpt, and images to citations."""
    if status == "BLOCKED" or not citations:
        return []
    by_chunk_id, by_source_section, images_by_label = {}, {}, {}
    if isinstance(retrieved_chunks, list):
        for chunk in retrieved_chunks:
            if not isinstance(chunk, dict):
                continue
            cid = str(chunk.get("chunk_id") or "")
            if cid:
                by_chunk_id.setdefault(cid, chunk)
            src = str(chunk.get("source") or "")
            if src:
                by_source_section.setdefault((src, str(chunk.get("section_title") or "")), chunk)
    if isinstance(cited_images, list):
        for img in cited_images:
            if isinstance(img, dict) and img.get("citation_label"):
                images_by_label.setdefault(str(img["citation_label"]), []).append(img)

    enriched = []
    for item in citations:
        if not isinstance(item, dict):
            continue
        cid, src, sec = str(item.get("chunk_id") or ""), str(item.get("source") or ""), str(item.get("section_title") or "")
        chunk = by_chunk_id.get(cid)
        if chunk is None and src:
            chunk = by_source_section.get((src, sec))
        if chunk is None:
            chunk = {}
        meta = _as_dict(chunk.get("business_metadata"))
        enriched_item = dict(item)
        pages = extract_page_numbers(meta)
        enriched_item["document_name"] = extract_document_name(src, meta)
        enriched_item["file_type"] = extract_file_type(src, meta)
        if meta.get("source_url"):
            enriched_item["source_url"] = meta["source_url"]
        quality = _as_dict(meta.get("quality"))
        if quality.get("ocr_uncertain_pages"):
            enriched_item["ocr_uncertain_pages"] = list(quality["ocr_uncertain_pages"])
        if quality.get("ocr_uncertain_images"):
            enriched_item["ocr_uncertain_images"] = True
        enriched_item["page_numbers"] = pages
        excel_cit = meta.get("citation")
        if isinstance(excel_cit, dict) and excel_cit.get("sheet_name"):
            enriched_item["sheet_name"] = excel_cit["sheet_name"]
            enriched_item["cell_ranges"] = excel_cit.get("cell_ranges", [])
        enriched_item["pdf_url"] = build_pdf_url(src, pages, enriched_item.get("document_version", ""))
        enriched_item["chunk_type"] = str(chunk.get("chunk_type") or "text")
        enriched_item["excerpt"] = format_citation_excerpt(chunk)
        prov_summary = extract_citation_provenance(meta)
        if prov_summary:
            enriched_item["provenance"] = prov_summary
        chunk_imgs = _extract_chunk_images(item, chunk)
        if chunk_imgs:
            enriched_item["images"] = chunk_imgs
        else:
            enriched_item["images"] = list(images_by_label.get(str(item.get("label") or ""), []))
        enriched.append(enriched_item)
    return enriched
