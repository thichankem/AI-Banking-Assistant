"""Extract PDF documents into the chunking intermediate representation."""
from copy import deepcopy
import hashlib
import math
from pathlib import Path

from agent_banking.config.settings import settings
from agent_banking.core.search_text import leading_step_number
from .layout import has_meaningful_layout
from .page_review import CloudOCRUnavailable, PdfVisualReviewer

_PIPELINE = settings.get("chunking.pipeline")
_PDF_CFG = settings.get("chunking.extraction.pdf")
_FURN_CFG = _PDF_CFG["furniture"]
_PDF_RULES = settings.get("chunking.rules.pdf")
_PUB_RULES = settings.get("chunking.rules.publication")
_FURNITURE_PREFIXES = tuple(_PDF_RULES["furniture_prefixes"])
_NON_FURNITURE_PREFIXES = tuple(_PDF_RULES["non_furniture_prefixes"])
_MIN_DPI = _PIPELINE["min_dpi"]
_MAX_DPI = _PIPELINE["max_dpi"]
_DOC_ID_HEX_LEN = _PUB_RULES["document_id_hex_length"]
_PREFIX_HEX_LEN = _PUB_RULES["prefix_hash_length"]


class PartialOCRNotImproved(Exception):
    """A maintenance read did not improve on the published page coverage."""


class PdfExtractor:
    """Extract PDF documents into IR blocks using native text and/or cloud OCR."""

    def __init__(self, asset_dir, cache, vision_client=None, review_client=None,
                 dpi=_PIPELINE["dpi"], max_pages=_PIPELINE["max_pdf_pages"],
                 max_page_pixels=_PIPELINE["max_page_pixels"], use_decision=True, *, search_language="vi", workers=1,
                 review_incomplete=False, previous_partial_pages=0, review_page_indexes=None, native_text_first=None):
        """Validate PDF extraction limits and configure native-text and OCR options."""
        if isinstance(dpi, bool) or not isinstance(dpi, int) or not _MIN_DPI <= dpi <= _MAX_DPI or isinstance(max_pages, bool) or not isinstance(max_pages, int) or max_pages < 1:
            raise ValueError("PDF limits require " + str(_MIN_DPI) + ".." + str(_MAX_DPI) + " DPI and positive max_pages")
        if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
            raise ValueError("workers must be a positive integer")
        self.asset_dir = Path(asset_dir)
        self.cache = cache
        self.vision_client = vision_client
        self.review_client = review_client
        self.dpi = dpi
        self.max_pages = max_pages
        if isinstance(max_page_pixels, bool) or not isinstance(max_page_pixels, int) or max_page_pixels < 1:
            raise ValueError("PDF pixel limit must be positive")
        self.max_page_pixels = max_page_pixels
        self.use_decision = use_decision
        self.search_language = search_language
        self.workers = workers
        self.review_incomplete = review_incomplete
        self.previous_partial_pages = previous_partial_pages
        self.review_page_indexes = review_page_indexes
        if native_text_first is None:
            env_flag = settings.env("CHUNKING_PDF_NATIVE_TEXT_FIRST", "").strip().lower()
            if env_flag in ("true", "1"):
                native_text_first = True
            elif env_flag in ("false", "0"):
                native_text_first = False
            else:
                native_text_first = bool(_PDF_CFG.get("native_text_first", False))
        self.native_text_first = bool(native_text_first)

    def extract(self, source, source_name):
        """Extract a PDF byte payload or file path into a structured document IR."""
        import pymupdf

        data = source
        if not isinstance(data, (bytes, bytearray)):
            data = Path(source).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        identity = str(source_name).replace("\\", "/")
        document_id = hashlib.sha256(identity.encode()).hexdigest()[:_DOC_ID_HEX_LEN]
        ir = {"version": _PIPELINE["schema_version"], "document_id": document_id, "document_version": digest,
              "source": identity, "blocks": [], "units": [], "assets": {}, "warnings": [], "relations": [],
              "profile": _PIPELINE["profile"], "page_reviews": [], "search_language": self.search_language}
        with pymupdf.open(stream=data, filetype="pdf") as document:
            if document.needs_pass:
                raise ValueError("Encrypted PDF requires decryption before ingestion")
            if len(document) > self.max_pages:
                raise ValueError("PDF exceeds configured page limit; no partial ingestion")
            ir["extraction_method"] = "pdf_cloud_ocr"
            ir["visual_policy"] = "pdf_cloud_ocr"
            page_count = len(document)
            native_layouts = {}
            if self.native_text_first:
                from .native_text import native_page, page_requires_scan

                for page_index in range(page_count):
                    page = document[page_index]
                    if page.get_image_info():
                        continue
                    native = native_page(page, {})
                    if native and not page_requires_scan(page, native):
                        native_layouts[page_index] = (native, page.rotation)

            ocr_indices = [idx for idx in range(page_count) if idx not in native_layouts]
            if self.native_text_first and page_count > 0 and not ocr_indices:
                ir["extraction_method"] = "pdf_native_text"
                ir["visual_policy"] = "pdf_native_text"

            ocr_map = {}
            failed_pages = []
            if ocr_indices:
                for outcome in self._page_outcomes(ir, document, page_indices=ocr_indices):
                    page_index, sha, rotation, layout, error = outcome
                    ocr_map[page_index] = (sha, rotation, layout, error)

            for page_index in range(page_count):
                if page_index in native_layouts:
                    native_elements, rotation = native_layouts[page_index]
                    ir["page_reviews"].append({
                        "page_index": page_index, "verdict": "accepted", "method": "pdf_native_text",
                        "content": "text", "incomplete": False, "native_elements": len(native_elements),
                    })
                    for element in native_elements:
                        self._append_native(ir, element, page_index, rotation)
                    continue
                sha, rotation, layout, error = ocr_map[page_index]
                if error is not None:
                    error.pdf_page_number = page_index + 1
                    failed_pages.append(error)
                    ir["page_reviews"].append({
                        "page_index": page_index, "method": "pdf_cloud_ocr",
                        "content": "unavailable", "issues": ["ocr_unavailable"], "error": str(error),
                        "render_sha256": sha,
                    })
                    continue
                if has_meaningful_layout(layout):
                    content = "text"
                elif layout["review"].get("non_text_only") is True:
                    content = "non_text_only"
                else:
                    content = "blank"
                ir["page_reviews"].append({"page_index": page_index, **layout["visual_review"], "method": "pdf_cloud_ocr",
                                           "content": content, "render_sha256": sha,
                                           "region_audit": layout.get("region_audit", [])})
                for element in layout["elements"]:
                    self._append(ir, element, page_index, sha, rotation)
            pages_requiring_ocr = len(ocr_indices)
            ocr_statistics = {
                "source_pages": page_count,
                "native_text_pages": len(native_layouts),
                "pages_requiring_ocr": pages_requiring_ocr,
                "ocr_pages_processed": pages_requiring_ocr - len(failed_pages),
                "ocr_partial_pages": sum(review.get("incomplete") is True for review in ir["page_reviews"]),
                "ocr_failed_pages": len(failed_pages),
                "ocr_failed_page_numbers": [error.pdf_page_number for error in failed_pages],
            }
            if self.previous_partial_pages and (failed_pages or ocr_statistics["ocr_partial_pages"] >= self.previous_partial_pages):
                raise PartialOCRNotImproved
            if failed_pages and not ir["blocks"]:
                failed_pages[0].pdf_ocr_statistics = ocr_statistics
                raise failed_pages[0]
            _mark_pdf_furniture(ir, page_count)
            if self.use_decision:
                from ...enrichment.decisions.engine import decide_continued_tables
                from ..docx.extractor import apply_typography_hierarchy, link_visual_captions
                apply_typography_hierarchy(ir, cache=self.cache)
                link_visual_captions(ir, cache=self.cache)
                decide_continued_tables(ir, cache=self.cache)
            ir["statistics"] = {
                "pages": page_count, "blocks": len(ir["blocks"]), "units": len(ir["units"]),
                **ocr_statistics,
                "pdf_processing_mode": ir["visual_policy"],
                "tables": sum(block["type"] == "table" for block in ir["blocks"]),
            }
        return ir

    def _page_outcomes(self, ir, document, page_indices=None):
        """Render PDF pages in worker-sized batches and run cloud OCR in parallel."""
        from ...models.text_client import ordered_parallel

        def process_rendered(item):
            """Run cloud OCR for a single rendered page tuple."""
            page_index, pixels, width, height, sha, rotation = item
            return self._read_rendered_page(pixels, width, height, sha, page_index, rotation)

        if page_indices is None:
            targets = list(range(len(document)))
        else:
            targets = list(page_indices)
        # Rendering uses one PyMuPDF document on this thread. Keep only one
        # batch of page images in memory while the cloud requests run.
        for start in range(0, len(targets), self.workers):
            stop = min(start + self.workers, len(targets))
            rendered = [self._render_page(ir, document[index], index) for index in targets[start:stop]]
            yield from ordered_parallel(process_rendered, rendered, len(rendered))
            del rendered

    def _render_page(self, ir, page, page_index):
        """Render one PDF page to PNG, persist its asset and visual crops, and return metadata."""
        import pymupdf

        expected_pixels = math.ceil(page.rect.width * self.dpi / 72) * math.ceil(page.rect.height * self.dpi / 72)
        if expected_pixels > self.max_page_pixels:
            raise ValueError("PDF page exceeds configured render pixel limit; no partial ingestion")
        pixmap = page.get_pixmap(dpi=self.dpi, colorspace=pymupdf.csRGB, alpha=False, annots=False)
        pixels = pixmap.tobytes("png")
        sha = hashlib.sha256(pixels).hexdigest()
        path = self.asset_dir / (sha + ".png")
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            from agent_banking.chunking.publication_io import atomic_bytes
            atomic_bytes(path, pixels)
        asset = ir["assets"].setdefault(sha, {
            "path": str(path.resolve()), "sha256": sha, "kind": "page", "page_index": page_index,
            "page_indices": [], "width": pixmap.width, "height": pixmap.height,
        })
        asset["page_indices"].append(page_index)
        from .visual_cropper import extract_page_visual_crops

        for crop in extract_page_visual_crops(
            pixels, page_index, sha, self.asset_dir, source_name=ir.get("source", "")
        ):
            ir["assets"].setdefault(crop["sha256"], crop)
        return page_index, pixels, pixmap.width, pixmap.height, sha, page.rotation

    def _read_rendered_page(self, pixels, width, height, sha, page_index, rotation):
        """Invoke cloud visual review for a rendered page and attach error context on failure."""
        try:
            reader = PdfVisualReviewer(self.asset_dir, self.cache, self.vision_client, self.review_client, self.use_decision)
            review_page = self.review_incomplete and (self.review_page_indexes is None or page_index in self.review_page_indexes)
            layout = reader.read(pixels, [], width, height, review_incomplete=review_page, prefer_halves=review_page)
            return page_index, sha, rotation, layout, None
        except CloudOCRUnavailable as error:
            error.pdf_render_sha256 = sha
            return page_index, sha, rotation, None, error
        except (OSError, RuntimeError, ValueError) as error:
            error.pdf_render_sha256 = sha
            error.pdf_page_number = page_index + 1
            raise

    def _append_native(self, ir, element, page, rotation):
        """Append a natively extracted text or table element and its units to the IR."""
        identifier = ir["document_id"] + ":v" + ir["document_version"][:_PREFIX_HEX_LEN] + ":b" + str(len(ir["blocks"]))
        kind = element["type"]
        if kind == "table":
            granularity = "table"
        else:
            granularity = "block"
        block = {"id": identifier, "type": kind, "text": element.get("text", ""), "order": len(ir["blocks"]),
                 "provenance": {"page_index": page, "page_number": page + 1, "region": "body",
                                "bbox": element["bbox"], "coordinate_system": "normalized_page",
                                "bbox_granularity": granularity,
                                "order_evidence": element.get("order_evidence", "native_reading_order"),
                                "rotation": rotation,
                                "method": "pdf_native_text"}}
        if element.get("native_font_size"):
            block["typography"] = {"font_size": element["native_font_size"]}
        if kind == "heading" and "level" in element:
            block["level"] = element["level"]
        if kind == "table":
            table = deepcopy(element["table_data"])
            table["table_id"] = identifier
            table["grid"] = table["header_grid"] + table["rows"]
            table["header_detection"] = "native_vector_grid"
            block["table_data"] = table
            for row_index, row in enumerate(table["grid"]):
                for column, value in enumerate(row):
                    self._unit(ir, block, value, {"row": row_index, "column": column})
        else:
            self._unit(ir, block, block["text"], {})
        ir["blocks"].append(block)

    def _append(self, ir, element, page, sha, rotation):
        """Append a cloud-OCR element, provenance metadata, and units to the IR."""
        identifier = ir["document_id"] + ":v" + ir["document_version"][:_PREFIX_HEX_LEN] + ":b" + str(len(ir["blocks"]))
        kind = element["type"]
        block = {"id": identifier, "type": kind, "text": element.get("text", ""), "order": len(ir["blocks"]),
                 "provenance": {"page_index": page, "page_number": page + 1, "region": "body",
                                "bbox": element["bbox"], "coordinate_system": "normalized_rendered_page",
                                "bbox_granularity": element.get("bbox_granularity", "region"),
                                "order_evidence": element.get("order_evidence", "visual_reading_order"),
                                "rotation": rotation,
                                "method": "pdf_cloud_ocr", "page_asset_sha256": sha}}
        if element.get("typography"):
            block["typography"] = deepcopy(element["typography"])
        if element.get("representation"):
            block["provenance"]["representation"] = element["representation"]
            block["provenance"]["region_pixel_box"] = element["region_pixel_box"]
            block["provenance"]["region_pixel_path"] = element.get("region_pixel_path", [element["region_pixel_box"]])
        if kind == "heading":
            block["level"] = element["level"]
        if kind == "table":
            table = deepcopy(element["table_data"])
            table["table_id"] = identifier
            table["grid"] = table["header_grid"] + table["rows"]
            table["header_detection"] = "visual_model_review"
            block["table_data"] = table
            if element.get("table_schema_repair"):
                block["table_schema_repair"] = deepcopy(element["table_schema_repair"])
            for row_index, row in enumerate(table["grid"]):
                for column, value in enumerate(row):
                    self._unit(ir, block, value, {"row": row_index, "column": column})
        else:
            self._unit(ir, block, block["text"], {})
        ir["blocks"].append(block)

    def _unit(self, ir, block, text, location):
        """Append a non-empty text unit linked to a block at the given location."""
        if text.strip():
            ir["units"].append({"id": block["id"] + ":u" + str(len(ir["units"])),
                                "block_id": block["id"], "text": text, **location})


def _is_explicit_page_label(text, page_index, page_count, *, allow_bare=True):
    """Return whether text matches an explicit page-number label for the given page."""
    clean = " ".join(str(text).split()).casefold().strip("-–—|()[] ")
    if not clean or len(clean) > _FURN_CFG["max_page_label_len"]:
        return False
    for prefix in _FURNITURE_PREFIXES:
        if clean.startswith(prefix):
            parts = [part.strip() for part in clean[len(prefix):].split("/")]
            if len(parts) not in (1, 2) or not all(part.isdecimal() for part in parts):
                return False
            if int(parts[0]) not in (page_index, page_index + 1):
                return False
            return len(parts) == 1 or int(parts[1]) >= int(parts[0])
    if allow_bare and "/" in clean:
        parts = [part.strip() for part in clean.split("/")]
        return (len(parts) == 2 and all(part.isdecimal() for part in parts)
                and int(parts[0]) == page_index + 1 and int(parts[1]) == page_count)
    return False


def _mark_pdf_furniture(ir, page_count):
    """Mark unambiguous cross-page running headers/footers/page_numbers as furniture."""
    if page_count < 2:
        return
    by_page = {}
    for block in ir["blocks"]:
        page_index = block.get("provenance", {}).get("page_index")
        if page_index is not None:
            by_page.setdefault(page_index, []).append(block)
    candidates = []
    signature_pages = {}
    max_words = _FURN_CFG["max_words"]
    top_bbox = _FURN_CFG["top_bbox_threshold"]
    bottom_bbox = _FURN_CFG["bottom_bbox_threshold"]
    top_pos = _FURN_CFG["top_pos_limit"]
    bottom_offset = _FURN_CFG["bottom_pos_offset"]
    min_repeat_pages = _FURN_CFG["min_repeat_pages"]
    for page_index, page_blocks in by_page.items():
        total = len(page_blocks)
        for pos, block in enumerate(page_blocks):
            if block["type"] == "table":
                continue
            text = block.get("text", "").strip()
            if not text or len(text.split()) > max_words:
                continue
            prov = block["provenance"]
            bbox = prov.get("bbox", [0, 0, 1, 1])
            has_box = prov.get("bbox_granularity") != "page"
            if has_box:
                at_top = bbox[3] <= top_bbox
                at_bottom = bbox[1] >= bottom_bbox
            else:
                at_top = pos < top_pos
                at_bottom = pos >= max(0, total - bottom_offset)
            if not (at_top or at_bottom):
                continue
            if _is_explicit_page_label(text, page_index, page_count, allow_bare=at_bottom):
                prov["region"] = "furniture:page_number"
                block.pop("level", None)
                block["type"] = "paragraph"
                continue
            if page_count >= min_repeat_pages:
                band = "top"
                if at_bottom and not at_top:
                    band = "bottom"
                sig = (band, " ".join(text.casefold().split()))
                if not sig[1].startswith(_NON_FURNITURE_PREFIXES) and leading_step_number(text) is None:
                    candidates.append((block, page_index, sig))
                    signature_pages.setdefault(sig, set()).add(page_index)
    min_repeat = max(min_repeat_pages, int(page_count * _FURN_CFG["min_repeat_ratio"] + _FURN_CFG["repeat_round_up"]))
    for block, _page_index, sig in candidates:
        if len(signature_pages.get(sig, ())) >= min_repeat:
            if sig[0] == "top":
                block["provenance"]["region"] = "furniture:running_header"
            else:
                block["provenance"]["region"] = "furniture:running_footer"
            block.pop("level", None)
            block["type"] = "paragraph"
