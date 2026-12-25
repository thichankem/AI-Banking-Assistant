"""Associate images with literal surrounding text; never inspect image pixels."""
import hashlib

from agent_banking.config.settings import settings

_IMAGE_CFG = settings.get("chunking.enrichment.image_context")
_TRANSIENT_IMAGE_FIELDS = tuple(settings.get("chunking.rules.enrichment_rules.transient_image_fields"))

IMAGE_POLICY = _IMAGE_CFG["policy"]
CONTEXT_UNAVAILABLE = _IMAGE_CFG["context_unavailable_status"]
RESOLVED_IMAGE_STATUSES = tuple(_IMAGE_CFG["resolved_statuses"])
_DEFAULT_RADIUS = _IMAGE_CFG["default_radius"]


def source_text(block):
    """Extract plain text representation of a paragraph, heading, caption, or table block."""
    if block.get("type") == "table":
        grid = block.get("grid")
        if grid is None:
            grid = block.get("table_data", {}).get("grid", [])
        return "\n".join(" | ".join(str(cell) for cell in row) for row in grid)
    if block.get("type") in ("paragraph", "heading", "caption"):
        return block.get("text", "")
    return ""


def region_key(block):
    """Normalize a block's provenance region, collapsing body variants to 'body'."""
    region = block.get("provenance", {}).get("region", "body")
    if not isinstance(region, str) or region.startswith("body"):
        return "body"
    return region


def surrounding_sources(ir, image_index, radius=_DEFAULT_RADIUS):
    """Native neighbors and source-authored annotations, per image occurrence.

    Identical image bytes in different sections do not share an assessment.
    Header/footer and note regions never borrow unrelated body paragraphs.
    """
    blocks = ir["blocks"]
    image = blocks[image_index]
    region = region_key(image)
    candidates = []
    caption_ids = {relation["from"] for relation in ir["relations"]
                   if relation["to"] == image["id"] and relation["type"] == "caption_of"}
    positions = set(range(max(0, image_index - radius), min(len(blocks), image_index + radius + 1)))
    if caption_ids:
        positions.update(index for index, block in enumerate(blocks) if block["id"] in caption_ids)
    for index in range(image_index - 1, -1, -1):
        if region_key(blocks[index]) == region and blocks[index]["type"] == "heading":
            positions.add(index)
            break
    for index in sorted(positions):
        block = blocks[index]
        text = source_text(block)
        if not text.strip() or region_key(block) != region:
            continue
        candidates.append({"source_id": "s" + str(len(candidates)), "block_id": block["id"],
                           "type": block["type"], "distance": index - image_index,
                           "text": text, "location": block["provenance"],
                           "explicit_caption_for_image": block["id"] in caption_ids})
    if image["image"].get("title_source") == "decision_model":
        title_field = "source_title"
    else:
        title_field = "title"
    for field in ("caption", "alt_text", title_field):
        text = image["image"].get(field, "")
        if isinstance(text, str) and text.strip() and not any(item["text"] == text for item in candidates):
            candidates.append({"source_id": "s" + str(len(candidates)), "block_id": image["id"],
                               "type": "source_" + field, "source_attribute": field, "distance": 0,
                               "text": text, "location": image["provenance"]})
    return candidates


def validate_context_selection(result, candidates):
    """Verify that an image context selection has valid flags, reason, and verbatim quotes."""
    if not isinstance(result, dict) or not isinstance(result.get("include"), bool):
        raise ValueError("Image context decision requires boolean include")
    if not isinstance(result.get("reason"), str) or not result["reason"].strip():
        raise ValueError("Image context decision requires a reason")
    evidence = result.get("evidence")
    if not isinstance(evidence, list):
        raise ValueError("Image context evidence must be an array")
    if result["include"] != bool(evidence):
        raise ValueError("Include requires evidence; skip requires an empty evidence array")
    sources = {candidate["source_id"]: candidate for candidate in candidates}
    for item in evidence:
        if not isinstance(item, dict):
            raise ValueError("Image evidence must be an object")
        source_id = item.get("source_id")
        if isinstance(source_id, str):
            source = sources.get(source_id)
        else:
            source = None
        quote = item.get("quote")
        if source is None or not isinstance(quote, str) or not quote.strip() or quote not in source["text"]:
            raise ValueError("Image evidence must quote a supplied source verbatim")


def apply_context_selection(block, candidates, result, model):
    """Validate and apply selected surrounding text evidence onto an image block."""
    validate_context_selection(result, candidates)
    sources = {candidate["source_id"]: candidate for candidate in candidates}
    info = block["image"]
    # An old visual interpretation must never survive a policy migration.
    for field in _TRANSIENT_IMAGE_FIELDS:
        info.pop(field, None)
    evidence = []
    quotes = []
    for item in result["evidence"]:
        source = sources[item["source_id"]]
        quote = item["quote"]
        start = source["text"].find(quote)
        record = {"source_block_id": source["block_id"], "quote": quote,
                  "source_span": [start, start + len(quote)], "location": source["location"],
                  "source_text_sha256": hashlib.sha256(source["text"].encode("utf-8")).hexdigest()}
        if source.get("source_attribute"):
            record["source_attribute"] = source["source_attribute"]
        if record not in evidence:
            evidence.append(record)
        if quote not in quotes:
            quotes.append(quote)
    info.update({"image_policy": IMAGE_POLICY, "visual_content_read": False,
                 "text_context_assessed": True, "context_evidence": evidence,
                 "context_reason": result["reason"], "context_model": model,
                 "description": "\n\n".join(quotes), "status": "skipped_no_text_support"})
    block["text"] = ""
    if result["include"]:
        info["status"] = "text_context_supported"
        block["text"] = "\n\n".join(value for value in (info.get("native_text", ""), info["description"]) if value)


def excluded_image(block):
    """Return whether an image block is explicitly excluded for lacking text support."""
    info = block["image"]
    return (info.get("image_policy") == IMAGE_POLICY
            and ((info.get("status") == "skipped_no_text_support" and info.get("text_context_assessed") is True)
                 or (info.get("status") == CONTEXT_UNAVAILABLE and info.get("text_context_assessed") is False))
            and not info.get("context_evidence"))
