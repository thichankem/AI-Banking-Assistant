"""UI layout tree validation and sanitization for exported visualization files."""

from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StringConstraints

_IDENT_FIRST = set("abcdefghijklmnopqrstuvwxyz")
_IDENT_REST = set("abcdefghijklmnopqrstuvwxyz0123456789_")


def check_identifier(value: str) -> str:
    """Validate a lowercase alphanumeric/underscore identifier of 1 to 24 chars."""
    if not (1 <= len(value) <= 24) or value[0] not in _IDENT_FIRST or any(ch not in _IDENT_REST for ch in value[1:]):
        raise ValueError("Invalid identifier")
    return value


BlockKind = Literal[
    "column", "row", "grid", "heading", "text", "input", "result",
    "formulas", "assumptions", "reset", "chart", "diagram", "table",
]
_CONTAINERS = {"column", "row", "grid"}


class LayoutBlock(BaseModel):
    """Strict Pydantic schema representing a node in a visual layout tree."""
    model_config = ConfigDict(strict=True, extra="forbid")
    type: BlockKind
    children: list["LayoutBlock"] = Field(default_factory=list, max_length=12)
    columns: Annotated[int, Field(ge=1, le=4)] | None = None
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=180)] | None = None
    ref: Annotated[str, Field(min_length=1, max_length=24), AfterValidator(check_identifier)] | None = None
    tone: Literal["plain", "card", "accent"] = "plain"


def check_layout(
    layout: LayoutBlock | None, allowed: set[tuple], required: set[tuple], guard=None
):
    """Validate layout nesting, container rules, allowed refs, and required blocks."""
    if layout is None:
        return  # Previously saved artifacts still have a compatible renderer.
    pending = [(layout, 1)]
    used = set()
    count = 0
    while pending:
        block, depth = pending.pop()
        count += 1
        if count > 40 or depth > 6:
            raise ValueError("Layout is too large or deeply nested")
        if block.text is not None and guard is not None:
            guard(block.text)
        if block.type in _CONTAINERS:
            if not block.children or block.ref is not None or block.text is not None:
                raise ValueError("A layout container requires children")
            if block.columns is not None and block.type != "grid":
                raise ValueError("Only grid blocks accept columns")
            pending.extend((child, depth + 1) for child in block.children)
            continue
        if block.children or block.columns is not None:
            raise ValueError("Leaf blocks cannot contain other blocks")
        if block.type in ("heading", "text"):
            if block.text is None or block.ref is not None:
                raise ValueError("Text blocks need text without a reference")
            continue
        if block.type not in ("input", "result") and block.ref == block.type:
            ref = None
        else:
            ref = block.ref
        key = (block.type, ref)
        if key not in allowed or key in used:
            raise ValueError("Unknown or repeated layout reference")
        used.add(key)
    if not required <= used:
        raise ValueError("Layout is missing a declared control or renderer")


_SIMULATOR_INPUT_FIELDS = ("id", "label", "unit", "value", "min", "max", "step", "whole", "control")
_SIMULATOR_CALC_FIELDS = ("id", "label", "unit", "op", "args", "show", "decimals")
_LAYOUT_BLOCK_FIELDS = ("type", "children", "columns", "text", "ref", "tone")
_CONTAINER_BLOCK_TYPES = ("column", "row", "grid")
_LAYOUT_TEXT_MAX = 180
_LAYOUT_REF_MAX = 24

_SIMULATOR_OP_ALIASES = {
    "add": "add", "subtract": "subtract", "sub": "subtract",
    "multiply": "multiply", "mul": "multiply", "mult": "multiply",
    "divide": "divide", "div": "divide", "power": "power", "pow": "power",
    "min": "min", "max": "max", "pmt": "pmt", "declining_interest": "declining_interest",
}
_MERMAID_EXPECTED_HEADERS = {
    "sequence": "sequenceDiagram", "class": "classDiagram", "er": "erDiagram",
    "mindmap": "mindmap", "architecture": "architecture-beta",
}


def _strip_unsafe_chars(value: str) -> str:
    """Replace ASCII control and Unicode bidi-override characters with spaces."""
    chars = []
    for ch in value:
        code = ord(ch)
        if code < 0x20 or code == 0x7F or 0x202A <= code <= 0x202E or 0x2066 <= code <= 0x2069:
            chars.append(" ")
        else:
            chars.append(ch)
    return "".join(chars)


def _fold_layout_children(children: list) -> list:
    """Group overflow layout children (>12) into column sub-containers without dropping controls."""
    if len(children) <= 12:
        return children
    folded = list(children[:10])
    idx = 10
    while idx < len(children) and len(folded) < 12:
        folded.append({"type": "column", "children": list(children[idx:idx + 10])})
        idx += 10
    return folded


def sanitize_visual_label(value: str, max_len: int = 90) -> str:
    """Remove angle brackets, backticks, and control chars that fail visual label checks."""
    text = str(value or "").replace(">=", " at least ").replace("<=", " at most ")
    text = text.replace(">", " over ").replace("<", " under ").replace("`", "")
    cleaned = " ".join(_strip_unsafe_chars(text).split())
    if len(cleaned) > max_len:
        if max_len > 3:
            cleaned = cleaned[:max_len - 3].rstrip() + "..."
        else:
            cleaned = cleaned[:max_len]
    return cleaned


def sanitize_layout_block(block, result_tones=None):
    """Strip disallowed non-grid 'columns', out-of-range text, and null optional keys from layout blocks."""
    if not isinstance(block, dict):
        return block
    btype = block.get("type")
    cleaned = {}
    for key, val in block.items():
        if val is None or key not in _LAYOUT_BLOCK_FIELDS:
            continue
        if key == "columns":
            if btype != "grid" or isinstance(val, bool) or not isinstance(val, int):
                continue
            val = max(1, min(4, val))
        elif key == "text" and isinstance(val, str):
            val = sanitize_visual_label(val, _LAYOUT_TEXT_MAX)
            if not val:
                continue
        elif key == "ref" and isinstance(val, str):
            val = val.strip()[:_LAYOUT_REF_MAX]
            if not val:
                continue
        elif key == "tone" and val not in ("plain", "card", "accent"):
            continue
        elif key == "children" and isinstance(val, list):
            sanitized_children = [sanitize_layout_block(child, result_tones) for child in val]
            if btype not in _CONTAINER_BLOCK_TYPES and not sanitized_children:
                continue
            val = _fold_layout_children(sanitized_children)
        cleaned[key] = val
    if btype == "result" and result_tones:
        ref_id = cleaned.get("ref")
        if isinstance(ref_id, str) and ref_id in result_tones and cleaned.get("tone", "plain") == "plain":
            cleaned["tone"] = result_tones[ref_id]
    return cleaned


def ensure_layout_completeness(artifact: dict, result_tones: dict) -> None:
    """Append missing declared controls/renderers into a container layout without dropping blocks."""
    layout = artifact.get("layout")
    if not isinstance(layout, dict) or layout.get("type") not in _CONTAINER_BLOCK_TYPES:
        return
    used_refs = set()
    stack = [layout]
    while stack:
        node = stack.pop()
        if not isinstance(node, dict):
            continue
        ntype = node.get("type")
        if ntype in _CONTAINER_BLOCK_TYPES:
            if isinstance(node.get("children"), list):
                stack.extend(node["children"])
            continue
        ref = node.get("ref")
        if ntype not in ("input", "result") and ref == ntype:
            ref = None
        if ntype:
            used_refs.add((ntype, ref))

    missing_blocks = []
    engine = artifact.get("engine")
    if engine == "simulator" and isinstance(artifact.get("inputs"), list) and isinstance(artifact.get("calculations"), list):
        for inp in artifact["inputs"]:
            if isinstance(inp, dict) and isinstance(inp.get("id"), str) and ("input", inp["id"]) not in used_refs:
                missing_blocks.append({"type": "input", "ref": inp["id"]})
                used_refs.add(("input", inp["id"]))
        for calc in artifact["calculations"]:
            if (isinstance(calc, dict) and isinstance(calc.get("id"), str)
                    and calc.get("show", True) is not False and ("result", calc["id"]) not in used_refs):
                blk = {"type": "result", "ref": calc["id"]}
                if calc["id"] in result_tones:
                    blk["tone"] = result_tones[calc["id"]]
                missing_blocks.append(blk)
                used_refs.add(("result", calc["id"]))
    elif engine == "echarts" and ("chart", None) not in used_refs:
        missing_blocks.append({"type": "chart"})
    elif engine == "mermaid" and ("diagram", None) not in used_refs:
        missing_blocks.append({"type": "diagram"})

    if missing_blocks:
        existing = layout.get("children")
        base_children = []
        if isinstance(existing, list):
            base_children = list(existing)
        layout["children"] = _fold_layout_children(base_children + missing_blocks)


def sanitize_calculator_item(item: dict, allowed_fields: tuple[str, ...]) -> dict:
    """Drop unsupported keys and null optionals from simulator input or calculation dicts."""
    work_item = dict(item)
    if allowed_fields is _SIMULATOR_CALC_FIELDS and "args" not in work_item:
        if "a" in work_item and "b" in work_item:
            inferred_args = [work_item["a"], work_item["b"]]
            if "c" in work_item and work_item["c"] is not None:
                inferred_args.append(work_item["c"])
            work_item["args"] = inferred_args
        elif isinstance(work_item.get("operands"), list):
            work_item["args"] = work_item["operands"]
        elif isinstance(work_item.get("values"), list):
            work_item["args"] = work_item["values"]
    cleaned = {}
    for key, val in work_item.items():
        if key not in allowed_fields or val is None:
            continue
        if key == "decimals":
            if isinstance(val, bool) or not isinstance(val, int):
                continue
            val = max(0, min(4, val))
        elif key == "op" and allowed_fields is _SIMULATOR_CALC_FIELDS and isinstance(val, str):
            normalized_op = _SIMULATOR_OP_ALIASES.get(val.strip().lower())
            if normalized_op:
                val = normalized_op
        cleaned[key] = val
    if allowed_fields is _SIMULATOR_INPUT_FIELDS:
        min_v, max_v, val_v, step_v = cleaned.get("min"), cleaned.get("max"), cleaned.get("value"), cleaned.get("step")
        if type(min_v) in (int, float) and type(max_v) in (int, float) and type(val_v) in (int, float):
            if val_v > max_v:
                cleaned["max"] = val_v
            elif val_v < min_v and (min_v <= 0 or val_v > 0):
                cleaned["min"] = val_v
            cur_min, cur_max = cleaned["min"], cleaned["max"]
            if type(step_v) in (int, float) and cur_max > cur_min and step_v > (cur_max - cur_min):
                cleaned["step"] = cur_max - cur_min
    return cleaned


def sanitize_mermaid_source(source: str, kind: str) -> str:
    """Clean fenced blocks, comments, semicolons, backticks, and generic type brackets."""
    text = str(source or "").replace("\r\n", "\n").strip()
    fence = chr(96) * 3
    if text.startswith(fence):
        first_nl = text.find("\n")
        if first_nl >= 0:
            text = text[first_nl + 1:]
        if text.rstrip().endswith(fence):
            text = text.rstrip()[:-3].rstrip()
    text = text.replace("`", "'")
    cleaned_lines = []
    for raw_line in text.split("\n"):
        line = _strip_unsafe_chars(raw_line).rstrip()
        cmt_pos = line.find("%%")
        if cmt_pos >= 0:
            line = line[:cmt_pos].rstrip()
        if ";" in line:
            line = line.replace(";", ",")
        stripped = line.strip()
        if not stripped or stripped == "---":
            continue
        if stripped.startswith("<<") and stripped.endswith(">>") and not stripped.startswith("<<--"):
            inner = stripped[2:-2].strip()
            if inner:
                line = line[:len(line) - len(line.lstrip())] + inner
        if "<" in line.lower():
            rebuilt = []
            idx_c, n_c = 0, len(line)
            while idx_c < n_c:
                if line[idx_c] == "<":
                    j_c = idx_c + 1
                    while j_c < n_c and line[j_c].isspace():
                        j_c += 1
                    is_unsafe = j_c < n_c and (line[j_c].lower() in ("!", "?", "/") or ("a" <= line[j_c].lower() <= "z"))
                    if is_unsafe:
                        close_gt = line.find(">", j_c)
                        if close_gt > j_c and (close_gt + 1 >= n_c or line[close_gt + 1] != ">"):
                            rebuilt.append("[" + line[idx_c + 1:close_gt] + "]")
                            idx_c = close_gt + 1
                            continue
                        rebuilt.append("(")
                        idx_c += 1
                        continue
                rebuilt.append(line[idx_c])
                idx_c += 1
            line = "".join(rebuilt)
        if len(line) > 180:
            line = line[:177].rstrip() + "..."
        cleaned_lines.append(line)
    expected_hdr = _MERMAID_EXPECTED_HEADERS.get(kind)
    if expected_hdr and cleaned_lines and cleaned_lines[0].strip() != expected_hdr:
        if any(tok in cleaned_lines[0].lower() for tok in ("sequence", "class", "erdiagram", "mindmap", "architecture")):
            cleaned_lines[0] = expected_hdr
        else:
            cleaned_lines.insert(0, expected_hdr)
    return "\n".join(cleaned_lines[:48])


def _sanitize_chart_labels(target: dict, result_tones: dict) -> dict:
    """Sanitize chart title, axis labels, and optional layout block labels."""
    out = dict(target)
    for key in ("title", "x_name"):
        if isinstance(out.get(key), str):
            out[key] = sanitize_visual_label(out[key], 90)
    if isinstance(out.get("config"), dict) and isinstance(out["config"].get("y_name"), str):
        out["config"] = {**out["config"], "y_name": sanitize_visual_label(out["config"]["y_name"], 90)}
    if isinstance(out.get("layout"), dict):
        out["layout"] = sanitize_layout_block(out["layout"], result_tones=result_tones)
    return out


def sanitize_presentation_arguments(arguments):
    """Normalize minor LLM layout/calculation quirks before schema and Pydantic validation."""
    if not isinstance(arguments, dict):
        return arguments
    if "artifact" not in arguments and arguments.get("engine") in ("echarts", "mermaid", "simulator"):
        arguments = {"artifact": dict(arguments)}
    artifact = arguments.get("artifact")
    if not isinstance(artifact, dict):
        return arguments
    if (
        artifact.get("engine") == "simulator"
        and bool(artifact.get("update_of"))
        and isinstance(artifact.get("defaults"), dict)
        and "inputs" not in artifact
    ):
        return {
            **arguments,
            "artifact": {
                "engine": "simulator",
                "update_of": artifact["update_of"],
                "defaults": {dk: dv for dk, dv in artifact["defaults"].items() if dv is not None},
            },
        }
    result_tones = {}
    if isinstance(artifact.get("calculations"), list):
        for calc in artifact["calculations"]:
            if isinstance(calc, dict) and isinstance(calc.get("id"), str) and calc.get("tone") in ("card", "accent"):
                result_tones[calc["id"]] = calc["tone"]

    clean_art = {}
    has_full_body = any(k in artifact for k in ("inputs", "presentation", "data", "source"))
    for key, val in artifact.items():
        if (val is None and key in ("update_of", "layout")) or (has_full_body and key in ("description", "operation", "defaults")):
            continue
        if key in ("inputs", "calculations") and isinstance(val, list):
            if key == "inputs":
                fields = _SIMULATOR_INPUT_FIELDS
            else:
                fields = _SIMULATOR_CALC_FIELDS
            sanitized_list = []
            for item in val:
                if isinstance(item, dict):
                    clean_item = sanitize_calculator_item(item, fields)
                    if isinstance(clean_item.get("label"), str):
                        clean_item["label"] = sanitize_visual_label(clean_item["label"], 90)
                    sanitized_list.append(clean_item)
                else:
                    sanitized_list.append(item)
            clean_art[key] = sanitized_list
        elif key == "layout" and isinstance(val, dict):
            clean_art[key] = sanitize_layout_block(val, result_tones=result_tones)
        else:
            clean_art[key] = val

    if isinstance(clean_art.get("title"), str):
        clean_art["title"] = sanitize_visual_label(clean_art["title"], 90)
    if clean_art.get("engine") == "echarts":
        clean_art = _sanitize_chart_labels(clean_art, result_tones)
        if isinstance(clean_art.get("x"), list):
            clean_x = []
            for xi in clean_art["x"]:
                if isinstance(xi, str):
                    clean_x.append(sanitize_visual_label(xi, 90))
                else:
                    clean_x.append(xi)
            if clean_art.get("kind") == "scatter" and any(isinstance(xv, str) for xv in clean_x):
                parsed_x = []
                all_x_numeric = bool(clean_x)
                for x_val in clean_x:
                    if type(x_val) in (int, float) and not isinstance(x_val, bool):
                        parsed_x.append(x_val)
                    elif isinstance(x_val, str):
                        try:
                            num_x = float(x_val.strip().replace(",", ".").split(maxsplit=1)[0])
                            if num_x.is_integer():
                                parsed_x.append(int(num_x))
                            else:
                                parsed_x.append(num_x)
                        except ValueError:
                            all_x_numeric = False
                            break
                    else:
                        all_x_numeric = False
                        break
                if all_x_numeric:
                    clean_x = parsed_x
            clean_art["x"] = clean_x
        if isinstance(clean_art.get("series"), list):
            clean_series = []
            for ser in clean_art["series"]:
                if isinstance(ser, dict) and isinstance(ser.get("name"), str):
                    clean_series.append({**ser, "name": sanitize_visual_label(ser["name"], 90)})
                else:
                    clean_series.append(ser)
            if (
                clean_art.get("kind") == "scatter" and len(clean_series) > 1 and isinstance(clean_art.get("x"), list)
                and all(isinstance(s, dict) and isinstance(s.get("values"), list) and s["values"] for s in clean_series)
                and sum(len(s["values"]) for s in clean_series) == len(clean_art["x"])
            ):
                merged_vals = [v for s in clean_series for v in s["values"]]
                merged_name = " / ".join(str(s.get("name") or "").strip() for s in clean_series if str(s.get("name") or "").strip()) or "Data"
                clean_series = [{"name": sanitize_visual_label(merged_name, 90), "values": merged_vals}]
            clean_art["series"] = clean_series
        if isinstance(clean_art.get("presentation"), dict):
            clean_art["presentation"] = _sanitize_chart_labels(clean_art["presentation"], result_tones)
    elif clean_art.get("engine") == "mermaid" and isinstance(clean_art.get("source"), str):
        clean_art["source"] = sanitize_mermaid_source(clean_art["source"], str(clean_art.get("kind") or ""))
    elif clean_art.get("engine") == "simulator" and isinstance(clean_art.get("assumptions"), list):
        clean_assump = []
        for a in clean_art["assumptions"]:
            if isinstance(a, str):
                sanitized_a = sanitize_visual_label(a, 160)
                if sanitized_a:
                    clean_assump.append(sanitized_a)
            else:
                clean_assump.append(a)
        clean_art["assumptions"] = clean_assump
    ensure_layout_completeness(clean_art, result_tones)
    return {"artifact": clean_art}
