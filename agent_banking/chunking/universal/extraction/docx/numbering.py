"""Reconstruct visible Word list labels from authored numbering definitions."""

from docx.oxml.ns import qn
from docx.text.paragraph import Paragraph

from .openxml import content_nodes


def _value(parent, name, default=None):
    """Return the w:val attribute of a named child element, or a default value."""
    if parent is None:
        return default
    node = parent.find(qn("w:" + name))
    if node is None:
        return default
    return node.get(qn("w:val"), default)


def _formatted_number(number, kind):
    """Format a positive integer using decimal, letter, or Roman Word numbering styles."""
    if kind in {"decimal", "decimalZero"}:
        text = str(number)
        if kind == "decimalZero":
            text = text.zfill(2)
        return text
    if kind in {"upperLetter", "lowerLetter"} and number > 0:
        repeats, remainder = divmod(number - 1, 26)
        value = chr(65 + remainder) * (repeats + 1)
    elif kind in {"upperRoman", "lowerRoman"} and 0 < number < 4000:
        letters = []
        for value, symbol in ((1000, "M"), (900, "CM"), (500, "D"), (400, "CD"),
                              (100, "C"), (90, "XC"), (50, "L"), (40, "XL"),
                              (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")):
            repeats, number = divmod(number, value)
            letters.append(symbol * repeats)
        value = "".join(letters)
    else:
        raise ValueError("Unsupported Word numbering format")
    if kind.startswith("lower"):
        value = value.lower()
    return value


class WordNumbering:
    """Resolve Word abstract and instance numbering definitions into visible list labels."""

    def __init__(self, document, warnings):
        """Index abstract numbering, instances, and styles from a DOCX document."""
        self.document = document
        self.warnings = warnings
        self.abstract = {}
        self.instances = {}
        self._restart_after_break = {}
        self.styles = {style.style_id: style for style in document.styles}
        relation = next((rel for rel in document.part.rels.values()
                         if not rel.is_external and rel.reltype.endswith("/numbering")), None)
        if relation is not None:
            root = relation.target_part.element
            self.abstract = {node.get(qn("w:abstractNumId")): node
                             for node in root.findall(qn("w:abstractNum"))}
            self.instances = {node.get(qn("w:numId")): node for node in root.findall(qn("w:num"))}

    def _properties(self, node):
        """Collect inherited numId, ilvl, and paragraph style IDs for a paragraph node."""
        paragraph = Paragraph(node, self.document)
        values = {}
        properties = [node.find(qn("w:pPr"))]
        style = paragraph.style
        seen = set()
        style_ids = []
        while style is not None and style.style_id not in seen:
            seen.add(style.style_id)
            style_ids.append(style.style_id)
            properties.append(style.element.find(qn("w:pPr")))
            style = style.base_style
        for index, properties_node in enumerate(properties):
            if properties_node is None:
                continue
            numbering = properties_node.find(qn("w:numPr"))
            for name in ("numId", "ilvl"):
                if index and name == "ilvl":
                    continue
                value = _value(numbering, name)
                if value is not None:
                    values.setdefault(name, value)
        values["styles"] = style_ids
        return values

    def _levels(self, identifier, visited=()):
        """Resolve level definitions, style links, and overrides for a numbering ID."""
        if identifier in visited:
            raise ValueError("Cyclic Word numbering style link")
        instance = self.instances.get(identifier)
        abstract = self.abstract.get(_value(instance, "abstractNumId"))
        if instance is None or abstract is None:
            raise ValueError("Missing Word numbering definition")
        self._restart_after_break[identifier] = any(
            key.rsplit("}", 1)[-1] == "restartNumberingAfterBreak" and value in {"1", "true", "on"}
            for key, value in abstract.attrib.items())
        linked_style = _value(abstract, "numStyleLink")
        if linked_style is not None:
            style = self.styles.get(linked_style)
            if style is None:
                raise ValueError("Missing linked Word numbering style")
            numbering = style.element.find("./" + qn("w:pPr") + "/" + qn("w:numPr"))
            levels = self._levels(_value(numbering, "numId"), (*visited, identifier))
            levels = {key: dict(value) for key, value in levels.items()}
        else:
            levels = {int(node.get(qn("w:ilvl"))): dict(node=node, start=int(_value(node, "start", "0")))
                      for node in abstract.findall(qn("w:lvl"))}
        for override in instance.findall(qn("w:lvlOverride")):
            level = int(override.get(qn("w:ilvl")))
            node = override.find(qn("w:lvl"))
            if node is not None:
                levels[level] = dict(node=node, start=int(_value(node, "start", "0")))
            start = _value(override, "startOverride")
            if start is not None:
                if level not in levels:
                    raise ValueError("Word numbering override has no level definition")
                levels[level]["start"] = int(start)
        if any(not 0 <= level <= 8 or value["start"] < 0 for level, value in levels.items()):
            raise ValueError("Invalid Word numbering level or start")
        return levels

    def scan(self, container, hidden_run):
        """Compute visible list marker labels for numbered paragraphs within a container."""
        labels = {}
        counters = {}
        definitions = {}
        section_break = False
        for node in content_nodes(container, hidden_run=hidden_run):
            if node.tag != qn("w:p"):
                continue
            if section_break:
                for identifier in counters:
                    if self._restart_after_break.get(identifier):
                        counters[identifier].clear()
            section_break = node.find("./" + qn("w:pPr") + "/" + qn("w:sectPr")) is not None
            properties = self._properties(node)
            identifier = properties.get("numId")
            if identifier in {None, "0"}:
                continue
            try:
                if identifier not in definitions:
                    definitions[identifier] = self._levels(identifier)
                levels = definitions[identifier]
                style_levels = []
                for style_id in properties["styles"]:
                    style_levels = [level for level, definition in levels.items()
                                    if _value(definition["node"], "pStyle") == style_id]
                    if style_levels:
                        break
                authored_level = properties.get("ilvl")
                if authored_level is None and style_levels:
                    if len(style_levels) != 1:
                        raise ValueError("Ambiguous Word numbering style levels")
                    authored_level = str(style_levels[0])
                level = int(authored_level or "0")
                if not 0 <= level <= 8 or level not in levels:
                    raise ValueError("Missing Word numbering level")
                counts = counters.setdefault(identifier, {})
                current = levels[level]
                counts[level] = counts.get(level, current["start"] - 1) + 1
                for deeper, definition in levels.items():
                    restart = int(_value(definition["node"], "lvlRestart", str(deeper)))
                    if not 0 <= restart <= deeper:
                        restart = deeper
                    if deeper > level and restart and level < restart:
                        counts.pop(deeper, None)
                kind = _value(current["node"], "numFmt", "decimal")
                marker_properties = current["node"].find(qn("w:rPr"))
                hidden = None
                if marker_properties is not None:
                    hidden = marker_properties.find(qn("w:vanish"))
                if kind == "none" or hidden is not None and hidden.get(qn("w:val"), "true") in {"1", "true", "on"}:
                    continue
                marker = _value(current["node"], "lvlText", "")
                if current["node"].find(qn("w:lvlPicBulletId")) is not None:
                    raise ValueError("Word picture bullet requires visual review")
                legal = current["node"].find(qn("w:isLgl"))
                force_decimal = legal is not None and legal.get(qn("w:val"), "true") not in {"0", "false", "off"}
                for index in range(9):
                    placeholder = "%" + str(index + 1)
                    if placeholder not in marker:
                        continue
                    definition = levels.get(index)
                    if index > level:
                        marker = marker.replace(placeholder, "")
                        continue
                    if definition is None:
                        raise ValueError("Word numbering label references an unavailable level")
                    kind = _value(definition["node"], "numFmt", "decimal")
                    if force_decimal:
                        kind = "decimal"
                    value = _formatted_number(counts.get(index, definition["start"]), kind)
                    marker = marker.replace(placeholder, value)
                suffix = _value(current["node"], "suff", "tab")
                suffixes = {"tab": "\t", "space": " ", "nothing": ""}
                if suffix not in suffixes:
                    raise ValueError("Unsupported Word numbering suffix")
                if marker:
                    labels[node] = {"num_id": identifier, "level": level, "marker": marker,
                                    "prefix": marker + suffixes[suffix]}
            except (ValueError, TypeError, KeyError) as error:
                self.warnings.append({"code": "DOCX_NUMBERING_UNRESOLVED", "num_id": identifier,
                                      "xpath": node.getroottree().getpath(node), "requires_review": True,
                                      "reason": str(error)})
        return labels
