"""Load declarative capabilities from trusted project directories."""

from pathlib import Path

import yaml
from jsonschema import Draft202012Validator

from agent_banking.config.settings import settings

_SPEC_CFG = settings.get("core.plugin_specs")
_MESSAGES = settings.prompt_data("core.messages.plugin_specs")

MAX_PACKAGE_FILE = int(_SPEC_CFG["max_package_file_bytes"])
_MAX_PUBLIC_NAME_LENGTH = int(_SPEC_CFG["max_public_name_length"])
_JSON_SCHEMA_DRAFT = str(_SPEC_CFG["json_schema_draft"])


class PackageYamlLoader(yaml.SafeLoader):
    """Safe YAML loader that rejects aliases and duplicate mapping keys."""

    def compose_node(self, parent, index):
        """Compose a YAML node while disallowing alias events."""
        if self.check_event(yaml.AliasEvent):
            raise ValueError(_MESSAGES["yaml_alias_error"])
        return super().compose_node(parent, index)

    def construct_mapping(self, node, deep=False):
        """Construct a mapping while raising ValueError on duplicate keys."""
        result = super().construct_mapping(node, deep=deep)
        if len(result) != len(node.value):
            raise ValueError(_MESSAGES["duplicate_yaml_error"])
        return result


def load_yaml(text: str) -> dict:
    """Parse YAML text with PackageYamlLoader and require a top-level mapping."""
    try:
        data = yaml.load(text, Loader=PackageYamlLoader)
    except yaml.YAMLError as error:
        raise ValueError(_MESSAGES["invalid_yaml_error"]) from error
    if not isinstance(data, dict):
        raise ValueError(_MESSAGES["expected_mapping_error"])
    return data


def confined_file(root: Path, relative: str) -> Path:
    """The caller supplies a canonical root. Reject links and path traversal."""
    path = root / relative
    if not path.is_relative_to(root) or ".." in path.parts or path.resolve(strict=True) != path or not path.is_file():
        raise ValueError(_MESSAGES["outside_package_error"])
    return path


def read_resource(root: Path, relative: str) -> str:
    """Read a UTF-8 package resource within root, enforcing MAX_PACKAGE_FILE."""
    path = confined_file(root, relative)
    with path.open("rb") as stream:
        content = stream.read(MAX_PACKAGE_FILE + 1)
    if len(content) > MAX_PACKAGE_FILE:
        raise ValueError(_MESSAGES["resource_too_large_error"])
    return content.decode("utf-8-sig")


def public_name(name) -> bool:
    """Return True when name is a bounded public ASCII Python identifier."""
    return (
        isinstance(name, str) and name.isascii() and name.isidentifier()
        and not name.startswith("_") and len(name) <= _MAX_PUBLIC_NAME_LENGTH
    )


def check_parameters(schema: dict) -> None:
    """Validate an object JSON Schema under Draft 2020-12 and forbid external refs."""
    if not isinstance(schema, dict) or schema.get("type") != "object":
        raise ValueError(_MESSAGES["invalid_schema_type_error"])
    draft = _JSON_SCHEMA_DRAFT
    if schema.get("$schema", draft) not in (draft, draft + "#"):
        raise ValueError(_MESSAGES["unsupported_schema_draft_error"])

    def check_refs(value):
        """Recursively verify that $ref and $dynamicRef targets are local fragments."""
        if isinstance(value, dict):
            for key, item in value.items():
                if key in ("$ref", "$dynamicRef") and not str(item).startswith("#"):
                    raise ValueError(_MESSAGES["external_ref_error"])
                check_refs(item)
        elif isinstance(value, list):
            for item in value:
                check_refs(item)

    check_refs(schema)
    Draft202012Validator.check_schema(schema)
