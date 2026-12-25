"""Centralized configuration and prompt loader for AI Banking Assistant.

Reads `.env`, the bundled YAML configuration and optional local prompt overrides.
"""

from copy import deepcopy
from pathlib import Path
import os

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, SecretStr
import yaml


ROOT_DIR = Path(__file__).resolve().parents[2]
CONFIG_DIR = Path(__file__).resolve().parent
APP_YAML_PATH = CONFIG_DIR / "app.yaml"
DEFAULT_PROMPTS_DIR = CONFIG_DIR / "prompt_defaults"
PROMPTS_DIR = CONFIG_DIR / "prompts"

REQUIRED_ENV_VARS = (
    "API_KEY",
    "BASE_URL",
    "MODEL",
    "EMBEDDING_MODEL",
    "RERANKER_MODEL",
)

SECRET_ENV_VARS = (
    "API_KEY",
    "DECISION_API_KEY",
    "JEV_API_KEY",
    "LANGSMITH_API_KEY",
    "LANGCHAIN_API_KEY",
    "HF_TOKEN",
    "TYPESAFE_API_KEY",
    "TAVILY_API_KEY",
    "BRAVE_SEARCH_API_KEY",
    "BRAVE_API_KEY",
    "ABANK_KNOWLEDGE_ACCESS_TOKEN",
    "ABANK_QDRANT_SERVER_API_KEY",
    "ABANK_SUPPORT_API_TOKEN",
)

URL_ENV_VARS = (
    "BASE_URL",
    "EMBEDDING_URL",
    "RERANK_URL",
    "DECISION_BASE_URL",
    "JEV_BASE_URL",
    "TOKENIZER_URL",
    "LANGSMITH_ENDPOINT",
    "ABANK_SUPPORT_TICKETS_URL",
)

_PROMPT_FILES = (
    "agent.yaml",
    "profiles.yaml",
    "guardrails.yaml",
    "chunking.yaml",
)

_TRUTHY = frozenset({"1", "true", "yes", "on"})


class MaskedSecret(SecretStr):
    """Secret string wrapper that masks values in str(), repr(), and logs."""

    def __str__(self) -> str:
        """Return a masked placeholder when the secret is non-empty, else an empty string."""
        if self.get_secret_value():
            return "***"
        return ""

    def __repr__(self) -> str:
        """Return a constant masked representation."""
        return "***"


class AppConfigSchema(BaseModel):
    """Top-level Pydantic validation schema for non-sensitive app.yaml config."""

    model_config = ConfigDict(extra="allow")

    core: dict = Field(default_factory=dict)
    agent: dict = Field(default_factory=dict)
    chunking: dict = Field(default_factory=dict)
    embedding: dict = Field(default_factory=dict)
    reranking: dict = Field(default_factory=dict)
    retrieval: dict = Field(default_factory=dict)
    vector_db: dict = Field(default_factory=dict)
    guardrails: dict = Field(default_factory=dict)
    skills: dict = Field(default_factory=dict)
    tools: dict = Field(default_factory=dict)
    tracing: dict = Field(default_factory=dict)


def _load_dotenv_once() -> None:
    """Load the project .env file without overriding existing environment variables."""
    env_file = ROOT_DIR / ".env"
    if env_file.is_file():
        load_dotenv(env_file, override=False)


def _load_yaml_dict(path: Path) -> dict:
    """Load a YAML file and verify its top-level value is a dictionary."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing configuration file: {path.name}")
    loaded = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Invalid YAML object in {path.name}")
    return loaded


def _deep_merge(base: dict, incoming: dict) -> dict:
    """Recursively merge incoming dictionary values into base in place."""
    for key, value in incoming.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value
    return base


def _lookup_dotted(tree: dict, dotted_key: str) -> object:
    """Resolve a dot-separated key path inside a nested dictionary."""
    if not dotted_key:
        raise KeyError("Configuration key must not be empty")
    cursor: object = tree
    for part in str(dotted_key).split("."):
        if not isinstance(cursor, dict) or part not in cursor:
            raise KeyError(dotted_key)
        cursor = cursor[part]
    return cursor


def _mask_prefixed_tokens(text: str, prefix: str, replacement: str) -> str:
    """Replace token substrings starting with prefix with a replacement mask."""
    if prefix not in text:
        return text
    out = []
    idx = 0
    n = len(text)
    plen = len(prefix)
    while idx < n:
        pos = text.find(prefix, idx)
        if pos < 0:
            out.append(text[idx:])
            break
        prev_ok = pos == 0 or not (text[pos - 1].isalnum() or text[pos - 1] == "_")
        end = pos + plen
        while end < n and (text[end].isalnum() or text[end] in "-_."):
            end += 1
        if prev_ok and end > pos + plen + 4:
            out.append(text[idx:pos])
            out.append(replacement)
            idx = end
        else:
            out.append(text[idx : pos + plen])
            idx = pos + plen
    return "".join(out)


def _mask_header_tokens(text: str, header_prefix: str) -> str:
    """Redact credential values following a given authorization header prefix."""
    low = text.lower()
    needle = header_prefix.lower()
    if needle not in low:
        return text
    out = []
    idx = 0
    n = len(text)
    hlen = len(needle)
    while idx < n:
        pos = low.find(needle, idx)
        if pos < 0:
            out.append(text[idx:])
            break
        end = pos + hlen
        while end < n and text[end] in " \t":
            end += 1
        while end < n and not text[end].isspace() and text[end] not in "',;\")}":
            end += 1
        out.append(text[idx : pos + hlen])
        out.append(" ***")
        idx = end
    return "".join(out)


def render_prompt(template: object, **values: object) -> str:
    """Substitute named placeholders safely without interpreting JSON braces."""
    rendered = str(template)
    for key, value in values.items():
        rendered = rendered.replace("{" + key + "}", str(value))
    return rendered


class Settings:
    """Validated central settings and prompt repository."""

    def __init__(
        self,
        *,
        load_env: bool = True,
        validate_env: bool = True,
        app_yaml_path: Path | None = None,
        prompts_dir: Path | None = None,
    ) -> None:
        """Load env vars, validate required keys, parse app.yaml, and merge prompts."""
        if load_env:
            _load_dotenv_once()
        if validate_env:
            self.validate_required_env()

        if app_yaml_path is None:
            resolved_app_yaml = APP_YAML_PATH
        else:
            resolved_app_yaml = Path(app_yaml_path)

        if prompts_dir is None:
            resolved_prompts_dir = PROMPTS_DIR
        else:
            resolved_prompts_dir = Path(prompts_dir)

        raw_app = _load_yaml_dict(resolved_app_yaml)
        self._app_model = AppConfigSchema.model_validate(raw_app)
        self._config = self._app_model.model_dump()
        self._prompts = self._load_prompts(resolved_prompts_dir)
        self._paths = self._config.get("core", {}).get("paths", {})

    def _load_prompts(self, directory: Path) -> dict:
        """Merge default prompt YAML files with optional overrides from directory."""
        merged: dict = {}
        for filename in _PROMPT_FILES:
            _deep_merge(merged, _load_yaml_dict(DEFAULT_PROMPTS_DIR / filename))
        for filename in _PROMPT_FILES:
            path = directory / filename
            if path.is_file():
                _deep_merge(merged, _load_yaml_dict(path))
        return merged

    def validate_required_env(self) -> None:
        """Fail fast at startup if required environment variables are missing."""
        missing = []
        for var_name in REQUIRED_ENV_VARS:
            raw = os.getenv(var_name, "")
            if not str(raw).strip():
                missing.append(var_name)
        if missing:
            raise RuntimeError(
                "Missing required environment variables: " + ", ".join(missing)
            )

    def env(self, name: str, default: str = "") -> str:
        """Return an environment variable string from the central loader."""
        value = os.getenv(name)
        if value is None:
            return default
        return value

    def secret(self, name: str, default: str = "") -> MaskedSecret:
        """Return an environment secret wrapped in MaskedSecret."""
        return MaskedSecret(self.env(name, default))

    def flag(self, name: str, default: bool = False) -> bool:
        """Interpret an environment variable as a boolean flag."""
        raw = self.env(name, "").strip().lower()
        if not raw:
            return default
        if raw in _TRUTHY:
            return True
        if raw in {"0", "false", "no", "off"}:
            return False
        return default

    def set_env(self, name: str, value: str) -> None:
        """Update an environment variable through the central config module."""
        os.environ[str(name)] = str(value)

    def pop_env(self, name: str) -> None:
        """Remove an environment variable if present."""
        os.environ.pop(str(name), None)

    def subprocess_env(self) -> dict[str, str]:
        """Return a shallow copy of process environment for subprocess calls."""
        return os.environ.copy()

    def path(self, relpath: str | Path) -> Path:
        """Resolve a project-relative path from ROOT_DIR."""
        candidate = Path(relpath)
        if candidate.is_absolute():
            return candidate
        return ROOT_DIR / candidate

    def section(self, name: str) -> dict:
        """Return a deep copy of a top-level app.yaml section."""
        value = self._config.get(name)
        if isinstance(value, dict):
            return deepcopy(value)
        return {}

    def get(self, dotted_key: str, default: object = None) -> object:
        """Look up a nested configuration value by dot-separated key."""
        try:
            value = _lookup_dotted(self._config, dotted_key)
        except KeyError:
            return default
        if isinstance(value, (dict, list)):
            return deepcopy(value)
        return value

    def prompt(self, dotted_key: str, default: str | None = None, **values: object) -> str:
        """Return a prompt template string by dotted key and substitute placeholders."""
        try:
            raw = _lookup_dotted(self._prompts, dotted_key)
        except KeyError:
            if default is not None:
                raw = default
            else:
                raise KeyError(f"Unknown prompt key: {dotted_key}")
        return render_prompt(raw, **values)

    def prompt_data(self, dotted_key: str, default: object = None) -> object:
        """Return a structured prompt dictionary or list by dotted key."""
        try:
            value = _lookup_dotted(self._prompts, dotted_key)
        except KeyError:
            if default is not None:
                return deepcopy(default)
            raise KeyError(f"Unknown prompt key: {dotted_key}")
        if isinstance(value, (dict, list)):
            return deepcopy(value)
        return value

    def secrets_to_mask(self) -> list[str]:
        """Return active secret strings and provider URLs sorted longest-first."""
        candidates = []
        for var_name in SECRET_ENV_VARS:
            raw = self.env(var_name, "").strip()
            if len(raw) >= 4:
                candidates.append(raw)
        for suffix in ("_API_KEY", "_BASE_URL"):
            for key, value in os.environ.items():
                if key.endswith(suffix):
                    cleaned = str(value or "").strip()
                    if len(cleaned) >= 4:
                        candidates.append(cleaned)
        for var_name in URL_ENV_VARS:
            raw = self.env(var_name, "").strip()
            if raw:
                candidates.append(raw.rstrip("/"))
                candidates.append(raw)
        unique = list({item for item in candidates if item})
        unique.sort(key=len, reverse=True)
        return unique

    def mask_text(self, text: object) -> str:
        """Mask API keys, Bearer/Basic headers, and provider URLs inside text."""
        if text is None:
            return ""
        masked = str(text)
        if not masked:
            return ""
        for item in self.secrets_to_mask():
            if item in masked:
                masked = masked.replace(item, "***")
        masked = _mask_header_tokens(masked, "Authorization: Bearer")
        masked = _mask_header_tokens(masked, "Authorization: Basic")
        masked = _mask_header_tokens(masked, "Bearer")
        masked = _mask_prefixed_tokens(masked, "s" + "k-", "***")
        masked = _mask_prefixed_tokens(masked, "lsv2_", "***")
        return masked

    @property
    def ROOT_DIR(self) -> Path:
        """Return the project root directory path."""
        return ROOT_DIR

    @property
    def CONFIG_DIR(self) -> Path:
        """Return the configuration directory path."""
        return CONFIG_DIR


settings = Settings()
