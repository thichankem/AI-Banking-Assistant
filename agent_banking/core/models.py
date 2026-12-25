"""Resolve per-module model chains from central app.yaml and environment settings."""

from dataclasses import replace
from hashlib import sha256
import json
import math

from agent_banking.config.settings import settings
from agent_banking.core.fallback import ModelEndpoint, ModelFallbackError

_MODELS_CFG = settings.get("core.models")
_MESSAGES = settings.prompt_data("core.messages.models")

ROUTING_VERSION = _MODELS_CFG["routing_version"]
ROUTED_MODULES = {key: tuple(value) for key, value in _MODELS_CFG["routed_modules"].items()}
_MODULE_ALIASES = dict(_MODELS_CFG["module_aliases"])
_CHUNKING_PREFIX = _MODELS_CFG["chunking_module_prefix"]
_CHUNKING_CONFIG_MODULE = _MODELS_CFG["chunking_config_module"]
_AUTO_ROUTING_ENV = _MODELS_CFG["auto_routing_env"]
_TRUTHY = tuple(_MODELS_CFG["truthy_values"])
_FALSY = tuple(_MODELS_CFG["falsy_values"])
_VALID_TOKEN_PARAMS = tuple(_MODELS_CFG["valid_token_parameters"])
_VALID_JSON_MODES = tuple(_MODELS_CFG["valid_json_modes"])
_VALID_IMAGE_DETAILS = tuple(_MODELS_CFG["valid_image_details"])
_VALID_REASONING_EFFORTS = tuple(_MODELS_CFG["valid_reasoning_efforts"])
_MIN_TEMP = float(_MODELS_CFG["min_temperature"])
_MAX_TEMP = float(_MODELS_CFG["max_temperature"])
_DEFAULT_TIMEOUT = float(_MODELS_CFG["default_candidate_timeout"])
_DEFAULT_ATTEMPTS = int(_MODELS_CFG["default_candidate_attempts"])
_DEFAULT_DIMENSION = int(_MODELS_CFG["default_candidate_dimension"])
_DEFAULT_PROFILE = _MODELS_CFG["default_profile"]
_DEEP_PROFILE = _MODELS_CFG["deep_profile"]


def auto_routing_enabled():
    """Return True when the configured auto-routing environment flag is truthy."""
    return settings.env(_AUTO_ROUTING_ENV, "").strip().lower() in _TRUTHY


def model_configured(candidate):
    """Return True when candidate has non-empty model name, URL, and API key."""
    return bool(candidate.model and candidate.url and candidate.api_key)


def _profile(endpoint, prefix, profile, protocol):
    """Build and validate a routed ModelEndpoint profile from prefixed environment variables."""
    def setting(name, default):
        """Read a stripped environment setting under prefix with a string default."""
        return settings.env(prefix + "_" + name, str(default)).strip()

    def enabled(name, default):
        """Parse a strict boolean environment setting under prefix."""
        value = setting(name, str(default).lower()).lower()
        if value in _TRUTHY:
            return True
        if value in _FALSY:
            return False
        raise ValueError(_MESSAGES["boolean_error"].format(prefix=prefix, name=name))

    values = {
        "profile": profile,
        "protocol": setting("PROTOCOL", protocol),
        "model": setting("MODEL", endpoint.model),
        "url": setting("BASE_URL", endpoint.url),
        "api_key": setting("API_KEY", endpoint.api_key),
    }
    if values["protocol"] != protocol:
        raise ValueError(_MESSAGES["protocol_error"].format(prefix=prefix))
    try:
        values.update(
            timeout=float(setting("TIMEOUT", endpoint.timeout)),
            attempts=int(setting("ATTEMPTS", endpoint.attempts)),
            context_window=int(setting("CONTEXT_WINDOW", endpoint.context_window)),
            max_output_tokens=int(setting("MAX_OUTPUT_TOKENS", endpoint.max_output_tokens)),
            image_token_reserve=int(setting("IMAGE_TOKEN_RESERVE", endpoint.image_token_reserve)),
        )
        if endpoint.temperature is None:
            default_temp = ""
        else:
            default_temp = endpoint.temperature
        temperature = setting("TEMPERATURE", default_temp)
        if temperature:
            values["temperature"] = float(temperature)
        else:
            values["temperature"] = None
    except ValueError:
        raise ValueError(_MESSAGES["numeric_error"].format(prefix=prefix)) from None
    if (
        not math.isfinite(values["timeout"])
        or values["timeout"] <= 0
        or values["attempts"] < 1
        or min(values["context_window"], values["max_output_tokens"], values["image_token_reserve"]) < 0
        or (values["temperature"] is not None and not _MIN_TEMP <= values["temperature"] <= _MAX_TEMP)
    ):
        raise ValueError(_MESSAGES["limit_error"].format(prefix=prefix))
    values.update(
        token_parameter=setting("TOKEN_PARAMETER", endpoint.token_parameter),
        json_mode=setting("JSON_MODE", endpoint.json_mode),
        send_temperature=enabled("SEND_TEMPERATURE", endpoint.send_temperature),
        image_detail=setting("IMAGE_DETAIL", endpoint.image_detail),
        reasoning_effort=setting("REASONING_EFFORT", ""),
    )
    if setting("THINKING", ""):
        values["thinking"] = enabled("THINKING", False)
    if (
        values["token_parameter"] not in _VALID_TOKEN_PARAMS
        or values["json_mode"] not in _VALID_JSON_MODES
        or values["image_detail"] not in _VALID_IMAGE_DETAILS
        or values["reasoning_effort"] not in _VALID_REASONING_EFFORTS
    ):
        raise ValueError(_MESSAGES["option_error"].format(prefix=prefix))
    return replace(endpoint, **values)


def _routed_chain(module, chain):
    """Construct the standard and optional deep-profile endpoint chain for a routed module."""
    prefix, protocol = ROUTED_MODULES[module]
    base = ModelEndpoint(_DEFAULT_PROFILE, "", "", "", protocol=protocol)
    if chain:
        base = chain[0]
    if module == "agent_review" and not settings.env(prefix + "_" + _DEFAULT_PROFILE.upper() + "_MODEL", "").strip() and not settings.env(prefix + "_MODEL", "").strip():
        agent_chain = get_model_chain("agent", routed=False)
        if agent_chain and model_configured(agent_chain[0]):
            base = replace(base, model=agent_chain[0].model, url=agent_chain[0].url, api_key=agent_chain[0].api_key)
    standard = _profile(base, prefix + "_" + _DEFAULT_PROFILE.upper(), _DEFAULT_PROFILE, protocol)
    result = [standard, *(replace(item, protocol=protocol) for item in chain[1:])]
    # Enforce single unified LLM for chat roles; keep deep-profile routing for specialized vision/decision protocols.
    if protocol != "chat" and settings.env(prefix + "_" + _DEEP_PROFILE.upper() + "_MODEL", "").strip():
        deep = replace(
            base,
            name=_DEEP_PROFILE,
            model="",
            url=standard.url,
            api_key=standard.api_key,
            temperature=None,
            disable_thinking=False,
        )
        result.append(_profile(deep, prefix + "_" + _DEEP_PROFILE.upper(), _DEEP_PROFILE, protocol))
    for endpoint in result:
        if endpoint.context_window and endpoint.max_output_tokens >= endpoint.context_window:
            raise ValueError(_MESSAGES["output_vs_context_error"].format(prefix=prefix))
    return result


def _value(spec, name, default=""):
    """Resolve a field from a model spec directly, via env var names, or via its default."""
    if name in spec:
        return spec[name]
    names = spec.get(name + "_env", ())
    if isinstance(names, str):
        names = (names,)
    for env_name in names:
        value = settings.env(env_name)
        if value:
            return value
    return spec.get(name + "_default", default)


def _chunking_specs(role_name: str) -> tuple[list[dict], dict]:
    """Build endpoint specs and validation rules for a chunking model role."""
    chunk_models = settings.get("chunking.models", {})
    defaults = chunk_models["endpoint_defaults"]
    role_key = role_name.lower() + "_models"
    entries = chunk_models["endpoints"].get(role_key, ())
    specs = []
    for entry in entries:
        prefix = entry["prefix"]
        legacy_model = tuple(entry.get("legacy_model", defaults["legacy_model"]))
        legacy_url = tuple(entry.get("legacy_url", defaults["legacy_url"]))
        legacy_key = tuple(entry.get("legacy_key", defaults["legacy_key"]))
        specs.append({
            "name": entry.get("name", defaults["name"]),
            "prefix": prefix,
            "model_env": (prefix + "_MODEL", *legacy_model),
            "url_env": (prefix + "_BASE_URL", *legacy_url, "BASE_URL"),
            "api_key_env": (prefix + "_API_KEY", *legacy_key, "API_KEY"),
            "attempts": int(entry.get("attempts", defaults["attempts"])),
            "timeout": float(entry.get("timeout", defaults["timeout"])),
            "output_tokens": int(entry.get("output_tokens", defaults["output_tokens"])),
            "json_mode": entry.get("json_mode", defaults["json_mode"]),
            "token_parameter": entry.get("token_parameter", defaults["token_parameter"]),
            "temperature": bool(entry.get("temperature", defaults["temperature"])),
            "image_detail": entry.get("image_detail", defaults["image_detail"]),
        })
    return specs, chunk_models["validation"]


def _chunking_endpoint_enabled(spec: dict, validation: dict) -> bool:
    """Return True when a chunking endpoint's *_ENABLED env flag permits it."""
    variable = spec["prefix"] + "_ENABLED"
    allowed = tuple(validation["boolean_true"]) + tuple(validation["boolean_false"])
    value = settings.env(variable, "true").strip().lower()
    if value not in allowed:
        raise ValueError(variable + " must be true or false")
    return value in tuple(validation["boolean_true"])


def _chunking_endpoint_options(spec: dict, validation: dict) -> dict:
    """Parse and validate runtime options for a chunking model endpoint from env vars."""
    prefix = spec["prefix"]
    bool_true = tuple(validation["boolean_true"])
    allowed_bools = bool_true + tuple(validation["boolean_false"])

    def option(suffix, default):
        """Read a stripped environment option for the endpoint prefix."""
        return settings.env(prefix + "_" + suffix, str(default)).strip()

    def boolean(suffix, default):
        """Parse a validated boolean option for the endpoint prefix."""
        value = option(suffix, str(default).lower()).lower()
        if value not in allowed_bools:
            raise ValueError(prefix + "_" + suffix + " must be true or false")
        return value in bool_true

    timeout = float(option("TIMEOUT", spec["timeout"]))
    attempts = int(option("ATTEMPTS", spec["attempts"]))
    if prefix == "CHUNKING_TEXT":
        legacy_cap = settings.env("CHUNKING_LLM_MAX_TOKENS")
    else:
        legacy_cap = ""
    cap = int(option("MAX_OUTPUT_TOKENS", legacy_cap or spec["output_tokens"]))
    if not math.isfinite(timeout) or timeout <= 0 or attempts < 1 or cap < 0:
        raise ValueError(prefix + " requires a positive timeout, positive attempts and nonnegative output limit")
    if prefix not in tuple(validation["zero_output_allowed_prefixes"]) and not cap:
        raise ValueError(prefix + " requires a positive output limit")
    token_parameter = option("TOKEN_PARAMETER", spec["token_parameter"])
    json_mode = option("JSON_MODE", spec["json_mode"])
    detail = option("IMAGE_DETAIL", spec["image_detail"])
    if token_parameter not in tuple(validation["token_parameters"]):
        raise ValueError(prefix + "_TOKEN_PARAMETER must be max_tokens or max_completion_tokens")
    if json_mode not in tuple(validation["json_modes"]) or detail not in tuple(validation["image_details"]):
        raise ValueError(prefix + " has unsupported JSON_MODE or IMAGE_DETAIL")
    legacy_text = prefix == "CHUNKING_TEXT" and not settings.env("CHUNKING_TEXT_MODEL") and bool(settings.env("MODEL"))
    raw_temperature = option("TEMPERATURE", "")
    if raw_temperature:
        temperature = float(raw_temperature)
    else:
        temperature = None
    min_temp = float(validation["min_temperature"])
    max_temp = float(validation["max_temperature"])
    if temperature is not None and (not math.isfinite(temperature) or not min_temp <= temperature <= max_temp):
        raise ValueError(prefix + "_TEMPERATURE must be between 0 and 2")
    return {
        "temperature": temperature,
        "timeout": timeout,
        "attempts": attempts,
        "max_output_tokens": cap,
        "token_parameter": token_parameter,
        "json_mode": json_mode,
        "image_detail": detail,
        "send_temperature": boolean("SEND_TEMPERATURE", spec["temperature"]),
        "disable_thinking": boolean("DISABLE_THINKING", legacy_text),
    }


def get_model_chain(module, primary=None, *, routed=None):
    """Resolve and validate the ordered list of ModelEndpoint candidates for module."""
    if routed is None:
        routed = auto_routing_enabled()
    config_module = module
    role_name = ""
    if module in _MODULE_ALIASES:
        canonical_alias = _MODULE_ALIASES[module]
        config_module = _CHUNKING_CONFIG_MODULE
        role_name = canonical_alias.split(".", 1)[1]
    elif module.startswith(_CHUNKING_PREFIX):
        config_module = _CHUNKING_CONFIG_MODULE
        role_name = module.split(".", 1)[1]
    elif module == "agent_review":
        if not routed:
            return []
        return _routed_chain(module, [])

    validation = {}
    if config_module == _CHUNKING_CONFIG_MODULE:
        specs, validation = _chunking_specs(role_name)
    else:
        specs = settings.section(config_module).get("models", ())

    result = []
    for index, spec in enumerate(specs):
        if not spec.get("enabled", True):
            continue
        if config_module == _CHUNKING_CONFIG_MODULE and not _chunking_endpoint_enabled(spec, validation):
            continue
        values = {
            "name": spec.get("name", "candidate-" + str(index + 1)),
            "model": _value(spec, "model"),
            "url": _value(spec, "url"),
            "api_key": _value(spec, "api_key"),
            "timeout": float(spec.get("timeout", _DEFAULT_TIMEOUT)),
            "attempts": int(spec.get("attempts", _DEFAULT_ATTEMPTS)),
            "dimension": int(spec.get("dimension", _DEFAULT_DIMENSION)),
        }
        if spec.get("append_path") and values["url"]:
            values["url"] = values["url"].rstrip("/") + spec["append_path"]
        if not values["url"] and spec.get("base_url_env"):
            base_url = settings.env(spec["base_url_env"], spec.get("base_url_default", ""))
            if base_url:
                values["url"] = base_url.rstrip("/") + spec.get("path", "")
        if "json_mode" in spec and spec.get("json_mode") is not None:
            json_mode = str(spec["json_mode"]).strip().lower()
            if json_mode not in _VALID_JSON_MODES:
                raise ValueError(_MESSAGES["option_error"].format(prefix=module))
            values["json_mode"] = json_mode
        if config_module == _CHUNKING_CONFIG_MODULE:
            values.update(_chunking_endpoint_options(spec, validation))
        if not result and primary:
            values.update({key: value for key, value in primary.items() if value is not None})
        result.append(ModelEndpoint(**values))
    if module == "embedding" and result:
        identity = (result[0].model, result[0].dimension)
        for candidate in result:
            if (candidate.model, candidate.dimension) != identity:
                raise ValueError(_MESSAGES["embedding_fallback_error"])
    canonical = _MODULE_ALIASES.get(module, module)
    if routed and canonical in ROUTED_MODULES:
        if config_module == _CHUNKING_CONFIG_MODULE and not any(
            spec.get("enabled", True) and _chunking_endpoint_enabled(spec, validation) for spec in specs
        ):
            return []
        return _routed_chain(canonical, result)
    return result


def chain_fingerprint(module, primary=None, *, routed=None):
    """Non-secret identity for cache invalidation after changing model priority."""
    if routed is None:
        routed = auto_routing_enabled()
    chain = get_model_chain(module, primary, routed=routed)
    identity = [(item.model, item.url, item.dimension) for item in chain]
    if module.startswith(_CHUNKING_PREFIX) or module in _MODULE_ALIASES:
        identity = [
            (
                item.model,
                item.url,
                item.dimension,
                item.max_output_tokens,
                item.token_parameter,
                item.json_mode,
                item.send_temperature,
                item.temperature,
                item.disable_thinking,
                item.image_detail,
                item.timeout,
                item.attempts,
            )
            for item in chain
        ]
    if routed and (module in ROUTED_MODULES or module in _MODULE_ALIASES):
        identity = [
            ROUTING_VERSION,
            [
                (
                    item.name,
                    item.model,
                    item.url,
                    item.timeout,
                    item.attempts,
                    item.profile,
                    item.protocol,
                    item.context_window,
                    item.max_output_tokens,
                    item.token_parameter,
                    item.json_mode,
                    item.send_temperature,
                    item.temperature,
                    item.disable_thinking,
                    item.thinking,
                    item.reasoning_effort,
                    item.image_detail,
                    item.image_token_reserve,
                )
                for item in chain
            ],
        ]
    return sha256(json.dumps(identity).encode("utf-8")).hexdigest()


def model_primary(module):
    """Return the first configured candidate (or head candidate) for module, raising if empty."""
    chain = get_model_chain(module)
    if not chain:
        raise ModelFallbackError(module, [(_MESSAGES["empty_chain_source"], _MESSAGES["empty_chain_reason"])])
    if auto_routing_enabled() and (module in ROUTED_MODULES or module in _MODULE_ALIASES):
        return next((candidate for candidate in chain if model_configured(candidate)), chain[0])
    return chain[0]
