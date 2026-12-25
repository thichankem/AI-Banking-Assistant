"""Decode model JSON with consistent number, key and Unicode validation."""

import json
import math


def _reject_nonfinite(_):
    """Raise ValueError when JSON contains NaN, Infinity, or -Infinity constants."""
    raise ValueError("Model JSON contains a non-finite number")


def _finite_float(value):
    """Parse a JSON float string and reject non-finite values."""
    number = float(value)
    if not math.isfinite(number):
        _reject_nonfinite(value)
    return number


def _distinct_keys(pairs):
    """Construct a dict from object pairs while rejecting duplicate keys."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Model JSON contains a duplicate object key")
        result[key] = value
    return result


class ModelJSONDecoder(json.JSONDecoder):
    """JSONDecoder that enforces finite numbers, unique keys, depth bounds, and valid UTF-8 strings."""

    def __init__(self, *, strict=True):
        """Initialize the decoder with strict numeric and duplicate-key hooks."""
        super().__init__(strict=strict, parse_constant=_reject_nonfinite, parse_float=_finite_float,
                         object_pairs_hook=_distinct_keys)

    def raw_decode(self, text, idx=0):
        """Decode one JSON value while rejecting excessive nesting and invalid Unicode surrogates."""
        try:
            value, end = super().raw_decode(text, idx)
        except RecursionError as error:
            raise ValueError("Model JSON is nested too deeply") from error
        pending = [value]
        while pending:
            item = pending.pop()
            if isinstance(item, dict):
                pending.extend(item)
                pending.extend(item.values())
            elif isinstance(item, list):
                pending.extend(item)
            elif isinstance(item, str):
                try:
                    item.encode("utf-8")
                except UnicodeEncodeError as error:
                    raise ValueError("Model JSON contains invalid Unicode") from error
        return value, end
