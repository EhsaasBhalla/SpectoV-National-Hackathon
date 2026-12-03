"""Shared JSON request-body parsing and validation helpers for Flask blueprints."""

from __future__ import annotations

from typing import Any, Dict, Optional

from flask import request


def parse_json_object(*, allow_empty: bool = True) -> Dict[str, Any]:
    """Parse the incoming HTTP body strictly into a dict or raise ValueError (HTTP 400)."""
    raw_bytes = request.get_data()
    if not raw_bytes or not raw_bytes.strip():
        if allow_empty:
            return {}
        raise ValueError("Request body must be a non-empty JSON object.")
    parsed = request.get_json(silent=True)
    if parsed is None:
        raise ValueError("Malformed JSON request body.")
    if not isinstance(parsed, dict):
        raise ValueError("Request body must be a JSON object.")
    return parsed


def optional_dict_field(body: Dict[str, Any], *keys: str) -> Optional[Dict[str, Any]]:
    """Return the first present field matching ``keys``, verifying it is None or a JSON object."""
    for key in keys:
        if key in body:
            val = body[key]
            if val is None:
                return None
            if not isinstance(val, dict):
                raise ValueError(f"Field '{key}' must be a JSON object.")
            return val
    return None
