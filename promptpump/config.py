"""Small per-user PromptPump settings, stored in one backward-compatible JSON file."""

from __future__ import annotations

import json
import os
from pathlib import Path

from .intent.schemas import IntentConfiguration

DEFAULT_MODEL = "qwen2.5-coder:7b"


def config_path() -> Path:
    """Return the user-level PromptPump settings file path."""
    return Path.home() / ".promptpump" / "config.json"


def _read_settings() -> dict:
    try:
        value = json.loads(config_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _write_settings(settings: dict) -> Path:
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    return path


def get_model_preference(explicit: str | None = None) -> str:
    """Resolve the model option, environment preference, saved choice, then default."""
    if explicit and explicit.strip():
        return explicit.strip()

    stored = _read_settings().get("model")
    if isinstance(stored, str) and stored.strip():
        return stored.strip()

    from_env = os.getenv("PROMPTPUMP_MODEL", "").strip()
    return from_env or DEFAULT_MODEL


def set_model_preference(model: str) -> Path:
    """Persist a model selected by the user and return the settings file path."""
    settings = _read_settings()
    settings["model"] = model
    return _write_settings(settings)


def get_intent_configuration() -> IntentConfiguration:
    """Load and validate optional intent settings, defaulting to the legacy-safe disabled state."""
    return IntentConfiguration.from_mapping(_read_settings().get("intent_detection", {}))


def has_intent_configuration() -> bool:
    """Whether the user has already answered the optional first-run setup prompt."""
    return "intent_detection" in _read_settings()


def set_intent_configuration(configuration: IntentConfiguration) -> Path:
    """Persist intent settings without replacing the saved main model or future settings."""
    settings = _read_settings()
    settings["intent_detection"] = configuration.to_mapping()
    return _write_settings(settings)
