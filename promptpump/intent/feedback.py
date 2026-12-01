"""Consent-gated, local-only storage for explicit intent corrections."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..config import config_path
from .schemas import IntentType


def feedback_path() -> Path:
    return config_path().parent / "intent-feedback.jsonl"


def record_correction(
    *,
    enabled: bool,
    original_prompt: str,
    predicted_intent: IntentType,
    selected_intent: IntentType,
) -> Path | None:
    """Append a correction only after the user has opted in; never send it remotely."""
    if not enabled or predicted_intent == selected_intent:
        return None
    path = feedback_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "original_prompt": original_prompt,
        "predicted_intent": predicted_intent.value,
        "selected_intent": selected_intent.value,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return path


def read_feedback(path: Path | None = None) -> list[dict[str, Any]]:
    source = path or feedback_path()
    if not source.exists():
        return []
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except ValueError as exc:
            raise ValueError(f"invalid feedback JSON on line {line_number}") from exc
        if not isinstance(value, dict):
            raise ValueError(f"feedback line {line_number} is not an object")
        records.append(value)
    return records


def export_feedback(destination: Path) -> int:
    records = read_feedback()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records),
        encoding="utf-8",
    )
    return len(records)
