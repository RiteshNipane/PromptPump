"""Typed intent predictions and configuration, validated without extra dependencies."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Mapping

from ..templates import PromptMode


class IntentType(str, Enum):
    CREATE = "create"
    MODIFY_EXISTING_CODE = "modify_existing_code"
    DEBUG = "debug"
    REFACTOR = "refactor"
    OPTIMIZE_PERFORMANCE = "optimize_performance"
    EXPLAIN = "explain"
    ANALYZE = "analyze"
    SUMMARIZE = "summarize"
    RESEARCH = "research"
    GENERATE_IMAGE = "generate_image"
    WRITE_CONTENT = "write_content"
    UNKNOWN = "unknown"
    CASUAL_CHAT = "casual_chat"


class IntentMode(str, Enum):
    OFF = "off"
    AUTO = "auto"
    SMART = "smart"
    ALWAYS_CONFIRM = "confirm"
    CONFIRM = "confirm"


@dataclass(frozen=True)
class IntentAlternative:
    intent: IntentType
    description: str
    prompt_type: PromptMode | None = None


@dataclass(frozen=True)
class IntentPrediction:
    prompt_type: PromptMode
    primary_intent: IntentType
    alternatives: tuple[IntentAlternative, ...] = ()
    confidence: float = 0.0
    requires_confirmation: bool = False
    reason: str = ""
    clarification_question: str | None = None

    @classmethod
    def from_mapping(cls, value: object) -> "IntentPrediction":
        """Validate untrusted classifier JSON and reject malformed fields."""
        if not isinstance(value, Mapping):
            raise ValueError("classifier response must be a JSON object")
        required = {
            "prompt_type",
            "primary_intent",
            "alternatives",
            "confidence",
            "requires_confirmation",
            "reason",
            "clarification_question",
        }
        if set(value) != required:
            raise ValueError("classifier response has missing or unexpected fields")

        try:
            prompt_type = PromptMode(value["prompt_type"])
            primary_intent = IntentType(value["primary_intent"])
            confidence_value = value["confidence"]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("classifier response has a missing or unknown label") from exc

        if isinstance(confidence_value, bool) or not isinstance(confidence_value, (int, float)):
            raise ValueError("confidence must be a number between 0 and 1")
        confidence = float(confidence_value)
        if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be a finite number between 0 and 1")

        requires_confirmation = value.get("requires_confirmation", False)
        if not isinstance(requires_confirmation, bool):
            raise ValueError("requires_confirmation must be a boolean")

        raw_alternatives = value.get("alternatives", [])
        if not isinstance(raw_alternatives, list):
            raise ValueError("alternatives must be a list")
        if len(raw_alternatives) > 3:
            raise ValueError("alternatives must contain at most three items")
        alternatives: list[IntentAlternative] = []
        for item in raw_alternatives[:3]:
            if not isinstance(item, Mapping):
                raise ValueError("each alternative must be an object")
            if set(item) != {"intent", "description", "prompt_type"}:
                raise ValueError("alternative has missing or unexpected fields")
            try:
                label = IntentType(item["intent"])
                description = item.get("description", "")
                alternative_mode = item.get("prompt_type")
                prompt_mode = PromptMode(alternative_mode) if alternative_mode else None
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError("alternative has a missing or unknown label") from exc
            if not isinstance(description, str):
                raise ValueError("alternative description must be a string")
            alternatives.append(IntentAlternative(label, description[:300], prompt_mode))

        reason = value.get("reason", "")
        question = value.get("clarification_question")
        if not isinstance(reason, str) or (question is not None and not isinstance(question, str)):
            raise ValueError("reason and clarification_question must be strings")

        return cls(
            prompt_type=prompt_type,
            primary_intent=primary_intent,
            alternatives=tuple(alternatives),
            confidence=confidence,
            requires_confirmation=requires_confirmation,
            reason=reason[:500],
            clarification_question=question[:300] if question else None,
        )

    @classmethod
    def safe_fallback(
        cls, prompt_type: PromptMode = PromptMode.CODE, reason: str = "Could not classify safely."
    ) -> "IntentPrediction":
        return cls(prompt_type=prompt_type, primary_intent=IntentType.UNKNOWN, reason=reason)


@dataclass(frozen=True)
class IntentConfirmation:
    intent: IntentType | None
    prompt_type: PromptMode | None
    clarification: str | None = None
    corrected: bool = False
    cancelled: bool = False


@dataclass(frozen=True)
class IntentConfiguration:
    enabled: bool = False
    provider: str = "ollama"
    model: str | None = None
    endpoint: str = "http://localhost:11434"
    mode: IntentMode = IntentMode.SMART
    auto_threshold: float = 0.85
    confirmation_threshold: float = 0.60
    collect_feedback: bool = False
    timeout: float = 30.0

    @classmethod
    def from_mapping(cls, value: object) -> "IntentConfiguration":
        if not isinstance(value, Mapping):
            raise ValueError("intent_detection must be a JSON object")
        enabled = value.get("enabled", False)
        feedback = value.get("collect_feedback", False)
        if not isinstance(enabled, bool) or not isinstance(feedback, bool):
            raise ValueError("enabled and collect_feedback must be booleans")

        for field in ("auto_threshold", "confirmation_threshold", "timeout"):
            if isinstance(value.get(field), bool):
                raise ValueError(f"{field} must be a number")

        model = value.get("model")
        endpoint = value.get("endpoint", "http://localhost:11434")
        provider = value.get("provider", "ollama")
        if model is not None and (not isinstance(model, str) or not model.strip()):
            raise ValueError("model must be a non-empty string or null")
        if not isinstance(endpoint, str) or not endpoint.strip():
            raise ValueError("endpoint must be a non-empty string")
        if not isinstance(provider, str) or provider != "ollama":
            raise ValueError("provider must be 'ollama'")

        try:
            mode = IntentMode(value.get("mode", IntentMode.SMART.value))
            auto_threshold = float(value.get("auto_threshold", 0.85))
            confirm_threshold = float(value.get("confirmation_threshold", 0.60))
            timeout = float(value.get("timeout", 30.0))
        except (TypeError, ValueError) as exc:
            raise ValueError("mode, thresholds, or timeout are invalid") from exc
        if not (0.0 <= confirm_threshold < auto_threshold <= 1.0):
            raise ValueError("thresholds must satisfy 0 <= confirmation < auto <= 1")
        if not (0.1 <= timeout <= 600.0):
            raise ValueError("timeout must be between 0.1 and 600 seconds")

        return cls(
            enabled=enabled,
            provider=provider,
            model=model.strip() if isinstance(model, str) else None,
            endpoint=endpoint.rstrip("/"),
            mode=mode,
            auto_threshold=auto_threshold,
            confirmation_threshold=confirm_threshold,
            collect_feedback=feedback,
            timeout=timeout,
        )

    def to_mapping(self) -> dict[str, Any]:
        data = asdict(self)
        data["mode"] = self.mode.value
        return data
