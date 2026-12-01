"""Conservative confirmation decisions for heuristic LLM confidence scores."""

from __future__ import annotations

import re

from .schemas import IntentMode, IntentPrediction, IntentType

_VAGUE_REQUESTS = (
    re.compile(r"^\s*(make|do|fix|change|improve|help|update|work on)\s+(this|that|it|thing)?\s*[.!?]*\s*$", re.I),
    re.compile(r"^\s*(make it better|fix this|help me|do it|improve this)\s*[.!?]*\s*$", re.I),
)
_UNRESOLVED_CONTEXT = re.compile(
    r"\b(?:the current one|that one|the other thing|"
    r"the thing (?:we|i) (?:discussed|talked about)|what (?:we|i) meant|"
    r"(?:as|like) we (?:discussed|talked about)|this topic|sound like us|"
    r"handle it|help me with (?:this|that)|make (?:it|this|that) (?:better|more \w+|work better)|"
    r"fix the stuff from (?:b4|before)|app feels slow(?: lately)?|"
    r"tell me if anything seems (?:wrong|risky))\b",
    re.IGNORECASE,
)


def is_obviously_incomplete(prompt: str) -> bool:
    """Catch missing objectives and unresolved references without trusting model confidence."""
    stripped = prompt.strip()
    return (
        len(stripped) < 4
        or any(pattern.fullmatch(stripped) for pattern in _VAGUE_REQUESTS)
        or _UNRESOLVED_CONTEXT.search(stripped) is not None
    )


def needs_confirmation(
    prediction: IntentPrediction,
    prompt: str,
    mode: IntentMode,
    *,
    auto_threshold: float = 0.85,
    confirmation_threshold: float = 0.60,
) -> bool:
    """Choose whether to ask, considering confidence, ambiguity, and incomplete input."""
    if mode in {IntentMode.OFF, IntentMode.AUTO}:
        return False
    if mode is IntentMode.ALWAYS_CONFIRM:
        return True
    if (
        prediction.primary_intent in {IntentType.UNKNOWN, IntentType.CASUAL_CHAT}
        or prediction.requires_confirmation
        or prediction.confidence < auto_threshold
        or is_obviously_incomplete(prompt)
    ):
        return True

    primary_mode = prediction.prompt_type.value
    return any(
        alternative.prompt_type is not None
        and alternative.prompt_type.value != primary_mode
        for alternative in prediction.alternatives
    )
