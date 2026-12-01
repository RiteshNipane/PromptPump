"""Intent-aware compiler guidance, kept separate from model inference and the CLI."""

from __future__ import annotations

_CODE_RULES: dict[str, str] = {
    "create": (
        "Design the requested functionality, match the project's conventions, include the "
        "necessary data flow and tests, and avoid unrelated features."
    ),
    "modify_existing_code": (
        "Understand the existing implementation first. Preserve unrelated behavior and public "
        "APIs, make only the requested change, and follow the project's established conventions."
    ),
    "debug": (
        "Identify the likely root cause, connect it to observable evidence, and propose a targeted "
        "fix with a regression check. Avoid unrelated rewrites."
    ),
    "refactor": (
        "Improve organization and readability while preserving externally visible behavior and "
        "compatibility. Keep the refactor limited to the requested scope."
    ),
    "optimize_performance": (
        "Identify the relevant bottleneck before proposing changes. Improve complexity or resource "
        "use only where justified, and preserve expected behavior."
    ),
    "explain": (
        "Explain the existing implementation from available evidence. Do not propose code changes "
        "unless the user also requested them."
    ),
    "analyze": (
        "Analyze the requested behavior or code using evidence from the workspace. Separate facts, "
        "risks, and assumptions; do not invent findings or add unrequested edits."
    ),
}

_CONTENT_RULES: dict[str, str] = {
    "write_content": (
        "Shape a finished writing prompt around the user's requested form, purpose, audience, "
        "voice, and constraints; do not invent specific facts."
    ),
    "summarize": (
        "Ask the downstream model to summarize only the supplied or identified source material, "
        "preserving key points and uncertainty without introducing new claims."
    ),
    "research": (
        "Ask for verifiable research with sources and clear separation between sourced facts and "
        "inference. Never fabricate citations or claim browsing occurred when it did not."
    ),
    "explain": "Ask for an explanation at the requested level, with examples only when they help.",
    "analyze": (
        "Ask for a structured analysis that distinguishes evidence, interpretation, limitations, "
        "and unanswered questions."
    ),
}


def render_intent_instructions(intent: str | None, prompt_type: str) -> str:
    """Return scoped compiler guidance, or an empty string for unknown/mismatched intents."""
    if not intent:
        return ""
    normalized_mode = getattr(prompt_type, "value", prompt_type)
    rules = _CODE_RULES if normalized_mode == "code" else _CONTENT_RULES if normalized_mode == "content" else {}
    if normalized_mode == "image" and intent == "generate_image":
        return (
            "Enhance the user's image-generation prompt only; specify visual details faithfully "
            "and do not ask the downstream model to build an application or write code."
        )
    return rules.get(str(getattr(intent, "value", intent)), "")
