"""Terminal confirmation for uncertain or user-requested intent detection."""

from __future__ import annotations

from collections.abc import Callable

import typer
from rich.console import Console
from rich.markup import escape

from ..templates import PromptMode
from .confidence import needs_confirmation
from .schemas import IntentConfirmation, IntentMode, IntentPrediction, IntentType

_LABELS = {
    IntentType.CREATE: "Create new functionality",
    IntentType.MODIFY_EXISTING_CODE: "Modify existing code",
    IntentType.DEBUG: "Debug a problem",
    IntentType.REFACTOR: "Refactor code",
    IntentType.OPTIMIZE_PERFORMANCE: "Optimize performance",
    IntentType.EXPLAIN: "Explain something",
    IntentType.ANALYZE: "Analyze or review",
    IntentType.SUMMARIZE: "Summarize material",
    IntentType.RESEARCH: "Research a topic",
    IntentType.GENERATE_IMAGE: "Generate an image prompt",
    IntentType.WRITE_CONTENT: "Write content",
    IntentType.UNKNOWN: "Something else / still unclear",
    IntentType.CASUAL_CHAT: "Casual chat (not a prompt task)",
}


class ConfirmationRequiredError(RuntimeError):
    """A non-interactive run needs an explicit intent because classification is uncertain."""


def prompt_type_for_intent(intent: IntentType, fallback: PromptMode) -> PromptMode | None:
    if intent is IntentType.GENERATE_IMAGE:
        return PromptMode.IMAGE
    if intent in {IntentType.WRITE_CONTENT, IntentType.SUMMARIZE, IntentType.RESEARCH}:
        return PromptMode.CONTENT
    if intent in {
        IntentType.CREATE, IntentType.MODIFY_EXISTING_CODE, IntentType.DEBUG,
        IntentType.REFACTOR, IntentType.OPTIMIZE_PERFORMANCE,
    }:
        return PromptMode.CODE
    if intent in {IntentType.EXPLAIN, IntentType.ANALYZE}:
        return fallback
    return None


def confirm_prediction(
    prediction: IntentPrediction,
    prompt: str,
    mode: IntentMode,
    *,
    console: Console,
    input_fn: Callable[..., str] = typer.prompt,
    is_tty: bool = True,
    auto_threshold: float = 0.85,
    confirmation_threshold: float = 0.60,
) -> IntentConfirmation:
    """Accept a confident guess or ask the user to pick, clarify, or cancel."""
    ask = needs_confirmation(
        prediction,
        prompt,
        mode,
        auto_threshold=auto_threshold,
        confirmation_threshold=confirmation_threshold,
    )
    if not ask:
        return IntentConfirmation(prediction.primary_intent, prediction.prompt_type)
    if not is_tty:
        raise ConfirmationRequiredError(
            "Intent is uncertain and this run has no interactive input. Rerun in a terminal "
            "with --intent-mode confirm, or pass --type and --intent explicitly."
        )

    console.print("[bold]Check the detected request:[/bold]")
    console.print(f"Prompt type: [cyan]{escape(prediction.prompt_type.value)}[/cyan]")
    console.print(f"Likely intent: [cyan]{escape(_LABELS[prediction.primary_intent])}[/cyan]")
    console.print(
        f"Model heuristic score: {prediction.confidence:.0%} "
        "[dim](not a calibrated probability)[/dim]"
    )
    if prediction.reason:
        console.print(f"Reason: {escape(prediction.reason)}")
    if prediction.confidence < confirmation_threshold and prediction.clarification_question:
        console.print(escape(prediction.clarification_question))

    options: list[tuple[IntentType, PromptMode | None, str]] = [
        (prediction.primary_intent, prediction.prompt_type, _LABELS[prediction.primary_intent])
    ]
    for alternative in prediction.alternatives:
        item = (alternative.intent, alternative.prompt_type, alternative.description or _LABELS[alternative.intent])
        if item[0] != prediction.primary_intent and item not in options:
            options.append(item)
    for number, (intent, prompt_type, description) in enumerate(options, start=1):
        suffix = f" [{prompt_type.value}]" if prompt_type else ""
        console.print(f"  [{number}] {escape(description)}{suffix}")
    console.print("  [0] Choose another intent")
    console.print("  [c] Add clarification")
    console.print("  [x] Cancel")

    default_choice = "c" if prediction.confidence < confirmation_threshold else "1"
    choice = input_fn("Select intent", default=default_choice).strip().lower()
    if choice == "x":
        return IntentConfirmation(None, None, cancelled=True)
    if choice == "c":
        clarification = input_fn(
            prediction.clarification_question or "What should PromptPump understand?", default=""
        ).strip()
        if not clarification:
            raise ConfirmationRequiredError("Clarification cannot be empty.")
        return IntentConfirmation(None, prediction.prompt_type, clarification=clarification)
    if choice == "0":
        intents = [item for item in IntentType if item not in {IntentType.UNKNOWN}]
        for number, intent in enumerate(intents, start=1):
            console.print(f"  [{number}] {_LABELS[intent]} ({intent.value})")
        raw = input_fn("Choose intent", type=int)
        if not isinstance(raw, int) or not 1 <= raw <= len(intents):
            raise ConfirmationRequiredError("Choose a listed intent number.")
        selected = intents[raw - 1]
        selected_mode = prompt_type_for_intent(selected, prediction.prompt_type)
        if selected_mode is None:
            raise ConfirmationRequiredError(
                "PromptPump enhances code, image, and content-generation prompts; casual chat "
                "does not have a prompt workflow."
            )
        return IntentConfirmation(selected, selected_mode, corrected=True)

    try:
        index = int(choice) - 1
        selected_intent, selected_mode, _ = options[index]
    except (ValueError, IndexError) as exc:
        raise ConfirmationRequiredError("Choose one of the listed options.") from exc
    if selected_intent in {IntentType.UNKNOWN, IntentType.CASUAL_CHAT}:
        raise ConfirmationRequiredError(
            "The selected intent is not an actionable PromptPump workflow; clarify the request "
            "or choose another intent."
        )
    selected_mode = selected_mode or prompt_type_for_intent(selected_intent, prediction.prompt_type)
    if selected_mode is None:
        raise ConfirmationRequiredError("Select a code, image, or content prompt workflow.")
    return IntentConfirmation(
        selected_intent,
        selected_mode,
        corrected=selected_intent != prediction.primary_intent or selected_mode != prediction.prompt_type,
    )
