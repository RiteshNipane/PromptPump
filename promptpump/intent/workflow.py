"""Orchestrate optional intent classification before the existing prompt compiler."""

from __future__ import annotations

from dataclasses import dataclass

from rich.console import Console

from ..templates import PromptMode
from .classifier import IntentClassifier
from .confirmation import ConfirmationRequiredError, confirm_prediction, prompt_type_for_intent
from .ollama_client import IntentOllamaClient, IntentOllamaError
from .schemas import IntentConfiguration, IntentMode, IntentPrediction, IntentType


@dataclass(frozen=True)
class IntentResolution:
    prompt_type: PromptMode
    intent: IntentType | None = None
    clarification: str | None = None
    prediction: IntentPrediction | None = None
    corrected: bool = False
    cancelled: bool = False
    warning: str | None = None


def resolve_intent(
    prompt: str,
    configuration: IntentConfiguration,
    *,
    requested_mode: IntentMode | None = None,
    explicit_prompt_type: PromptMode | None = None,
    explicit_intent: IntentType | None = None,
    console: Console,
    is_tty: bool,
) -> IntentResolution:
    """Classify and confirm before context scanning; no model call occurs when disabled."""
    fallback_mode = explicit_prompt_type or PromptMode.CODE
    if explicit_intent is not None:
        selected_mode = prompt_type_for_intent(explicit_intent, fallback_mode)
        if selected_mode is None:
            raise ValueError("casual chat and unknown are not actionable PromptPump intents")
        if explicit_prompt_type is not None and selected_mode is not explicit_prompt_type:
            raise ValueError(
                f"--intent {explicit_intent.value} conflicts with --type {explicit_prompt_type.value}"
            )
        return IntentResolution(selected_mode, explicit_intent)

    if requested_mode is not None:
        mode = requested_mode
    elif configuration.enabled:
        mode = configuration.mode
    else:
        mode = IntentMode.OFF
    if mode is IntentMode.OFF:
        return IntentResolution(fallback_mode)

    classifier = IntentClassifier(
        IntentOllamaClient(configuration.endpoint, timeout=configuration.timeout),
        model=configuration.model,
        timeout=configuration.timeout,
    )
    try:
        prediction = classifier.classify(prompt, forced_mode=explicit_prompt_type)
    except IntentOllamaError as exc:
        return IntentResolution(
            fallback_mode,
            warning=f"Smart intent detection was skipped: {exc}",
        )

    try:
        confirmation = confirm_prediction(
            prediction,
            prompt,
            mode,
            console=console,
            is_tty=is_tty,
            auto_threshold=configuration.auto_threshold,
            confirmation_threshold=configuration.confirmation_threshold,
        )
        clarification = confirmation.clarification
        corrected = confirmation.corrected
        if clarification:
            try:
                prediction = classifier.classify(
                    prompt,
                    forced_mode=explicit_prompt_type,
                    context=clarification,
                )
            except IntentOllamaError as exc:
                return IntentResolution(
                    explicit_prompt_type or prediction.prompt_type,
                    clarification=clarification,
                    prediction=prediction,
                    warning=(
                        "Could not reclassify after clarification; no intent was assumed. "
                        f"The clarification will still be passed to the compiler. {exc}"
                    ),
                )
            confirmation = confirm_prediction(
                prediction,
                prompt,
                IntentMode.ALWAYS_CONFIRM,
                console=console,
                is_tty=is_tty,
                auto_threshold=configuration.auto_threshold,
                confirmation_threshold=configuration.confirmation_threshold,
            )
            corrected = confirmation.corrected
            if confirmation.clarification:
                raise ConfirmationRequiredError(
                    "Please choose a listed intent after providing clarification."
                )
        if confirmation.cancelled:
            return IntentResolution(
                explicit_prompt_type or prediction.prompt_type,
                prediction=prediction,
                cancelled=True,
            )
        final_mode = explicit_prompt_type or confirmation.prompt_type or prediction.prompt_type
        final_intent = confirmation.intent
        if final_intent in {IntentType.UNKNOWN, IntentType.CASUAL_CHAT}:
            final_intent = None
        return IntentResolution(
            final_mode,
            final_intent,
            clarification=clarification,
            prediction=prediction,
            corrected=corrected,
        )
    except ConfirmationRequiredError:
        raise
