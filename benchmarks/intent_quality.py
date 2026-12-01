"""Evaluate Smart Intent Detection against the checked-in labelled prompt corpus.

Run from the repository root with ``python -m benchmarks.intent_quality``. This performs
real local Ollama inference and never substitutes fabricated or canned predictions.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from promptpump.intent.classifier import IntentClassifier
from promptpump.intent.confidence import needs_confirmation
from promptpump.intent.ollama_client import IntentOllamaClient, IntentOllamaError
from promptpump.intent.schemas import IntentMode, IntentPrediction, IntentType
from promptpump.templates import PromptMode

DATASET = Path(__file__).with_name("intent_quality.tsv")


def load_dataset(path: Path = DATASET) -> list[dict[str, Any]]:
    """Load and validate the labeled TSV corpus before any inference is run."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row_number, row in enumerate(csv.DictReader(handle, delimiter="\t"), start=2):
            try:
                mode = PromptMode(row["prompt_type"])
                intent = IntentType(row["intent"])
                prompt = row["prompt"].strip()
                expected_confirmation = row["requires_confirmation"].lower()
                if expected_confirmation not in {"true", "false"} or not prompt:
                    raise ValueError
            except (KeyError, ValueError, AttributeError) as exc:
                raise ValueError(f"invalid benchmark label on CSV row {row_number}") from exc
            rows.append({
                "prompt_type": mode,
                "intent": intent,
                "requires_confirmation": expected_confirmation == "true",
                "prompt": prompt,
            })
    if len(rows) < 150:
        raise ValueError(f"benchmark requires at least 150 prompts; found {len(rows)}")
    return rows


def _binary_metrics(actual: list[bool], predicted: list[bool]) -> dict[str, float | int]:
    tp = sum(a and p for a, p in zip(actual, predicted, strict=True))
    fp = sum(not a and p for a, p in zip(actual, predicted, strict=True))
    fn = sum(a and not p for a, p in zip(actual, predicted, strict=True))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "support": sum(actual)}


def score_predictions(
    rows: list[dict[str, Any]],
    predictions: list[IntentPrediction],
    latencies: list[float],
    *,
    auto_threshold: float = 0.85,
    confirmation_threshold: float = 0.60,
) -> dict[str, Any]:
    """Compute multiclass, ambiguity, confirmation, and latency measurements."""
    actual = [row["intent"] for row in rows]
    guessed = [item.primary_intent for item in predictions]
    labels = sorted({*actual, *guessed}, key=lambda item: item.value)
    matrix: dict[str, dict[str, int]] = {}
    precisions: list[float] = []
    recalls: list[float] = []
    f1_scores: list[float] = []
    for label in labels:
        counts = Counter(
            predicted.value
            for expected, predicted in zip(actual, guessed, strict=True)
            if expected == label
        )
        matrix[label.value] = {item.value: counts[item.value] for item in labels}
        tp = sum(expected == label and predicted == label for expected, predicted in zip(actual, guessed, strict=True))
        fp = sum(expected != label and predicted == label for expected, predicted in zip(actual, guessed, strict=True))
        fn = sum(expected == label and predicted != label for expected, predicted in zip(actual, guessed, strict=True))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)

    expected_confirmation = [row["requires_confirmation"] for row in rows]
    predicted_confirmation = [
        needs_confirmation(
            prediction,
            row["prompt"],
            IntentMode.SMART,
            auto_threshold=auto_threshold,
            confirmation_threshold=confirmation_threshold,
        )
        for row, prediction in zip(rows, predictions, strict=True)
    ]
    ambiguous_count = sum(expected_confirmation)
    false_auto_accepts = sum(
        expected and not predicted
        for expected, predicted in zip(expected_confirmation, predicted_confirmation, strict=True)
    )
    unknown_metrics = _binary_metrics(
        [item is IntentType.UNKNOWN for item in actual],
        [item is IntentType.UNKNOWN for item in guessed],
    )
    return {
        "samples": len(rows),
        "confirmation_thresholds": {
            "auto": auto_threshold,
            "clarification": confirmation_threshold,
        },
        "accuracy": sum(expected == predicted for expected, predicted in zip(actual, guessed, strict=True)) / len(rows),
        "macro_precision": sum(precisions) / len(precisions),
        "macro_recall": sum(recalls) / len(recalls),
        "macro_f1": sum(f1_scores) / len(f1_scores),
        "confusion_matrix": matrix,
        "unknown_intent_detection": unknown_metrics,
        "ambiguous_detection": _binary_metrics(expected_confirmation, predicted_confirmation),
        "confirmation_frequency": sum(predicted_confirmation) / len(rows),
        "false_auto_accept_rate": false_auto_accepts / ambiguous_count if ambiguous_count else 0.0,
        "ambiguous_samples": ambiguous_count,
        "average_inference_latency_seconds": sum(latencies) / len(latencies) if latencies else 0.0,
        "latency_sample_count": len(latencies),
        "sample_predictions": [
            {
                "prompt": row["prompt"],
                "expected_intent": row["intent"].value,
                "predicted_intent": prediction.primary_intent.value,
                "expected_confirmation": expected,
                "requires_confirmation": asked,
                "confidence_heuristic": prediction.confidence,
            }
            for row, prediction, expected, asked in zip(
                rows, predictions, expected_confirmation, predicted_confirmation, strict=True
            )
        ],
    }


def evaluate_model(
    rows: list[dict[str, Any]],
    endpoint: str,
    model: str | None,
    timeout: float,
    auto_threshold: float,
    confirmation_threshold: float,
    threshold_sweep: list[float],
) -> dict[str, Any]:
    classifier = IntentClassifier(
        IntentOllamaClient(endpoint, timeout=timeout), model=model, timeout=timeout
    )
    predictions: list[IntentPrediction] = []
    latencies: list[float] = []
    selected_model: str | None = None
    for index, row in enumerate(rows, start=1):
        started = time.perf_counter()
        prediction = classifier.classify(row["prompt"])
        latencies.append(time.perf_counter() - started)
        selected_model = classifier.model
        predictions.append(prediction)
        print(f"[{index}/{len(rows)}] {prediction.primary_intent.value}", file=sys.stderr)
    report = {
        "model": selected_model,
        **score_predictions(
            rows,
            predictions,
            latencies,
            auto_threshold=auto_threshold,
            confirmation_threshold=confirmation_threshold,
        ),
    }
    if threshold_sweep:
        report["auto_threshold_sweep"] = []
        for threshold in threshold_sweep:
            metrics = score_predictions(
                rows,
                predictions,
                latencies,
                auto_threshold=threshold,
                confirmation_threshold=confirmation_threshold,
            )
            report["auto_threshold_sweep"].append({
                "auto_threshold": threshold,
                "ambiguous_detection": metrics["ambiguous_detection"],
                "confirmation_frequency": metrics["confirmation_frequency"],
                "false_auto_accept_rate": metrics["false_auto_accept_rate"],
            })
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="http://localhost:11434", help="Ollama endpoint")
    parser.add_argument("--model", help="Installed primary Ollama model; defaults to configured/smallest model")
    parser.add_argument("--compare-model", help="Optional installed Ollama model to compare on the same prompts")
    parser.add_argument("--timeout", type=float, default=60.0, help="Per-prompt Ollama timeout in seconds")
    parser.add_argument("--auto-threshold", type=float, default=0.85, help="Smart-mode auto-accept threshold")
    parser.add_argument("--confirmation-threshold", type=float, default=0.60, help="Low-confidence clarification threshold")
    parser.add_argument("--threshold-sweep", help="Comma-separated auto thresholds to score from the same predictions")
    parser.add_argument("--ambiguous-only", action="store_true", help="Run only corpus rows labeled as requiring confirmation")
    parser.add_argument("--dataset", type=Path, default=DATASET, help="TSV benchmark dataset path")
    parser.add_argument("--output", type=Path, help="Write the measured JSON report to a new file")
    args = parser.parse_args()
    try:
        rows = load_dataset(args.dataset)
        if args.ambiguous_only:
            rows = [row for row in rows if row["requires_confirmation"]]
            if not rows:
                raise ValueError("dataset has no prompts marked as requiring confirmation")
        if not 0 <= args.confirmation_threshold < args.auto_threshold <= 1:
            raise ValueError("thresholds must satisfy 0 <= confirmation < auto <= 1")
        sweep = [float(item.strip()) for item in args.threshold_sweep.split(",")] if args.threshold_sweep else []
        if any(not args.confirmation_threshold < value <= 1 for value in sweep):
            raise ValueError("every swept auto threshold must be greater than confirmation and at most 1")
        try:
            dataset_label = args.dataset.resolve().relative_to(Path.cwd().resolve()).as_posix()
        except ValueError:
            dataset_label = args.dataset.name
        report: dict[str, Any] = {
            "evaluation": "PromptPump intent classifier; local Ollama inference only",
            "evaluated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "dataset": dataset_label,
            "dataset_size": len(rows),
            "confidence_note": "Ollama confidence values are heuristic scores, not calibrated probabilities.",
            "primary": evaluate_model(
                rows,
                args.endpoint,
                args.model,
                args.timeout,
                args.auto_threshold,
                args.confirmation_threshold,
                sweep,
            ),
        }
        if args.compare_model:
            report["comparison"] = evaluate_model(
                rows,
                args.endpoint,
                args.compare_model,
                args.timeout,
                args.auto_threshold,
                args.confirmation_threshold,
                sweep,
            )
    except (OSError, ValueError, IntentOllamaError) as exc:
        print(f"Benchmark failed: {exc}", file=sys.stderr)
        return 1

    rendered = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        if args.output.exists():
            print(f"Refusing to overwrite existing report: {args.output}", file=sys.stderr)
            return 2
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
        print(f"Wrote measured report to {args.output}")
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
