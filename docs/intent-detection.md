# Smart Intent Detection

Smart Intent Detection classifies a shorthand request before the existing `PromptCompiler` runs.
It is separate from `PromptMode`: the mode selects the deliverable schema (`code`, `image`, or
`content`), while intent describes the action (for example, `debug`, `generate_image`, or
`summarize`).

## Setup and model selection

Detection is opt-in and disabled by default. The interactive startup menu offers setup once, or
run:

```console
promptpump intent configure
```

The setup flow lists installed Ollama chat models, lets you choose an installed model or provide a
custom Ollama tag, checks the connection, and performs a JSON classification smoke test before
saving. A missing model is never pulled automatically; the flow asks for explicit approval first.
You can also configure non-interactively when a model is already installed:

```console
promptpump intent configure --enable --model qwen2.5:1.5b --mode smart
promptpump intent configure --disable
promptpump intent status
promptpump intent models
```

No new Python dependency is required. The classifier uses the same `requests` dependency as the
main Ollama client and sends requests to the configured local endpoint, defaulting to
`http://localhost:11434`.

## Operating modes

| Mode | Behavior |
| --- | --- |
| `off` | Skip classification and use the selected prompt type (legacy behavior). |
| `auto` | Use the predicted prompt type and intent without asking. |
| `smart` | Auto-accept scores at or above the configured threshold; confirm uncertain predictions and ask for clarification when the score is below the lower threshold. |
| `confirm` | Show the prediction and require a choice every time. |

The default thresholds are `0.85` for automatic acceptance and `0.60` for low-confidence
clarification. Ollama confidence is only a heuristic score. The classifier also considers its
explicit confirmation flag, `unknown`/casual predictions, incomplete wording, and alternatives;
the score is not represented as a calibrated probability. Local deterministic checks also ask
when a request points to missing earlier context, an unnamed topic, or an unavailable style sample,
even if Ollama reports high confidence.

Examples:

```console
promptpump run "make this better" --intent-mode smart
promptpump run "create a red fox in a snowy forest" --intent-mode auto
promptpump run "explain recursion" --type content --intent explain
promptpump run "fix the login bug" --type code --intent debug --dry-run
```

An explicit `--type` overrides automatic prompt-type selection. An explicit `--intent` bypasses
classification and is checked against `--type` if both are provided. A clarification is supplied
alongside the original shorthand; it does not replace it. Intent guidance is scoped to the selected
mode, so image and content requests do not receive code-only instructions.

When a non-interactive run needs a decision, PromptPump exits with a clear message and suggests
explicit flags. It never waits for input in a pipeline or CI job. Ollama errors and invalid JSON
fall back to an `unknown` prediction, which smart mode confirms interactively instead of silently
inventing an intent.

## Configuration and local feedback

Settings are stored in `~/.promptpump/config.json` under `intent_detection`, without replacing the
main model preference. Default settings are disabled, local Ollama, `smart` mode, thresholds `0.85`
and `0.60`, a 30-second classifier timeout, and no feedback collection.

Feedback is a separate opt-in. If enabled, only corrections (where the user selects a different
intent) are appended to `~/.promptpump/intent-feedback.jsonl`. The record includes the original
prompt, predicted and selected intent, and UTC timestamp. It is not sent anywhere and is not used
to train a model automatically. Inspect or export it with:

```console
promptpump intent feedback status
promptpump intent feedback show
promptpump intent feedback export --output corrections.jsonl
```

The export command refuses to overwrite an existing path. Fine-tuning remains an optional future
workflow; the standard package does not install GPU training libraries.

## Architecture

- `promptpump/intent/schemas.py` validates the classifier response and settings with standard
  library dataclasses and enums.
- `promptpump/intent/ollama_client.py` handles model discovery, schema-constrained chat, JSON-mode
  fallback for older Ollama servers, timeouts, and explicitly approved downloads.
- `promptpump/intent/classifier.py` classifies user text as data and converts malformed output to
  `unknown`.
- `promptpump/intent/confidence.py` decides whether a smart-mode run needs confirmation.
- `promptpump/intent/confirmation.py` provides interactive choice, alternate intent, clarification,
  and cancellation flows.
- `promptpump/intent/workflow.py` coordinates the classifier and confirmation before workspace
  scanning; `engine.py` remains responsible for prompt compilation.
- `promptpump/intent/feedback.py` stores consented corrections locally.

The classifier output is validated against a strict JSON schema. Its text is not used as a
user-facing response, and user-provided prompt/context are passed as serialized data in a separate
message. The compiler interface adds keyword-only optional parameters, so existing library callers
that do not pass an intent keep their previous behavior. Ollama accepts a JSON Schema through the
chat API's `format` field for structured outputs; see the [official Ollama API documentation](https://github.com/ollama/ollama/blob/main/docs/api.md#structured-outputs).

## Evaluation

`benchmarks/intent_quality.tsv` contains 150 labeled examples across all supported intents,
including informal/short requests and examples marked as requiring confirmation. The deterministic
test suite checks schema validation, mode decisions, CLI-safe behavior, feedback consent, and
compiler compatibility. The model benchmark performs real local inference and reports:

- accuracy, macro precision, macro recall, and macro F1;
- a confusion matrix and unknown-intent detection metrics;
- ambiguity detection precision/recall/F1, confirmation frequency, and false auto-accept rate;
- average inference latency.

Run it from the repository root:

```console
python -m benchmarks.intent_quality --model qwen2.5:1.5b --output intent-results.json
python -m benchmarks.intent_quality --model qwen2.5:1.5b --compare-model qwen2.5:3b
python -m benchmarks.intent_quality --model qwen2.5-coder:7b-instruct-q4_K_M --ambiguous-only --threshold-sweep 0.85,0.90,0.95,0.99
```

The first command uses 150 local inference calls. `--compare-model` runs a second model over the
same corpus. `--ambiguous-only` and `--threshold-sweep` test confirmation behavior on examples
labeled for clarification, using one inference per row and scoring multiple threshold choices. The
confidence score is heuristic and the corpus is a small, manually labeled sample;
benchmark metrics should guide review, not be presented as a universal quality guarantee. No
fine-tuned classifier is included, so no fine-tuning comparison is claimed.

## Troubleshooting

- Start Ollama with `ollama serve`, then check `promptpump intent models`.
- If no chat models are installed, install one yourself or explicitly approve the model pull during
  setup. Any installed Ollama chat model can be selected; smaller instruction models usually have
  lower latency.
- If smart mode asks for a decision in automation, pass `--intent`/`--type` or choose `--intent-mode
  auto` to opt into unattended selection.
- If classification times out, use a smaller installed model or increase the configured timeout.
- Use `promptpump intent configure --disable` to immediately restore the legacy prompt workflow.
