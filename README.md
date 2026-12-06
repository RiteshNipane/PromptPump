<div align="center">

# ⚡ PromptPump

**Enhance your prompt from a one-line idea into a production-grade coding prompt.**

[![PyPI](https://img.shields.io/pypi/v/promptpump)](https://pypi.org/project/promptpump/)
[![Python](https://img.shields.io/pypi/pyversions/promptpump)](https://pypi.org/project/promptpump/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**Current release: [v2.3.0](https://github.com/RiteshNipane/PromptPump/releases/tag/v2.3.0) · [PyPI](https://pypi.org/project/promptpump/2.3.0/).**

100% local · no API keys · prompts stay on your machine

</div>

```text
promptpump run "add source citations to each RAG answer" --stack fastapi
```

---

## Why PromptPump?

Generative AI tools are only as good as the prompt you give them. A short request like *"add a pause menu"*, *"a fox in a snowy forest"*, or *"write a tense opening scene"* can leave important details unspecified.

A great prompt has **structure** (role, objective, constraints, output format) and **context** (what your project actually looks like). Writing that by hand every time is slow, so people skip it.

PromptPump provides three prompt types, selected from the startup menu or with `--type`:

1. **Code** lets you choose a new project (no scan) or an ongoing project (confirm or change the workspace, then add file-aware guidance and optional stack rules).
2. **Image** structures the subject, visual style, composition, lighting, and relevant constraints.
3. **Content** shapes stories, scripts, articles, and other writing around audience, structure, voice, and boundaries.

PromptPump compiles these prompts locally with Ollama and can copy the enhanced prompt to your clipboard.

### How PromptPump structures requests

| Without PromptPump | With PromptPump |
| --- | --- |
| *"add a pause menu"* | Role, measurable objective, success criteria, out-of-scope list |
| Image request is vague | Clear subject, style, composition, and lighting directions |
| Story request has no shape | Audience, narrative structure, voice, and constraints are explicit |
| Code model guesses your file layout | Real file tree and function signatures from **your** repo |
| Re-invents helpers it can see | Code mode is told to **reuse existing functions** |
| Silent assumptions | Unknowns listed under *Assumptions (verify before coding)* |
| Feature creep | Explicit scope rules and "files not to touch" |
| Rambling replies | Exact output format you want back (files, diffs, test plan) |

The goal is to reduce clarification rounds, wrong guesses, and cleanup. PromptPump does not
guarantee those outcomes; see the small code-generation pilot under [Evaluation status](#evaluation-status).

> PromptPump improves the *input*. Output quality still depends on the model that runs your final prompt, and the compiling model's reasoning. Always review the generated prompt before using it (see [Tips](#tips-for-best-results)).

---

## Install

**Requirements:** Python 3.10+ and [Ollama](https://ollama.com/download) (Windows, macOS, Linux).

### 1. Install any local Ollama chat model

```bash
ollama list                         # use a model you already have
ollama pull qwen2.5-coder:7b       # optional code-focused choice
# or: ollama pull deepseek-r1:8b    # optional reasoning-model choice
```

PromptPump checks Ollama for installed chat models. It prefers the configured model when it is
available; if not, it automatically selects an installed alternative such as DeepSeek-R1. It does
not download models for you. See the [Ollama model and VRAM guide](https://github.com/RiteshNipane/PromptPump/blob/main/docs/ollama-models.md) for
popular choices across 4–32 GB GPUs.

### 2. Install PromptPump

**Windows (PowerShell or cmd)**

```powershell
python -m pip install --user pipx
python -m pipx ensurepath
# close and reopen the terminal, then:
pipx install promptpump
```

**macOS / Linux**

```bash
python3 -m pip install --user pipx
python3 -m pipx ensurepath
# restart your shell, then:
pipx install promptpump
```

Plain pip works too: `pip install promptpump`. Linux clipboard support needs `xclip` or `xsel` (`sudo apt install xclip`).

### 3. Verify

```bash
promptpump --version
promptpump doctor        # checks Ollama and reports the selected installed model
promptpump model --list  # lists installed chat models
```

Use `promptpump model` to choose and save the current model, or `promptpump model deepseek-r1:14b` to set one directly. The interactive menu and interactive `promptpump run` ask which model to use when multiple chat models are installed. Noninteractive runs select an installed model automatically. The saved preference is stored in `~/.promptpump/config.json`. An explicit `--model` overrides the saved choice. `PROMPTPUMP_MODEL` supplies the initial preference when no model has been saved. If the requested model is missing, PromptPump reports and uses another installed chat model.

---

## Quick start

In the interactive menu, choose whether code work is a new or ongoing project. For an ongoing
project, PromptPump confirms the current folder and lets you enter another path if needed. For a
new project, it skips scanning. Direct `promptpump run` commands default to ongoing; use
`--path` to choose a workspace or `--project-type new` to skip the scan.

```bash
cd my-project
promptpump run "add jwt auth to the api" --stack fastapi --stack python
```

The compiled prompt is printed and copied to your clipboard. Paste it into your AI assistant.

Run `promptpump` with no arguments to open the interactive menu. If Ollama has multiple chat
models, the menu asks which one to use before you choose a prompt type. You can also choose a mode
directly:

```bash
promptpump run "a tiny astronaut tending a garden on the moon" --type image
promptpump run "write a 3-scene mystery short film set in a night train" --type content
```

Image and content modes do not scan the current folder. Code mode remains the default. Use an
instruction-following Ollama model suited to creative prompting (for example, `--model qwen2.5:7b`
if installed); PromptPump enhances prompts and does not generate the final image or story itself.

### Smart Intent Detection

Smart Intent Detection is an optional Ollama-powered step that classifies the requested output
and intent before compilation. It is **off by default** to preserve the current workflow. The
interactive menu offers setup once; setup lists installed chat models and checks the selected
model's structured JSON response. No model is downloaded unless you explicitly approve it.

```bash
promptpump intent configure             # interactive model, mode, and feedback setup
promptpump intent configure --enable --model qwen2.5:1.5b --mode smart
promptpump intent status
promptpump intent models
```

The `smart` mode automatically accepts scores at or above `0.85` and asks for confirmation below
that threshold. Below `0.60`, it defaults to asking for clarification. Scores are model-reported
heuristics, not calibrated probabilities. `confirm` always asks, `auto` always proceeds, and
`off` skips classification. Thresholds and timeout can be changed during `intent configure`.

```bash
promptpump run "make this better" --intent-mode smart
promptpump run "a futuristic city at night" --intent-mode auto
promptpump run "explain this module" --type code --intent explain
promptpump run "a fox in a snowy forest" --intent generate_image --dry-run
```

An explicit `--type` fixes the prompt workflow; `--intent` skips classification and supplies an
intent directly. In a non-interactive shell, uncertain `smart` or `confirm` runs stop with a
rerun instruction rather than waiting for input. The original request is always retained as the
compiler input; a selected intent only adds relevant guidance. Image and content guidance never
adds code-generation instructions.

Correction collection is disabled by default and is separately consent-gated. When enabled,
corrections are saved only in `~/.promptpump/intent-feedback.jsonl`; they are never sent to a
service. Review or export the records with `promptpump intent feedback show` and
`promptpump intent feedback export --output corrections.jsonl`. Fine-tuning is not part of the
standard install and feedback is never used to retrain automatically. See
[Smart Intent Detection details](docs/intent-detection.md).

Local models can take a minute or two on CPU. If a run takes over two minutes (or approaches its timeout), PromptPump suggests switching models. After a run, it also suggests a smaller installed model when decode speed is below 5 tokens/s. Use `promptpump model` to select one, or `--timeout 900` for big models on slow machines.

### Examples

```bash
# Combine stacks
promptpump run "add a pause menu with resume and quit" --stack pygame --stack python

# Scan another folder
promptpump run "add rate limiting" --path ../my-api --stack fastapi

# Pipe to a file (progress goes to stderr, the prompt to stdout)
promptpump run "refactor the db layer" --no-copy > prompt.md

# Inspect exactly what would be sent to the model, without calling it
promptpump run "add caching" --dry-run

# Use a different model or a remote Ollama host
promptpump run "write tests for utils" -m qwen2.5-coder:14b --host http://192.168.1.20:11434

# Start a code prompt for a new project without scanning the current folder
promptpump run "create a small 2D car game" --project-type new
```

#### Interactive image-generation example

![PromptPump selecting an installed Ollama model and enhancing an image-generation prompt](docs/images/interactive-image-generation-example.png)

### Terminal examples captured with v2.2.0

Image mode expands a short description into a prompt for an image-generation model:

![PromptPump 2.2.0 enhancing an image-generation prompt](docs/images/promptpump-2.2.0-image-generation.png)

For a new code project, choose **Code generation** and then **New project**. These screenshots
show the generated e-commerce project prompt across two terminal screens:

![PromptPump 2.2.0 generating a new-project code prompt, first screen](docs/images/promptpump-2.2.0-code-new-project-1.png)

![PromptPump 2.2.0 generating a new-project code prompt, second screen](docs/images/promptpump-2.2.0-code-new-project-2.png)

List the built-in stack profiles with `promptpump stacks`:

![PromptPump 2.2.0 stack profile list](docs/images/promptpump-2.2.0-stack-list.png)

### Example output (abridged)

Input: `promptpump run "add source citations to each RAG answer" --stack fastapi`

```xml
<role_definition>
You are a senior Python engineer with expertise in FastAPI and retrieval systems...
</role_definition>

<task_objective>
Ensure every answer returned by the API cites the source documents it was built from.
Success criteria: ... Out of scope: ingestion, retrieval and ranking changes.
</task_objective>

<codebase_context>
File tree: api/main.py, eval/metrics.py, ...
Python modules (public API):
- api/main.py: class QueryResponse(BaseModel), def query_rag(request: QueryRequest)
- eval/metrics.py: def extract_citations(answer: str) -> set[str], ...
</codebase_context>

<architectural_specifications> ... reuse extract_citations from eval/metrics.py ... </architectural_specifications>
<implementation_steps> 1. ... 2. ... </implementation_steps>
<constraints_and_guardrails> ... Assumptions (verify before coding): ... </constraints_and_guardrails>
<expected_output_format> ... </expected_output_format>
```

Creative modes use different sections. For example, `--type image` structures visual subject,
style, composition, and lighting, while `--type content` structures audience, format, and voice.
Neither mode includes codebase context:

```bash
promptpump run "a fox in a snowy forest at dusk" --type image
```

---

## Command reference

| Command | Description |
| --- | --- |
| `promptpump run "<prompt>"` | Compile a shorthand prompt into a master prompt |
| `promptpump` or `promptpump menu` | Open the interactive code/image/content selector |
| `promptpump model` | Interactively choose and save the current installed model |
| `promptpump model <name>` | Set a specific installed chat model as the saved default |
| `promptpump model --list` | List installed chat models |
| `promptpump stacks` | List available stack profiles |
| `promptpump doctor` | Check Ollama connectivity and model availability |
| `promptpump telemetry` | Measure TTFT, tokens/sec, token counts, and peak GPU memory on your machine |
| `promptpump intent status` | Show local intent settings and model availability |
| `promptpump intent configure` | Configure optional intent classification and confirmation |
| `promptpump intent models` | List Ollama models available to the intent classifier |
| `promptpump intent feedback export` | Export consented local corrections to JSONL |
| `promptpump --version` | Show the installed version |

### `run` options

| Option | Default | Description |
| --- | --- | --- |
| `--type` | inferred when intent detection is enabled; otherwise `code` | Explicitly select `code`, `image`, or `content` |
| `--intent-mode` | saved setting or `off` | Intent handling: `off`, `auto`, `smart`, or `confirm` |
| `--intent` | none | Explicit intent override; bypasses classifier inference |
| `--stack`, `-s` | none | Inject stack rules; repeatable |
| `--copy / --no-copy` | copy | Copy the result to the clipboard |
| `--path`, `-p` | `.` | Project directory to scan |
| `--project-type` | `ongoing` | For code prompts, use `new` to skip scanning or `ongoing` to include workspace context |
| `--model`, `-m` | saved model or `qwen2.5-coder:7b` | Per-run Ollama model override; uses `PROMPTPUMP_MODEL` as the initial preference when nothing is saved, then falls back to an installed chat model if unavailable |
| `--host` | `http://localhost:11434` | Ollama URL (env `PROMPTPUMP_HOST`) |
| `--max-context-tokens` | `3000` | Budget for the workspace snapshot |
| `--ground / --no-ground` | ground | Overwrite `<codebase_context>` with deterministic scan facts |
| `--timeout` | `300` | Seconds to wait for the model |
| `--num-ctx` | `8192` | Model context window (env `PROMPTPUMP_NUM_CTX`); lower it to save memory |
| `--rank / --no-rank` | rank | Pack the context budget by BM25 relevance to your prompt |
| `--stats` | off | Show token budget, input-reduction %, and model-side telemetry |
| `--tokenizer` | `heuristic` | Token counter: `heuristic`, `tiktoken` (needs `pip install 'promptpump[tokens]'`), `auto` |
| `--output`, `-o` | stdout | Write the prompt to a file (UTF-8) instead of printing it |
| `--log` | none | Save the warnings and stats shown on stderr to a file (UTF-8) |
| `--dry-run` | off | Print the payload and exit without calling the model |

### Stack profiles

Profiles cover common languages, frameworks, libraries, and tools. The names accepted by
`--stack` are:

- **Languages:** `python`, `javascript`, `typescript`, `java`, `kotlin`, `csharp`, `go`,
  `rust`, `c`, `cpp`, `php`, `ruby`, `swift`, `dart`, `scala`, `elixir`, `r`, `sql`, `bash`
- **Web and application frameworks:** `fastapi`, `django`, `flask`, `spring`, `aspnet`,
  `rails`, `laravel`, `react`, `nextjs`, `angular`, `vue`, `svelte`, `express`, `nestjs`,
  `react-native`, `flutter`, `electron`
- **Libraries, databases, and tools:** `pydantic`, `sqlalchemy`, `redis`, `celery`, `pandas`,
  `scikit-learn`, `pytorch`, `tensorflow`, `transformers`, `pygame`, `graphql`, `grpc`,
  `pytest`, `playwright`, `postgresql`, `mysql`, `mongodb`, `docker`, `terraform`, `node`

Use `promptpump stacks` to see labels and rule counts. Common aliases include `py`, `js`,
`ts`, `golang`, `c++`, `c#`, `dotnet`, `postgres`, `mongo`, `next`, `nodejs`, `torch`, and
`sklearn`. Stack
rules are defaults; the compiler skips any that conflict with conventions it sees in your
project. Combine profiles when useful, for example `--stack typescript --stack react --stack
playwright`.

---

## How it works

<p align="center">
  <img src="https://raw.githubusercontent.com/RiteshNipane/PromptPump/main/docs/how-it-works.png" alt="PromptPump pipeline: shorthand and an optional workspace scan for ongoing code projects feed a fixed-schema prompt, local Ollama model, validation, then terminal and clipboard output" width="460">
</p>

**Built to be as deterministic as a local LLM allows**

- All modes use a fixed seed and low temperature; model outputs can still vary between runs.
- **Code mode** lets you select new-project prompting without a scan or ongoing-project prompting with a selected workspace scan. Ongoing prompts are grounded in scan facts and checked for unsupported file/function references.
- **Image mode** validates image-specific sections for subject/scene, visual style, composition/lighting, and constraints. It skips workspace scanning, code grounding, and code-reference warnings.
- **Content mode** validates sections for audience/context, content structure, voice/style, and boundaries. It also skips workspace scanning, code grounding, and code-reference warnings.
- **Optional intent detection** uses a separate Ollama call before workspace scanning, then passes a confirmed intent and any clarification to the existing compiler. It can be disabled without changing legacy compilation behavior.
- Filler text, reasoning blocks, and wrapping code fences are stripped in every mode. Missing required sections trigger one repair attempt.

**Safe by default**

- Respects the root `.gitignore`; skips `.git`, `node_modules`, `venv`, `__pycache__`, build folders, and binaries.
- Never reads or lists secrets: `.env`, `*.pem`, `*.key`, `id_rsa*`, `credentials.json`.
- Doesn't follow symlinks. Everything runs locally, and no network calls are made except to your Ollama server.

---

## Use as a Python library

```python
from promptpump import OllamaClient, PromptCompiler, scan_workspace

context = scan_workspace(".")
compiler = PromptCompiler(OllamaClient(model="qwen2.5-coder:14b"))
result = compiler.compile("add rate limiting", context, stacks=["fastapi"])

print(result.prompt)
print(result.is_valid, result.missing_tags)
```

---

## Token budget and input reduction

For ongoing code projects, PromptPump packs the selected project into a fixed token budget (`--max-context-tokens`, default 3000): a file tree, key files (README, config, entry points), and a symbol outline of your code (Python via `ast`; JS/TS and Go via lightweight regexes). Outlines are packed in **BM25 relevance order** for your prompt, so the budget goes to the files most likely to matter instead of whatever comes first alphabetically. New-project prompts skip this scan.

```bash
promptpump run "add retry logic to the ollama client" --stats --dry-run
```

`--stats` prints the budget breakdown and the **input reduction versus pasting the whole repository** (every non-ignored text file, counted with the same tokenizer). The percentage depends on your repo and budget; it is measured per run, never assumed.

- Token counts use a deterministic heuristic (~4 characters/token) by default, so numbers are identical on every machine. `--tokenizer tiktoken` gives an OpenAI-tokenizer approximation. The only exact model-side figure is Ollama's `prompt_eval_count`, shown by `--stats` after a real run.
- A big reduction is only a win if the relevant files survive. The library exposes `gold_file_recall(context, files)` and `gold_symbol_recall(context, gold)` to measure retention. The repository includes task-quality and intent-classification benchmark harnesses with results under [benchmarks](benchmarks/).
- Ranking is lexical (BM25 over file paths, symbol names, and text), not semantic, so a prompt that uses different words than your code can rank poorly. Naming a file or function in the shorthand helps.

## Performance and telemetry

Measure your own hardware with one command:

```bash
promptpump telemetry --path . --runs 10 --write-readme README.md
```

It runs a fixed compile workload repeatedly (the first run is a cold start, with every loaded model evicted first) and reports **TTFT**, **decode tokens/sec**, model-side input/output tokens, and **peak GPU memory** (from `nvidia-smi`; N/A when no NVIDIA GPU is detected, never estimated). It also records the hardware, model, and quantization so the numbers can be interpreted. Prefer `--write-readme` or `--json-out` over copying from the terminal, which can drop spaces at line wraps.

### Measured example: a 6 GB laptop GPU

Nov 2026, PromptPump 0.2.0.dev0, Ollama 0.40.16, Windows 11, Intel Core i5-12450HX, 15.8 GB RAM, NVIDIA RTX 3050 6GB Laptop GPU. Same workload for both models (about 3.9k input tokens). The 7B run used 5 warm runs and the 14B run 9; both are single-machine measurements.

| Metric | `qwen2.5-coder:7b` (Q4_K_M) | `qwen2.5-coder:14b` (Q4_K_M) |
| --- | ---: | ---: |
| Decode speed, warm (tokens/s) | 18.6 | 3.2 |
| TTFT, warm median (s) | 2.16 | 2.56 |
| TTFT, cold start (s) | 19.46 | 34.40 |
| Time for the model call, warm median (s) | 27.1 | 167.9 |
| Time for the model call, cold start (s) | 53.0 | 217.3 |
| Output tokens, warm median | 464 | 533 |
| Peak GPU memory, whole GPU (MiB) | 4,666 | 4,619 |
| Share of model on GPU | 79% | not recorded* |

\* The 14B share was not captured in that historical run. The README does not retain the
per-model GPU placement value required to calculate it, and whole-GPU peak memory cannot
determine the model's share reliably, so the value is left unestimated.

Reading it: decode speed, not input size, dominates the time. On this card the 14B model does not fit in VRAM and runs partly on the CPU, so it is about six times slower than the 7B for the same task. Output length also differed between runs even with a fixed seed, so repeated runs are similar but not identical. Faster GPUs with more VRAM will look very different; run the command above for your own numbers.

### Your machine's full table

<!-- promptpump:telemetry:start -->
- **Model:** qwen2.5-coder:14b 14.8B Q4_K_M
- **GPU:** NVIDIA GeForce RTX 3050 6GB Laptop GPU (6,144 MiB)
- **Model placement:** 4,017 of 10,317 MiB on GPU (39%), remainder on CPU/RAM
- **CPU / RAM:** 12th Gen Intel(R) Core(TM) i5-12450HX / 15.8 GB
- **OS / Ollama:** Windows-11-10.0.26200-SP0 / 0.40.16
- **Runs:** 2 (1 warm), shorthand: `add input validation and clear error messages to the main entry point`

| Metric | Cold start (run 1) | Warm median | Warm worst case |
| --- | ---: | ---: | ---: |
| TTFT (s) | 28.43 | 2.43 | 2.43 |
| Decode speed (tokens/s) | 3.2 | 3.3 | 3.3 |
| Time for the model call (s) | 246.86 | 212.77 | 212.77 |
| Input tokens (model-side) | 4,075 | 4,075 | - |
| Output tokens | 706 | 690 | - |
| Peak GPU memory, absolute (MiB) | 5,021 | 5,005 | 5,005 |
| Peak GPU memory, delta over pre-load idle (MiB) | 4,030 | 4,014 | 4,014 |

_TTFT is wall-clock time from request to first streamed token (cold start includes model load). Decode speed is Ollama's `eval_count / eval_duration`; its worst case is the 5th percentile, latency worst cases are the 95th. GPU memory is read from `nvidia-smi` for the whole GPU, so use the delta column when other programs share it._
<!-- promptpump:telemetry:end -->

This current run measures `qwen2.5-coder:14b` Q4_K_M. Ollama reports 4,017 MiB of the
10,317 MiB model allocation on the GPU (39%), with the rest on CPU/RAM. The peak and delta
rows above come from `nvidia-smi` and describe the whole GPU. The earlier 14B value in the
example table remains unrecorded because that historical run did not capture per-model
placement.

## Evaluation status

**Current automated test suite (2026-12-03):** `python -m pytest -q` — **129 passed** (2 dependency deprecation warnings).

**Historical automated test suite (2026-11-22):** **84 passed** (2 dependency deprecation warnings).

**Prompt-quality pilot (2026-11-22, final run):** three synthetic Python tasks, one generation
per task and condition, using `qwen2.5-coder:7b-instruct-q4_K_M` with Ollama 0.40.16. All
variants used the same code-generation model and fixture tests; PromptPump also used that model
to compile its prompt. A condition passes a task only when every test passes. PromptPump allows
two repair attempts for malformed output and recovers a malformed final output-format section.

| Task | Raw request | Full repository dump | PromptPump prompt |
| --- | ---: | ---: | ---: |
| Feature flags | Fail | Pass | Pass |
| Retry-After parsing | Fail | Pass | Pass |
| Unicode URL slug | Fail | Fail | Pass |
| **Tasks passed** | **0/3** | **2/3** | **3/3** |

PromptPump passed all three tasks in this run; the full dump passed two and the raw request
passed none. This single-model, single-sample pilot is too small to support broad quality
claims. Treat improvement claims as a hypothesis until more tasks, models, and repeated
generations are measured. The [benchmark harness and fixtures](benchmarks/prompt_quality/README.md)
and [raw results](benchmarks/prompt_quality/results/0.2.0-pilot.json) are included for review.

Reproduce with `python benchmarks/prompt_quality/run.py --model qwen2.5-coder:7b-instruct-q4_K_M`.

**Smart Intent Detection benchmark (2026-12-01):** one full run of the 150-prompt corpus using the
installed `qwen2.5-coder:7b-instruct-q4_K_M` model produced these classifier results:

| Measure | Result |
| --- | ---: |
| Intent accuracy | 84.0% |
| Macro precision | 87.9% |
| Macro recall | 82.1% |
| Macro F1 | 81.6% |
| Unknown-intent F1 | 60.9% |
| Mean classification latency | 4.62 s |

The first full run exposed that six of 16 labeled ambiguous prompts were auto-accepted at the
initial thresholds. Deterministic checks for missing topics, absent style examples, vague goals,
and references to prior context now catch those cases. A measured rerun of the 16 ambiguous prompts
confirmed **16/16 require confirmation** and **0/16 false auto-accepts**. The rule scan matched no
clear prompt rows; rescoring the full-run counts raises confirmation frequency from 12% to 16% and
gives ambiguous detection 100% recall (precision 66.7%, F1 80.0%). The classifier metrics and
confirmation rescore are available in the [full-run report](benchmarks/results/intent-quality-qwen2.5-coder-7b.json),
[confirmation rescore](benchmarks/results/intent-quality-confirmation-rescore.json), and
[16-prompt threshold run](benchmarks/results/intent-ambiguity-threshold-sweep-after-rules.json).

This is a single model and manually labeled corpus, not a general quality guarantee. Ollama's
confidence values are heuristic scores, not calibrated probabilities. A fine-tuned model is not
bundled and no improvement claim is made. Reproduce the 150-prompt run against a local model with:

```bash
python -m benchmarks.intent_quality --model qwen2.5:1.5b --output intent-results.json
# Optionally compare another installed model on the same prompts:
python -m benchmarks.intent_quality --model qwen2.5:1.5b --compare-model qwen2.5:3b
# Recheck confirmation handling and score threshold choices on ambiguous examples:
python -m benchmarks.intent_quality --model qwen2.5:1.5b --ambiguous-only --threshold-sweep 0.85,0.90,0.95,0.99
```

Reports include accuracy, macro precision/recall/F1, confusion matrices, unknown-intent and
ambiguity-detection scores, confirmation frequency, false auto-accept rate, sample predictions,
and average local inference latency.

---

## Tips for best results

- **For ongoing code work, select the right project folder** so the scan reflects the real code. The interactive menu confirms or lets you change it.
- **Be specific in the shorthand.** *"In api/main.py, make query_rag require [Source N] markers and return them in QueryResponse"* gives a much tighter prompt than *"add citations"*.
- **Pick the model for your hardware.** The 14B model follows instructions better in informal tests but needs a GPU with roughly 12 GB of VRAM to run at a comfortable speed; on a 6 GB laptop GPU the 7B is the practical choice.
- **Review before you paste.** Check file names, assumptions, and scope. Small local models can still misread intent.
- Use `--dry-run` to see what the model receives, and `--max-context-tokens` to give larger projects more context.

---

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `pipx` / `promptpump` not recognized (Windows) | Run `python -m pipx ensurepath`, then **reopen** the terminal |
| `Ollama ran out of memory` | Run `ollama ps`, then `ollama stop <model>` for models you are not using; close heavy apps; use a smaller model or `--num-ctx 6144` |
| Garbled characters (`Γö£ΓÇÉ`) or `NativeCommandError` after `> file` / `2> file` in Windows PowerShell 5.1 | PowerShell re-encodes redirected output. Use `--output prompt.md` and `--log notes.txt` instead: PromptPump writes both files itself as UTF-8 |
| `Cannot reach Ollama` | Start it with `ollama serve` (or open the Ollama app) and run `promptpump doctor` |
| Smart intent setup says Ollama is unavailable | Start Ollama, run `promptpump intent models`, then retry `promptpump intent configure`; or leave intent detection disabled |
| Intent confirmation is required in a pipeline | Rerun in a terminal, pass `--intent` and optionally `--type`, or choose `--intent-mode auto` if unattended automatic selection is acceptable |
| Intent detection picked an unsuitable model | Run `promptpump intent models`, then set an installed model with `promptpump intent configure --enable --model <name>` |
| No Ollama chat model is installed | Install any chat model, such as `ollama pull deepseek-r1:8b`; PromptPump discovers it automatically |
| Timeout on a slow machine | Add `--timeout 900`, or use the 7B model |
| Slow generation or low tokens/sec | Use the suggested smaller installed model with `promptpump model <name>`, or run `promptpump model` to choose interactively |
| Clipboard unavailable (Linux) | `sudo apt install xclip` |
| Output has missing sections | Try the 14B model or rephrase the shorthand |
| Scan looks wrong | You're probably in the wrong folder; `cd` into the project or pass `--path` |

---

## Development

```bash
git clone https://github.com/RiteshNipane/PromptPump.git
cd PromptPump
python -m venv .venv
.venv\Scripts\activate           # macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

```text
promptpump/
├── cli.py        # Typer CLI (run, menu, stacks, doctor, telemetry, --version)
├── engine.py     # Ollama client, compiler loop, validation, grounding
├── context.py    # Workspace scanner: tree, key files, relevance-packed outlines
├── outline.py    # Symbol outlines (Python ast, JS/TS and Go regex)
├── rank.py       # BM25 relevance ranking
├── stats.py      # Token accounting, reduction %, gold-file recall
├── telemetry.py  # TTFT, tokens/sec, peak GPU memory, hardware report
├── tokens.py     # Token counters
├── templates.py  # Prompt mode schemas and system prompt assembly
├── intent/       # Ollama intent classifier, confidence, confirmation, config, feedback
└── stack_profiles.py  # Stack definitions, aliases, and canonical resolution
```

Run the measured intent benchmark with `python -m benchmarks.intent_quality`; see
`benchmarks/intent_quality.tsv` for its labels and `docs/intent-detection.md` for the design.

Adding a stack is one entry in `stack_profiles.py`. Pull requests and issues are welcome.

## License

[MIT](LICENSE) © Ritesh Nipane
