"""Typer CLI entry point: ``promptpump run "shorthand" --stack python --copy``."""

import json
import sys
import threading
import time
from dataclasses import asdict, replace
from enum import Enum
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table
from rich.text import Text

from . import __version__
from .config import (
    get_intent_configuration,
    get_model_preference,
    has_intent_configuration,
    set_intent_configuration,
    set_model_preference,
)
from .context import WorkspaceContext, scan_workspace
from .engine import (
    DEFAULT_HOST,
    DEFAULT_MODEL,
    CompileResult,
    OllamaClient,
    PromptCompiler,
    PromptPumpError,
)
from .intent.classifier import DEFAULT_INTENT_MODEL, IntentClassifier
from .intent.confirmation import ConfirmationRequiredError
from .intent.feedback import export_feedback, feedback_path, read_feedback, record_correction
from .intent.ollama_client import IntentOllamaClient, IntentOllamaError
from .intent.schemas import IntentConfiguration, IntentMode, IntentType
from .intent.workflow import resolve_intent
from .model_selection import (
    available_chat_models,
    select_installed_model,
    suggest_smaller_model,
)
from .stack_profiles import resolve_stacks
from .stats import compute_stats, format_stats
from .telemetry import (
    TelemetryReport,
    collect_hardware,
    render_markdown,
    run_telemetry,
    update_readme,
)
from .templates import PromptMode, UnknownStackError, list_stacks
from .tokens import TokenCounter, get_counter

DEFAULT_TELEMETRY_PROMPT = "add input validation and clear error messages to the main entry point"
SLOW_COMPILE_SECONDS = 120.0
SLOW_DECODE_TOKENS_PER_SECOND = 5.0


class ProjectKind(str, Enum):
    """Whether code generation targets a greenfield or existing project."""

    NEW = "new"
    ONGOING = "ongoing"


app = typer.Typer(
    name="promptpump",
    help="Compile a short shorthand prompt into a dense, production-ready master prompt "
    "using the selected prompt mode and a local Ollama model.",
    no_args_is_help=False,
    invoke_without_command=True,
    add_completion=False,
)
intent_app = typer.Typer(help="Configure and inspect Smart Intent Detection.", no_args_is_help=True)
intent_feedback_app = typer.Typer(help="Inspect or export consented local corrections.", no_args_is_help=True)
app.add_typer(intent_app, name="intent")
intent_app.add_typer(intent_feedback_app, name="feedback")

# Progress and diagnostics go to stderr so stdout stays clean for piping the prompt.
err = Console(stderr=True)
_notes: list[str] = []  # plain-text copy of what `note` prints, for --log


def note(markup: str) -> None:
    """Print a message to stderr and remember its plain text for ``--log``."""
    err.print(markup)
    _notes.append(Text.from_markup(markup).plain)


def copy_to_clipboard(text: str) -> bool:
    """Copy ``text`` to the system clipboard; return False if unavailable."""
    try:
        import pyperclip

        pyperclip.copy(text)
        return True
    except Exception:  # pyperclip raises PyperclipException when no backend exists
        return False


def _force_utf8() -> None:
    """Avoid UnicodeEncodeError on Windows when output is redirected (cp1252 default)."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def _emit(text: str, output: Optional[Path]) -> None:
    """Print ``text``, or write it as UTF-8 to ``output`` (avoids shell re-encoding)."""
    if output is None:
        typer.echo(text)
        return
    output.write_text(text.rstrip("\n") + "\n", encoding="utf-8")
    note(f"[green]Wrote[/green] {escape(str(output))}")


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"promptpump {__version__}")
        raise typer.Exit()


def _counter_or_exit(kind: str) -> TokenCounter:
    try:
        return get_counter(kind)
    except ValueError as exc:
        note(f"[red]error:[/red] {escape(str(exc))}")
        raise typer.Exit(2) from exc


def _print_stats(context: WorkspaceContext, counter: TokenCounter) -> None:
    stats = compute_stats(context, counter, counter.name)
    table = Table(title="Context budget", show_header=False, title_justify="left")
    for label, value in format_stats(stats):
        table.add_row(label, value)
        _notes.append(f"{label}: {value}")
    err.print(table)
    if context.outlines:
        shown = ", ".join(f"{p} ({context.scores.get(p, 0.0):.1f})" for p in context.outlines)
        note(f"[dim]Outlined (relevance): {escape(shown)}[/dim]")
    if context.ranked and context.query:
        top = ", ".join(f"{p} ({s:.1f})" for p, s in context.ranked[:5])
        note(f"[dim]Top relevance for the prompt: {escape(top)}[/dim]")


def _print_model_stats(result: CompileResult) -> None:
    if not result.metrics:
        return
    m = result.metrics[-1]

    def f(value: Optional[float], digits: int = 2) -> str:
        return "N/A" if value is None else f"{value:.{digits}f}"

    note(
        f"[dim]Model-side: {m.prompt_tokens if m.prompt_tokens is not None else 'N/A'} input tokens "
        f"(Ollama prompt_eval_count), {m.output_tokens} output tokens, TTFT {f(m.ttft_s)}s, "
        f"{f(m.tokens_per_s, 1)} tokens/s[/dim]"
    )


def _resolve_client_model(client: object, *, prompt_type: PromptMode = PromptMode.CODE) -> str | None:
    """Resolve an installed model when the client supports local-model discovery."""
    resolver = getattr(client, "resolve_model", None)
    if not callable(resolver):  # Keep lightweight application clients and test doubles usable.
        return getattr(client, "model", None)
    requested = getattr(client, "model", DEFAULT_MODEL)
    try:
        selected = resolver(prompt_type=prompt_type.value, auto_fallback=True)
    except PromptPumpError as exc:
        note(f"[red]error:[/red] {escape(str(exc))}")
        raise typer.Exit(1) from exc
    if selected != requested:
        note(
            f"[yellow]Model '{requested}' is not installed; using available model "
            f"'{selected}'.[/yellow]"
        )
    return selected


def _prompt_model_choice(models: list[str], preferred: str) -> str:
    """Ask the interactive user to choose an installed chat model."""
    err.print("[bold]Multiple Ollama chat models found. Choose which one to use:[/bold]")
    for index, name in enumerate(models, start=1):
        marker = " [green](current)[/green]" if name == preferred else ""
        err.print(f"  [bold]{index}[/bold]  {escape(name)}{marker}")
    default_model = select_installed_model(models, preferred) or models[0]
    default_index = models.index(default_model) + 1
    selected = typer.prompt("Select model", type=int, default=default_index)
    if not 1 <= selected <= len(models):
        err.print(f"[red]Choose a number from 1 to {len(models)}.[/red]")
        raise typer.Exit(2)
    return models[selected - 1]


def _choose_model_in_menu(host: str = DEFAULT_HOST) -> str | None:
    """Offer model selection in the interactive entry flow when Ollama has alternatives."""
    client = OllamaClient(host=host)
    list_models = getattr(client, "list_models", None)
    if not callable(list_models):  # Keep small application clients and test doubles compatible.
        return None
    try:
        models = available_chat_models(list_models())
    except PromptPumpError:
        return None
    if len(models) < 2:
        return models[0] if models else None

    preferred = get_model_preference()
    selected = _prompt_model_choice(models, preferred)
    try:
        set_model_preference(selected)
    except OSError as exc:
        err.print(f"[yellow]Could not save the model preference: {escape(str(exc))}[/yellow]")
    else:
        note(f"[green]Using Ollama model {escape(selected)}.[/green]")
    return selected


def _warn_if_slow(
    result: CompileResult,
    elapsed: float,
    client: OllamaClient,
    *,
    already_notified: bool = False,
) -> None:
    """Suggest switching to a smaller model when a compile is slow for this machine."""
    metric = result.metrics[-1] if result.metrics else None
    decode_speed = metric.tokens_per_s if metric else None
    slow_by_time = elapsed >= SLOW_COMPILE_SECONDS
    slow_by_decode = (
        decode_speed is not None and decode_speed < SLOW_DECODE_TOKENS_PER_SECOND
    )
    if not (slow_by_time or slow_by_decode) or (already_notified and not slow_by_decode):
        return

    reasons: list[str] = []
    if slow_by_time and not already_notified:
        reasons.append(f"this compile took {elapsed:.1f}s")
    if slow_by_decode:
        reasons.append(f"decode speed was {decode_speed:.1f} tokens/s")

    try:
        smaller = suggest_smaller_model(client.list_models(), result.model)
    except PromptPumpError:
        smaller = None
    if smaller:
        advice = (
            f"Try the smaller installed model '{smaller}' with "
            f"`promptpump model {smaller}`."
        )
    else:
        advice = (
            "Try `promptpump model` to choose a smaller installed model; install one first "
            "if no smaller option is listed."
        )
    note(
        "[yellow]Performance is slow: "
        f"{'; '.join(reasons)}. {advice}[/yellow]"
    )


@app.callback()
def main(
    ctx: typer.Context,
    version: Annotated[
        Optional[bool],
        typer.Option("--version", callback=_version_callback, is_eager=True, help="Show version."),
    ] = None,
) -> None:
    """PromptPump: locally enhance code, image, and content generation prompts."""
    _force_utf8()
    if ctx.invoked_subcommand is None:
        _interactive_menu(ctx)


@app.command()
def run(
    ctx: typer.Context,
    prompt: Annotated[str, typer.Argument(help="Shorthand prompt, e.g. 'add jwt auth'.")],
    prompt_type: Annotated[
        Optional[PromptMode],
        typer.Option("--type", help="Prompt type: code, image, or content."),
    ] = None,
    intent_mode: Annotated[
        Optional[IntentMode],
        typer.Option("--intent-mode", help="Intent detection: off, auto, smart, or confirm."),
    ] = None,
    intent: Annotated[
        Optional[IntentType],
        typer.Option("--intent", help="Explicit intent override; skips classification."),
    ] = None,
    stack: Annotated[
        Optional[list[str]],
        typer.Option("--stack", "-s", help="Code-mode stack rules to inject (repeatable). See `stacks`."),
    ] = None,
    copy: Annotated[
        bool, typer.Option("--copy/--no-copy", help="Copy the result to the clipboard.")
    ] = True,
    path: Annotated[
        Path,
        typer.Option("--path", "-p", exists=True, file_okay=False, resolve_path=True,
                     help="Existing project directory to scan in code mode."),
    ] = Path("."),
    project_type: Annotated[
        ProjectKind,
        typer.Option(
            "--project-type",
            help="Code project state: 'new' skips scanning; 'ongoing' uses workspace context.",
        ),
    ] = ProjectKind.ONGOING,
    model: Annotated[
        Optional[str],
        typer.Option(
            "--model", "-m",
            help="Ollama model override; use `promptpump model` to save a default.",
        ),
    ] = None,
    host: Annotated[
        str, typer.Option("--host", envvar="PROMPTPUMP_HOST", help="Ollama base URL.")
    ] = DEFAULT_HOST,
    max_context_tokens: Annotated[
        int, typer.Option("--max-context-tokens", min=500, help="Workspace context budget.")
    ] = 3000,
    rank: Annotated[
        bool,
        typer.Option("--rank/--no-rank", help="Pack the budget by relevance to the prompt (BM25)."),
    ] = True,
    stats: Annotated[
        bool, typer.Option("--stats", help="Show token budget, reduction %, and model telemetry.")
    ] = False,
    tokenizer: Annotated[
        str, typer.Option("--tokenizer", help="Token counter: heuristic (default), tiktoken, auto.")
    ] = "heuristic",
    ground: Annotated[
        bool,
        typer.Option("--ground/--no-ground",
                     help="In code mode, overwrite <codebase_context> with deterministic scan facts."),
    ] = True,
    timeout: Annotated[float, typer.Option(help="Seconds to wait for the model.")] = 300.0,
    num_ctx: Annotated[
        int,
        typer.Option("--num-ctx", envvar="PROMPTPUMP_NUM_CTX", min=1024,
                     help="Model context window; lower it to save memory (needs input + ~1k)."),
    ] = 8192,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Print the payload; do not call the model.")
    ] = False,
    output: Annotated[
        Optional[Path],
        typer.Option("--output", "-o", dir_okay=False, resolve_path=True,
                     help="Write the prompt to this file (UTF-8) instead of printing it."),
    ] = None,
    log: Annotated[
        Optional[Path],
        typer.Option("--log", dir_okay=False, resolve_path=True,
                     help="Also save the warnings and stats shown on stderr to this file (UTF-8)."),
    ] = None,
) -> None:
    """Enhance PROMPT into a structured prompt for the selected generation type."""
    _notes.clear()
    if log:
        ctx.call_on_close(lambda: log.write_text("\n".join(_notes) + "\n", encoding="utf-8"))
    explicit_prompt_type = prompt_type
    try:
        intent_config = get_intent_configuration()
    except ValueError as exc:
        note(f"[yellow]Invalid intent configuration; detection is disabled: {escape(str(exc))}[/yellow]")
        intent_config = IntentConfiguration()
    if dry_run and intent is None and (intent_mode is not None or intent_config.enabled):
        note("[dim]Intent detection is skipped during --dry-run; use --type/--intent to inspect a specific payload.[/dim]")
    try:
        intent_resolution = resolve_intent(
            prompt,
            intent_config,
            requested_mode=IntentMode.OFF if dry_run and intent is None else intent_mode,
            explicit_prompt_type=explicit_prompt_type,
            explicit_intent=intent,
            console=err,
            is_tty=sys.stdin.isatty(),
        )
    except (ConfirmationRequiredError, ValueError) as exc:
        note(f"[red]error:[/red] {escape(str(exc))}")
        raise typer.Exit(2) from exc
    if intent_resolution.warning:
        note(f"[yellow]{escape(intent_resolution.warning)}[/yellow]")
    if intent_resolution.cancelled:
        note("[dim]Prompt enhancement cancelled.[/dim]")
        raise typer.Exit()
    prompt_type = intent_resolution.prompt_type
    confirmed_intent = intent_resolution.intent.value if intent_resolution.intent else None
    intent_context = intent_resolution.clarification
    if (
        intent_resolution.corrected
        and intent_config.collect_feedback
        and intent_resolution.prediction is not None
        and intent_resolution.intent is not None
    ):
        try:
            saved = record_correction(
                enabled=True,
                original_prompt=prompt,
                predicted_intent=intent_resolution.prediction.primary_intent,
                selected_intent=intent_resolution.intent,
            )
            if saved:
                note("[dim]Saved your correction locally (feedback is enabled).[/dim]")
        except OSError as exc:
            note(f"[yellow]Could not save local intent feedback: {escape(str(exc))}[/yellow]")
    if (
        model is None
        and not dry_run
        and not ctx.meta.get("promptpump_model_selection_checked")
        and sys.stdin.isatty()
    ):
        model = _choose_model_in_menu(host)
    if stack and prompt_type is not PromptMode.CODE:
        note(
            f"[yellow]warning:[/yellow] Ignoring --stack for --type {prompt_type.value}; "
            "stack profiles apply only to code prompts."
        )
        profiles = []
    else:
        try:
            profiles = resolve_stacks(stack or [])
        except UnknownStackError as exc:
            note(f"[red]error:[/red] {escape(str(exc))}")
            raise typer.Exit(2) from exc
    counter = _counter_or_exit(tokenizer)

    if prompt_type is PromptMode.CODE:
        if project_type is ProjectKind.NEW:
            context = WorkspaceContext(root=path.resolve())
            note("[dim]New project selected; workspace scanning is skipped.[/dim]")
        else:
            with err.status("Scanning workspace..."):
                context = scan_workspace(
                    path, max_tokens=max_context_tokens, counter=counter,
                    query=prompt if rank else None,
                )
            note(
                f"[dim]Scanned {context.root.name}/: {len(context.tree_lines)} tree entries, "
                f"{len(context.key_files)} key files, {len(context.outlines)} outlined modules[/dim]"
            )
    else:
        context = WorkspaceContext(root=path)
        note(f"[dim]Using {prompt_type.value} prompt mode; workspace scanning is not needed.[/dim]")
    if stats and prompt_type is PromptMode.CODE and project_type is ProjectKind.ONGOING:
        with err.status("Measuring whole-repo baseline..."):
            _print_stats(context, counter)
    elif stats and prompt_type is PromptMode.CODE:
        note("[dim]Workspace token statistics are unavailable for a new project.[/dim]")
    elif stats:
        note("[dim]Workspace token statistics are available only for code prompts.[/dim]")

    client = OllamaClient(host=host, model=model, timeout=timeout, num_ctx=num_ctx)
    if not dry_run:
        selected_model = _resolve_client_model(client, prompt_type=prompt_type)
        if selected_model:
            model = selected_model
    compiler = PromptCompiler(client, ground_context=ground)
    stack_names = [p.name for p in profiles]

    if dry_run:
        payload = "\n".join(
            f"===== {m['role'].upper()} =====\n{m['content']}\n"
            for m in compiler.build_messages(
                prompt,
                context,
                stack_names,
                prompt_type,
                new_project=(prompt_type is PromptMode.CODE and project_type is ProjectKind.NEW),
                confirmed_intent=confirmed_intent,
                intent_context=intent_context,
            )
        )
        _emit(payload, output)
        raise typer.Exit()

    start = time.perf_counter()
    notice_after = max(1.0, min(SLOW_COMPILE_SECONDS, timeout * 0.8))

    slow_notice_displayed = threading.Event()

    def announce_slow_compile() -> None:
        slow_notice_displayed.set()
        note(
            "[yellow]This model is taking a while. If it continues, switch to a smaller "
            "installed model with `promptpump model`; install one first if needed.[/yellow]"
        )

    slow_notice = threading.Timer(
        notice_after,
        announce_slow_compile,
    )
    slow_notice.daemon = True
    slow_notice.start()
    try:
        with err.status(f"Compiling with {escape(model)} (local)..."):
            result = compiler.compile(
                prompt,
                context,
                stack_names,
                prompt_type,
                new_project=(prompt_type is PromptMode.CODE and project_type is ProjectKind.NEW),
                confirmed_intent=confirmed_intent,
                intent_context=intent_context,
            )
    except PromptPumpError as exc:
        slow_notice.cancel()
        note(f"[red]error:[/red] {escape(str(exc))}")
        raise typer.Exit(1) from exc
    finally:
        slow_notice.cancel()
    elapsed = time.perf_counter() - start

    _warn_if_slow(result, elapsed, client, already_notified=slow_notice_displayed.is_set())

    if result.missing_tags:
        note(
            f"[yellow]warning:[/yellow] model output is missing tags: "
            f"{', '.join(result.missing_tags)}. Try a larger model or rephrase."
        )
    if result.issues:
        note("[yellow]Check these references in the generated prompt (possible model mistakes):[/yellow]")
        for issue in result.issues[:10]:
            note(f"  [yellow]-[/yellow] {escape(issue.message)}")
    note(f"[green]Compiled[/green] in {elapsed:.1f}s with {escape(model)} ({result.attempts} attempt(s))")
    if stats:
        _print_model_stats(result)

    _emit(result.prompt, output)

    if copy:
        if copy_to_clipboard(result.prompt):
            note("[green]Copied to clipboard.[/green]")
        else:
            note("[yellow]Clipboard unavailable (install xclip/xsel on Linux).[/yellow]")


def _interactive_menu(ctx: typer.Context) -> None:
    """Show the entry menu and invoke the selected enhancement workflow."""
    _offer_first_run_intent_setup()
    selected_model = _choose_model_in_menu()
    ctx.meta["promptpump_model_selection_checked"] = True
    err.print("[bold cyan]PromptPump[/bold cyan] — choose what kind of prompt to enhance")
    err.print("  [bold]1[/bold]  Code generation")
    err.print("  [bold]2[/bold]  Image generation")
    err.print("  [bold]3[/bold]  Content generation (stories, scripts, articles, etc.)")
    selected = typer.prompt("Selection", type=int, default=1)
    modes = {1: PromptMode.CODE, 2: PromptMode.IMAGE, 3: PromptMode.CONTENT}
    if selected not in modes:
        err.print("[red]Choose 1, 2, or 3.[/red]")
        raise typer.Exit(2)
    mode = modes[selected]
    project_type = ProjectKind.ONGOING
    project_path = Path.cwd()
    if mode is PromptMode.CODE:
        err.print("[bold]Is this a new project or an ongoing project?[/bold]")
        err.print("  [bold]1[/bold]  New project (skip workspace scan)")
        err.print("  [bold]2[/bold]  Ongoing project (use existing workspace)")
        project_choice = typer.prompt("Project type", type=int)
        if project_choice == 1:
            project_type = ProjectKind.NEW
        elif project_choice == 2:
            project_type = ProjectKind.ONGOING
            current_path = Path.cwd().resolve()
            err.print(f"Current workspace: {escape(str(current_path))}")
            if not typer.confirm("Is this the correct project workspace?", default=True):
                project_path = _prompt_project_directory()
        else:
            err.print("[red]Choose 1 for new or 2 for ongoing.[/red]")
            raise typer.Exit(2)
    shorthand = typer.prompt("Describe what you want the prompt to produce")
    ctx.invoke(
        run,
        ctx=ctx,
        prompt=shorthand,
        prompt_type=mode,
        model=selected_model,
        path=project_path,
        project_type=project_type,
    )


def _prompt_project_directory() -> Path:
    """Ask for an existing project directory and validate it before scanning."""
    while True:
        entered = typer.prompt("Enter the path to the existing project folder")
        candidate = Path(entered.strip().strip('"').strip("'")).expanduser()
        if candidate.is_dir():
            return candidate.resolve()
        err.print(f"[red]Folder not found:[/red] {escape(str(candidate))}")


def _offer_first_run_intent_setup() -> None:
    """Offer one optional setup prompt in the interactive menu, never in pipelines."""
    if not sys.stdin.isatty() or has_intent_configuration():
        return
    err.print(
        "[dim]Optional: Smart Intent Detection uses a small installed Ollama model to "
        "classify requests. It is off unless you enable it; no model is downloaded automatically.[/dim]"
    )
    if typer.confirm("Set up Smart Intent Detection now?", default=False):
        intent_configure(enabled=True)
        return
    try:
        set_intent_configuration(IntentConfiguration())
    except OSError as exc:
        err.print(f"[yellow]Could not save the setup choice: {escape(str(exc))}[/yellow]")


@app.command()
def menu(ctx: typer.Context) -> None:
    """Open the interactive prompt-type selector."""
    _interactive_menu(ctx)


@app.command()
def telemetry(
    path: Annotated[
        Path,
        typer.Option("--path", "-p", exists=True, file_okay=False, resolve_path=True,
                     help="Project directory used as the benchmark workload."),
    ] = Path("."),
    model: Annotated[
        Optional[str], typer.Option("--model", "-m")
    ] = None,
    host: Annotated[str, typer.Option("--host", envvar="PROMPTPUMP_HOST")] = DEFAULT_HOST,
    runs: Annotated[int, typer.Option(min=2, help="Total runs (first is a cold start).")] = 10,
    prompt: Annotated[str, typer.Option(help="Shorthand prompt to compile.")] = DEFAULT_TELEMETRY_PROMPT,
    stack: Annotated[Optional[list[str]], typer.Option("--stack", "-s")] = None,
    max_context_tokens: Annotated[int, typer.Option("--max-context-tokens", min=500)] = 3000,
    write_readme: Annotated[
        Optional[Path],
        typer.Option(help="Update the marked telemetry block in this README."),
    ] = None,
    json_out: Annotated[Optional[Path], typer.Option(help="Also save raw results as JSON.")] = None,
    timeout: Annotated[float, typer.Option(help="Seconds to wait per model call.")] = 600.0,
    num_ctx: Annotated[int, typer.Option("--num-ctx", envvar="PROMPTPUMP_NUM_CTX", min=1024)] = 8192,
) -> None:
    """Measure TTFT, tokens/sec, token counts, and peak GPU memory on this machine."""
    try:
        stack_names = [profile.name for profile in resolve_stacks(stack or [])]
    except UnknownStackError as exc:
        err.print(f"[red]error:[/red] {escape(str(exc))}")
        raise typer.Exit(2) from exc

    client = OllamaClient(host=host, model=model, timeout=timeout, num_ctx=num_ctx)
    _resolve_client_model(client)
    compiler = PromptCompiler(client, verify=False)
    context = scan_workspace(path, max_tokens=max_context_tokens, query=prompt)
    try:
        with err.status("Starting...") as status:
            records = run_telemetry(
                client=client,
                compile_fn=lambda: compiler.compile(prompt, context, stack_names),
                runs=runs,
                progress=lambda i, n: status.update(
                    f"Run {i}/{n}" + (" (cold start)" if i == 1 else "")
                ),
            )
    except (PromptPumpError, RuntimeError) as exc:
        err.print(f"[red]error:[/red] {escape(str(exc))}")
        raise typer.Exit(1) from exc

    report = TelemetryReport(collect_hardware(client), prompt, records)  # model is loaded now
    markdown = render_markdown(report)
    typer.echo(markdown)
    if json_out:
        json_out.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
        err.print(f"[green]Saved[/green] {json_out}")
    if write_readme:
        try:
            update_readme(write_readme, markdown)
        except (OSError, ValueError) as exc:
            err.print(f"[red]error:[/red] {escape(str(exc))}")
            raise typer.Exit(1) from exc
        err.print(f"[green]Updated[/green] {write_readme}")


@app.command()
def stacks() -> None:
    """List available --stack profiles."""
    table = Table("Name", "Label", "Rules")
    for profile in list_stacks():
        table.add_row(profile.name, profile.label, str(len(profile.rules)))
    Console().print(table)


@app.command("model")
def model_command(
    name: Annotated[
        Optional[str], typer.Argument(help="Installed Ollama model name to save as the default.")
    ] = None,
    list_only: Annotated[
        bool, typer.Option("--list", help="List installed chat models without changing the default.")
    ] = False,
    host: Annotated[str, typer.Option("--host", envvar="PROMPTPUMP_HOST")] = DEFAULT_HOST,
) -> None:
    """List, interactively choose, or save the current Ollama model."""
    client = OllamaClient(host=host)
    try:
        models = available_chat_models(client.list_models())
    except PromptPumpError as exc:
        err.print(f"[red]error:[/red] {escape(str(exc))} Start Ollama with `ollama serve`.")
        raise typer.Exit(1) from exc

    if not models:
        err.print(
            "[red]No Ollama chat models are installed.[/red] Install one, for example: "
            "`ollama pull deepseek-r1:8b`."
        )
        raise typer.Exit(1)

    current = get_model_preference()
    if list_only:
        table = Table("Installed chat model", "Current preference")
        for installed_model in models:
            table.add_row(installed_model, "yes" if installed_model == current else "")
        Console().print(table)
        return

    selected: str
    if name:
        key = name.strip().lower()
        matches = [
            installed_model
            for installed_model in models
            if installed_model.lower() == key
            or installed_model.lower().removesuffix(":latest") == key.removesuffix(":latest")
        ]
        if not matches:
            family = key.split(":", maxsplit=1)[0]
            matches = [
                installed_model
                for installed_model in models
                if installed_model.lower().split(":", maxsplit=1)[0] == family
            ]
        if len(matches) == 1:
            selected = matches[0]
        elif len(matches) > 1:
            selected = _prompt_model_choice(matches, current)
        else:
            err.print(
                f"[red]Model '{escape(name)}' is not installed.[/red] Use `promptpump model --list` "
                "to see available chat models."
            )
            raise typer.Exit(2)
    elif len(models) == 1:
        selected = models[0]
    else:
        selected = _prompt_model_choice(models, current)

    try:
        settings_path = set_model_preference(selected)
    except OSError as exc:
        err.print(f"[red]Could not save model preference:[/red] {escape(str(exc))}")
        raise typer.Exit(1) from exc
    err.print(f"[green]Current model set to {escape(selected)}.[/green]")
    err.print(f"[dim]Saved in {escape(str(settings_path))}[/dim]")


@app.command()
def doctor(
    model: Annotated[
        Optional[str], typer.Option("--model", "-m")
    ] = None,
    host: Annotated[str, typer.Option("--host", envvar="PROMPTPUMP_HOST")] = DEFAULT_HOST,
) -> None:
    """Check that Ollama is reachable and the model is installed."""
    client = OllamaClient(host=host, model=model)
    try:
        installed = client.list_models()
    except PromptPumpError as exc:
        err.print(f"[red]x[/red] {escape(str(exc))} Start it with `ollama serve`.")
        raise typer.Exit(1) from exc
    preferred = get_model_preference(model)
    selected = select_installed_model(installed, preferred)
    if selected is None:
        err.print(
            "[red]x[/red] No Ollama chat models are installed. Install one with "
            "`ollama pull qwen2.5-coder:7b` or `ollama pull deepseek-r1:8b`."
        )
        raise typer.Exit(1)
    if selected != preferred:
        err.print(f"[yellow]Model '{preferred}' is not installed; using '{selected}'.[/yellow]")
    model = selected
    err.print(f"[green]ok[/green] Ollama reachable at {host}")
    err.print(f"[green]ok[/green] Model '{model}' is installed and ready")


@intent_app.command("status")
def intent_status() -> None:
    """Show Smart Intent Detection settings and local feedback status."""
    try:
        configuration = get_intent_configuration()
    except ValueError as exc:
        err.print(f"[red]Invalid intent configuration:[/red] {escape(str(exc))}")
        raise typer.Exit(1) from exc
    table = Table("Setting", "Value")
    table.add_row("Enabled", "yes" if configuration.enabled else "no")
    table.add_row("Mode", configuration.mode.value)
    table.add_row("Model preference", configuration.model or DEFAULT_INTENT_MODEL)
    table.add_row("Endpoint", configuration.endpoint)
    table.add_row("Auto threshold", f"{configuration.auto_threshold:.2f}")
    table.add_row("Confirmation threshold", f"{configuration.confirmation_threshold:.2f}")
    table.add_row("Local feedback", "enabled" if configuration.collect_feedback else "disabled")
    Console().print(table)
    try:
        models = available_chat_models(IntentOllamaClient(configuration.endpoint).list_models())
    except IntentOllamaError as exc:
        err.print(f"[yellow]{escape(str(exc))}[/yellow]")
    else:
        if configuration.model and configuration.model not in models:
            err.print("[yellow]Configured intent model is not installed; runtime will use a local fallback.[/yellow]")
        err.print(f"[dim]{len(models)} installed chat model(s) available.[/dim]")
    try:
        count = len(read_feedback())
    except (OSError, ValueError) as exc:
        err.print(f"[yellow]Could not read local feedback: {escape(str(exc))}[/yellow]")
    else:
        err.print(f"[dim]{count} local feedback record(s).[/dim]")


@intent_app.command("models")
def intent_models() -> None:
    """List installed Ollama chat models available to the intent classifier."""
    try:
        configuration = get_intent_configuration()
        models = available_chat_models(IntentOllamaClient(configuration.endpoint).list_models())
    except (IntentOllamaError, ValueError) as exc:
        err.print(f"[red]{escape(str(exc))}[/red]")
        raise typer.Exit(1) from exc
    if not models:
        err.print("[yellow]No chat models are installed. Configure one with `promptpump intent configure`.[/yellow]")
        return
    preferred = configuration.model or DEFAULT_INTENT_MODEL
    selected = IntentClassifier(
        IntentOllamaClient(configuration.endpoint), model=preferred
    ).resolve_model()
    table = Table("#", "Installed chat model", "Intent default")
    for index, model_name in enumerate(models, start=1):
        table.add_row(str(index), model_name, "current" if model_name == selected else "")
    Console().print(table)


def _pull_intent_model(client: IntentOllamaClient, model_name: str) -> None:
    """Display compact pull progress after the user explicitly approved a download."""
    state = {"last": "", "percent": -10}

    def progress(chunk: dict) -> None:
        status = str(chunk.get("status", "downloading"))
        total, completed = chunk.get("total"), chunk.get("completed")
        percent = int(completed * 100 / total) if isinstance(total, int) and total and isinstance(completed, int) else None
        if status != state["last"] or (percent is not None and percent >= state["percent"] + 10):
            suffix = f" {percent}%" if percent is not None else ""
            err.print(f"[dim]{escape(status)}{suffix}[/dim]")
            state["last"] = status
            if percent is not None:
                state["percent"] = percent

    err.print(f"[bold]Downloading Ollama model {escape(model_name)}…[/bold]")
    client.pull(model_name, progress)
    err.print(f"[green]Model {escape(model_name)} is installed.[/green]")


@intent_app.command("configure")
def intent_configure(
    enabled: Annotated[
        Optional[bool], typer.Option("--enable/--disable", help="Turn Smart Intent Detection on or off.")
    ] = None,
    model: Annotated[Optional[str], typer.Option("--model", help="Installed or custom Ollama model name.")] = None,
    mode: Annotated[Optional[IntentMode], typer.Option("--mode", help="Default mode: smart, confirm, auto, off.")] = None,
    endpoint: Annotated[Optional[str], typer.Option("--endpoint", help="Ollama endpoint.")] = None,
    auto_threshold: Annotated[Optional[float], typer.Option("--auto-threshold", min=0, max=1)] = None,
    confirmation_threshold: Annotated[Optional[float], typer.Option("--confirmation-threshold", min=0, max=1)] = None,
    collect_feedback: Annotated[
        Optional[bool], typer.Option("--feedback/--no-feedback", help="Store corrections locally after consent.")
    ] = None,
    timeout: Annotated[Optional[float], typer.Option("--timeout", min=0.1, max=600)] = None,
) -> None:
    """Set up local intent detection; no model is downloaded without confirmation."""
    try:
        current = get_intent_configuration()
    except ValueError as exc:
        err.print(f"[red]Invalid current configuration:[/red] {escape(str(exc))}")
        raise typer.Exit(1) from exc
    interactive = sys.stdin.isatty()
    target_enabled = enabled
    if target_enabled is None:
        if not interactive:
            err.print("[red]Use --enable or --disable in a non-interactive shell.[/red]")
            raise typer.Exit(2)
        target_enabled = typer.confirm("Enable Smart Intent Detection?", default=current.enabled)

    chosen_endpoint = (endpoint or current.endpoint).rstrip("/")
    chosen_mode = mode or current.mode
    chosen_auto_threshold = auto_threshold if auto_threshold is not None else current.auto_threshold
    chosen_confirmation_threshold = (
        confirmation_threshold
        if confirmation_threshold is not None
        else current.confirmation_threshold
    )
    chosen_timeout = timeout if timeout is not None else current.timeout
    feedback_enabled = current.collect_feedback if collect_feedback is None else collect_feedback
    if not (0 <= chosen_confirmation_threshold < chosen_auto_threshold <= 1):
        err.print("[red]Thresholds must satisfy 0 <= confirmation < auto <= 1.[/red]")
        raise typer.Exit(2)

    if not target_enabled:
        if collect_feedback is None:
            feedback_enabled = False
        try:
            saved_path = set_intent_configuration(
                replace(
                    current,
                    enabled=False,
                    endpoint=chosen_endpoint,
                    mode=chosen_mode,
                    auto_threshold=chosen_auto_threshold,
                    confirmation_threshold=chosen_confirmation_threshold,
                    collect_feedback=feedback_enabled,
                    timeout=chosen_timeout,
                )
            )
        except OSError as exc:
            err.print(f"[red]Could not save settings:[/red] {escape(str(exc))}")
            raise typer.Exit(1) from exc
        err.print(f"[green]Smart Intent Detection disabled.[/green] Saved in {saved_path}")
        return

    if interactive:
        choices = ["smart", "confirm", "auto", "off"]
        current_mode = chosen_mode.value if chosen_mode.value in choices else "smart"
        err.print("Detection modes: smart (recommended), confirm (always), auto, off")
        selected_mode = typer.prompt("Detection mode", default=current_mode)
        try:
            chosen_mode = IntentMode(selected_mode.strip().lower())
        except ValueError as exc:
            err.print("[red]Choose smart, confirm, auto, or off.[/red]")
            raise typer.Exit(2) from exc

    client = IntentOllamaClient(chosen_endpoint, timeout=chosen_timeout)
    try:
        installed = available_chat_models(client.list_models())
    except IntentOllamaError as exc:
        err.print(f"[red]{escape(str(exc))}[/red]")
        if interactive and typer.confirm("Skip setup for now?", default=True):
            err.print("[dim]No settings changed. Run `promptpump intent configure` when Ollama is ready.[/dim]")
            return
        raise typer.Exit(1) from exc

    chosen_model = model or current.model
    if interactive:
        if installed:
            err.print("Installed Ollama chat models:")
            for index, item in enumerate(installed, start=1):
                err.print(f"  {index}. {escape(item)}")
            default_model = IntentClassifier(client, model=chosen_model or DEFAULT_INTENT_MODEL).resolve_model()
            number = typer.prompt("Select a model number (0 for a custom name)", type=int,
                                  default=installed.index(default_model) + 1)
            if number == 0:
                chosen_model = typer.prompt("Ollama model name", default=chosen_model or DEFAULT_INTENT_MODEL).strip()
            elif 1 <= number <= len(installed):
                chosen_model = installed[number - 1]
            else:
                err.print("[red]Choose a listed model number or 0.[/red]")
                raise typer.Exit(2)
        else:
            chosen_model = typer.prompt("Model to install", default=chosen_model or DEFAULT_INTENT_MODEL).strip()

    if not chosen_model:
        chosen_model = IntentClassifier(client, model=DEFAULT_INTENT_MODEL).resolve_model()
    if chosen_model not in installed:
        pull_command = f"ollama pull {chosen_model}"
        if not interactive or not typer.confirm(
            f"'{chosen_model}' is not installed. Download it now? This may use substantial bandwidth and disk space.",
            default=False,
        ):
            err.print(f"[yellow]Model is not installed. Review and run `{pull_command}` if you want it.[/yellow]")
            raise typer.Exit(2)
        try:
            _pull_intent_model(client, chosen_model)
            installed = available_chat_models(client.list_models())
        except IntentOllamaError as exc:
            err.print(f"[red]{escape(str(exc))}[/red]")
            raise typer.Exit(1) from exc
        if chosen_model not in installed:
            err.print(f"[red]Ollama did not report '{escape(chosen_model)}' as installed after download.[/red]")
            raise typer.Exit(1)

    if interactive and collect_feedback is None:
        err.print(
            "[dim]Optional feedback stores your original prompt and corrected intent locally; "
            "it is never sent to a service.[/dim]"
        )
        feedback_enabled = typer.confirm("Enable local correction collection?", default=False)
    elif feedback_enabled and not current.collect_feedback and not interactive:
        err.print("[red]Enable feedback only in an interactive session where its local storage is explained.[/red]")
        raise typer.Exit(2)

    classifier = IntentClassifier(client, model=chosen_model, timeout=chosen_timeout)
    try:
        smoke = classifier.classify("Create a small image of a red fox", forced_mode=PromptMode.IMAGE)
    except IntentOllamaError as exc:
        err.print(f"[red]Test classification failed:[/red] {escape(str(exc))}")
        raise typer.Exit(1) from exc
    if smoke.primary_intent is IntentType.UNKNOWN:
        err.print(f"[red]The model returned invalid structured output:[/red] {escape(smoke.reason)}")
        raise typer.Exit(1)
    err.print(
        f"[green]Ollama and JSON validation passed.[/green] Test label: "
        f"{smoke.prompt_type.value}/{smoke.primary_intent.value} ({smoke.confidence:.0%} heuristic score)."
    )
    configured = IntentConfiguration(
        enabled=True,
        provider="ollama",
        model=chosen_model,
        endpoint=chosen_endpoint,
        mode=chosen_mode,
        auto_threshold=chosen_auto_threshold,
        confirmation_threshold=chosen_confirmation_threshold,
        collect_feedback=feedback_enabled,
        timeout=chosen_timeout,
    )
    try:
        saved_path = set_intent_configuration(configured)
    except OSError as exc:
        err.print(f"[red]Could not save settings:[/red] {escape(str(exc))}")
        raise typer.Exit(1) from exc
    err.print(f"[green]Smart Intent Detection configured.[/green] Saved in {saved_path}")


@intent_feedback_app.command("status")
def intent_feedback_status() -> None:
    """Show whether local corrections are enabled and how many are stored."""
    try:
        configuration = get_intent_configuration()
        records = read_feedback()
    except (OSError, ValueError) as exc:
        err.print(f"[red]Could not inspect feedback:[/red] {escape(str(exc))}")
        raise typer.Exit(1) from exc
    err.print(f"Local feedback collection: {'enabled' if configuration.collect_feedback else 'disabled'}")
    err.print(f"Records: {len(records)}")
    err.print(f"File: {feedback_path()}")


@intent_feedback_app.command("show")
def intent_feedback_show() -> None:
    """Display locally stored corrections for review."""
    try:
        records = read_feedback()
    except (OSError, ValueError) as exc:
        err.print(f"[red]Could not read feedback:[/red] {escape(str(exc))}")
        raise typer.Exit(1) from exc
    table = Table("Time", "Predicted", "Selected", "Original prompt")
    for record in records:
        table.add_row(
            str(record.get("timestamp", "")),
            str(record.get("predicted_intent", "")),
            str(record.get("selected_intent", "")),
            str(record.get("original_prompt", "")),
        )
    Console().print(table)


@intent_feedback_app.command("export")
def intent_feedback_export(
    destination: Annotated[
        Path, typer.Argument(help="Destination JSONL file.")
    ] = Path("promptpump-intent-feedback.jsonl"),
) -> None:
    """Export consented local corrections as a JSONL dataset."""
    if destination.exists():
        err.print(f"[red]File already exists; choose another destination:[/red] {escape(str(destination))}")
        raise typer.Exit(2)
    try:
        count = export_feedback(destination)
    except (OSError, ValueError) as exc:
        err.print(f"[red]Could not export feedback:[/red] {escape(str(exc))}")
        raise typer.Exit(1) from exc
    err.print(f"[green]Exported {count} record(s) to {escape(str(destination))}.[/green]")


if __name__ == "__main__":
    app()
