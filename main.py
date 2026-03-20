"""
main.py
─────────────────────────────────────────────────────────────
Entry point for the Video Storyteller pipeline.

Usage examples
--------------
# From a local file, translate to French:
python main.py --source data/input/story.txt --lang fr

# From a raw text string:
python main.py --text "A brave knight saved the kingdom." --lang ar

# Fetch directly from Project Gutenberg:
python main.py --gutenberg 11 --lang fr          # Alice in Wonderland

# Override number of scenes and output path:
python main.py --source story.txt --lang en --scenes 5 --output data/output/my_video.mp4

# Use bullet or screenplay summary style:
python main.py --source story.txt --lang fr --style screenplay

# Dry-run: summarize and translate only, skip video generation:
python main.py --source story.txt --lang fr --dry-run

# Enable verbose logging:
python main.py --source story.txt --lang fr --verbose
─────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path

import click
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.text import Text

load_dotenv()

console = Console()


# ─────────────────────────────────────────────
# Logging setup
# ─────────────────────────────────────────────

def _setup_logging(verbose: bool) -> None:
    level  = logging.DEBUG if verbose else logging.INFO
    fmt    = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    datefmt= "%Y-%m-%d %H:%M:%S"

    logging.basicConfig(level=level, format=fmt, datefmt=datefmt)

    # Silence noisy third-party loggers unless in verbose mode
    if not verbose:
        for noisy in ("httpx", "httpcore", "urllib3", "google"):
            logging.getLogger(noisy).setLevel(logging.WARNING)

    # File handler
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    file_handler = logging.FileHandler(log_dir / "pipeline.log", encoding="utf-8")
    file_handler.setFormatter(logging.Formatter(fmt=fmt, datefmt=datefmt))
    logging.getLogger().addHandler(file_handler)


logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Gutenberg fetcher
# ─────────────────────────────────────────────

def _fetch_gutenberg(book_id: int) -> str:
    """Download plain-text content of a Project Gutenberg book by ID."""
    import requests

    urls = [
        f"https://www.gutenberg.org/files/{book_id}/{book_id}-0.txt",
        f"https://www.gutenberg.org/files/{book_id}/{book_id}.txt",
        f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt",
    ]
    for url in urls:
        try:
            response = requests.get(url, timeout=30)
            if response.status_code == 200:
                console.print(f"  [green]✓[/green] Fetched Gutenberg book #{book_id} from {url}")
                return response.text
        except requests.RequestException:
            continue

    raise click.ClickException(
        f"Could not fetch Gutenberg book #{book_id}. "
        "Check the ID at https://www.gutenberg.org"
    )


# ─────────────────────────────────────────────
# Pipeline runner
# ─────────────────────────────────────────────

def _run_pipeline(
    source_text: str,
    language:    str,
    scenes:      int,
    style:       str,
    output:      Path | None,
    dry_run:     bool,
) -> Path | None:
    """
    Execute the full story-to-video pipeline.

    Returns the output video path, or None if --dry-run.
    """
    from core.summarizer import Summarizer, SummaryStyle
    from core.translator import Translator, TranslationTone
    from agents.orchestrator import Orchestrator

    start = time.time()

    # ── Step 1: Summarize ──────────────────────────────────
    console.print("\n[bold cyan]Step 1/4[/bold cyan] — Summarizing story…")
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        TimeElapsedColumn(),
        console=console,
        transient=True,
    ) as progress:
        progress.add_task("Running Gemini summarizer…", total=None)
        summarizer = Summarizer(
            style=SummaryStyle(style),
            max_summary_tokens=1024,
        )
        summary = summarizer.summarize(source=source_text, language="en")

    console.print(f"  [green]✓[/green] Summary ready — "
                  f"{summary.word_count} words | "
                  f"mood: [bold]{summary.mood}[/bold] | "
                  f"chunks: {summary.chunk_count}")
    if summary.characters:
        console.print(f"  [dim]Characters: {', '.join(summary.characters)}[/dim]")

    logger.info("Summary: %d words, mood=%s, chunks=%d",
                summary.word_count, summary.mood, summary.chunk_count)

    # ── Step 2: Translate ──────────────────────────────────
    if language.lower() != "en":
        console.print(f"\n[bold cyan]Step 2/4[/bold cyan] — Translating to [bold]{language}[/bold]…")
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            TimeElapsedColumn(),
            console=console,
            transient=True,
        ) as progress:
            progress.add_task("Running Gemini translator…", total=None)
            translator   = Translator(
                target_language=language,
                tone=TranslationTone.CINEMATIC,
            )
            translation  = translator.translate_summary_result(summary)
        translated_text = translation.text
        console.print(f"  [green]✓[/green] Translation ready — "
                      f"{translation.word_count} words "
                      f"({translation.source_language} → {translation.target_language})")
    else:
        console.print("\n[bold cyan]Step 2/4[/bold cyan] — Skipping translation (target is English)")
        translated_text = summary.text

    # ── Dry-run exit ───────────────────────────────────────
    if dry_run:
        console.print("\n[bold yellow]Dry-run mode[/bold yellow] — stopping before video generation.")
        console.print(Panel(
            translated_text[:800] + ("…" if len(translated_text) > 800 else ""),
            title="[bold]Summary Preview[/bold]",
            border_style="yellow",
        ))
        elapsed = time.time() - start
        console.print(f"\n[dim]Completed in {elapsed:.1f}s[/dim]")
        return None

    # ── Step 3 + 4: Orchestrate ───────────────────────────
    console.print(f"\n[bold cyan]Steps 3–4/4[/bold cyan] — Generating scenes and assembling video…")
    console.print(f"  [dim]Scenes: {scenes} | Language: {language} | Style: {style}[/dim]")

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        TimeElapsedColumn(),
        console=console,
        transient=True,
    ) as progress:
        progress.add_task("Running agents (image → audio → music → assembly)…", total=None)
        orchestrator = Orchestrator()
        orchestrator.max_scenes = scenes
        video_path   = orchestrator.run(
            summary     = translated_text,
            language    = language,
            output_path = output,
        )

    elapsed = time.time() - start
    console.print(f"\n  [green]✓[/green] Video assembled: [bold]{video_path}[/bold]")
    console.print(f"  [dim]Total time: {elapsed:.1f}s[/dim]")
    return video_path

def _ensure_directories() -> None:
    """Create all required project directories if they don't exist."""
    dirs = [
        Path("data/input"),
        Path("data/processed"),
        Path("data/output"),
        Path("assets/images"),
        Path("assets/audio"),
        Path("assets/music"),
        Path("logs"),
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────

@click.command(
    help="Transform a story into a cinematic short video using AI agents.",
    context_settings={"help_option_names": ["-h", "--help"]},
)
@click.option(
    "--source", "-s",
    type=click.Path(exists=True, file_okay=True, dir_okay=False, path_type=Path),
    default=None,
    help="Path to a source text file (.txt, .pdf, .epub).",
)
@click.option(
    "--text", "-t",
    type=str,
    default=None,
    help="Raw story text passed directly as a string.",
)
@click.option(
    "--gutenberg", "-g",
    type=int,
    default=None,
    metavar="BOOK_ID",
    help="Project Gutenberg book ID to fetch automatically (e.g. 11 for Alice in Wonderland).",
)
@click.option(
    "--lang", "-l",
    type=str,
    default=os.getenv("DEFAULT_LANGUAGE", "fr"),
    show_default=True,
    help="Target language for the video narration (ISO 639-1 code, e.g. fr, ar, en).",
)
@click.option(
    "--scenes", "-n",
    type=click.IntRange(min=1, max=20),
    default=int(os.getenv("MAX_SCENES", 10)),
    show_default=True,
    help="Number of scenes to generate (1–20).",
)
@click.option(
    "--style",
    type=click.Choice(["narrative", "bullet", "screenplay"], case_sensitive=False),
    default="narrative",
    show_default=True,
    help="Summary style used to break down the story.",
)
@click.option(
    "--output", "-o",
    type=click.Path(path_type=Path),
    default=None,
    help="Output video file path. Defaults to data/output/video_<timestamp>.mp4.",
)
@click.option(
    "--dry-run",
    is_flag=True,
    default=False,
    help="Run summarization and translation only — skip video generation.",
)
@click.option(
    "--verbose", "-v",
    is_flag=True,
    default=False,
    help="Enable DEBUG-level logging.",
)
def main(
    source:    Path | None,
    text:      str | None,
    gutenberg: int | None,
    lang:      str,
    scenes:    int,
    style:     str,
    output:    Path | None,
    dry_run:   bool,
    verbose:   bool,
) -> None:

    _setup_logging(verbose)
    _ensure_directories()

    # ── Banner ─────────────────────────────────────────────
    console.print(Panel.fit(
        Text("🎬  Video Storyteller", style="bold white"),
        subtitle="[dim]Agentic AI Pipeline[/dim]",
        border_style="cyan",
    ))

    # ── Validate: exactly one source must be provided ─────
    provided = sum([source is not None, text is not None, gutenberg is not None])
    if provided == 0:
        raise click.UsageError(
            "You must provide exactly one of: --source, --text, or --gutenberg."
        )
    if provided > 1:
        raise click.UsageError(
            "Only one input source is allowed at a time: --source, --text, or --gutenberg."
        )

    # ── Validate language ──────────────────────────────────
    try:
        from core.translator import validate_language_code
        validate_language_code(lang)
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint="'--lang'")

    # ── Validate API key ───────────────────────────────────
    if not os.getenv("GEMINI_API_KEY"):
        raise click.ClickException(
            "GEMINI_API_KEY is not set. Add it to your .env file or export it:\n"
            "  export GEMINI_API_KEY='your_key_here'"
        )

    # ── Load source text ───────────────────────────────────
    console.print()
    if source:
        console.print(f"[bold]Source:[/bold]  {source}  [dim]({source.stat().st_size // 1024} KB)[/dim]")
        source_text = source.read_text(encoding="utf-8")
    elif text:
        console.print(f"[bold]Source:[/bold]  [dim]raw text ({len(text)} chars)[/dim]")
        source_text = text
    else:
        console.print(f"[bold]Source:[/bold]  Project Gutenberg book #{gutenberg}")
        source_text = _fetch_gutenberg(gutenberg)

    console.print(f"[bold]Language:[/bold] {lang} | "
                  f"[bold]Scenes:[/bold] {scenes} | "
                  f"[bold]Style:[/bold] {style} | "
                  f"[bold]Dry-run:[/bold] {dry_run}")

    # ── Run pipeline ───────────────────────────────────────
    try:
        video_path = _run_pipeline(
            source_text=source_text,
            language=lang,
            scenes=scenes,
            style=style,
            output=output,
            dry_run=dry_run,
        )
    except KeyboardInterrupt:
        console.print("\n[yellow]Pipeline interrupted by user.[/yellow]")
        sys.exit(1)
    except Exception as exc:
        logger.exception("Pipeline failed: %s", exc)
        console.print(f"\n[bold red]Error:[/bold red] {exc}")
        console.print("[dim]Check logs/pipeline.log for full traceback.[/dim]")
        sys.exit(1)

    # ── Success ────────────────────────────────────────────
    if video_path:
        console.print(Panel(
            f"[bold green]✓ Video ready[/bold green]\n\n"
            f"[bold]{video_path}[/bold]",
            border_style="green",
            title="Pipeline Complete",
        ))


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────

if __name__ == "__main__":
    main()