"""
core/summarizer.py
─────────────────────────────────────────────────────────────
Responsible for condensing raw literary text into a clean,
scene-ready narrative summary using Gemini AI.

Features:
  - Single-pass summarization     (short texts)
  - Chunked / map-reduce          (long texts exceeding token limit)
  - Multiple output styles        (narrative | bullet | screenplay)
  - Character & dialogue extraction
  - Mood detection
  - File ingestion                (.txt, .pdf, .epub)
─────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import yaml

from core.gemini_client import GeminiClient, GeminiModel, get_client

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# Configuration helpers
# ─────────────────────────────────────────────

def _load_settings() -> dict[str, Any]:
    settings_path = Path("config/settings.yaml")
    if settings_path.exists():
        with settings_path.open("r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}

def _resolve(value: Any, fallback: str) -> str:
    if isinstance(value, str) and not value.startswith("${"):
        return value
    return fallback

_SETTINGS = _load_settings()
_SUM_CFG  = _SETTINGS.get("summarizer", {})

DEFAULT_MAX_INPUT_TOKENS  = int(_SUM_CFG.get("max_input_tokens",  8192))
DEFAULT_MAX_SUMMARY_TOKENS= int(_SUM_CFG.get("max_summary_tokens", 1024))
DEFAULT_STYLE             = _SUM_CFG.get("style", "narrative")
DEFAULT_PRESERVE_DIALOGUE = bool(_SUM_CFG.get("preserve_dialogue", True))

# Rough characters-per-token estimate for chunking heuristic
_CHARS_PER_TOKEN = 4


# ─────────────────────────────────────────────
# Public types
# ─────────────────────────────────────────────

class SummaryStyle(str, Enum):
    """Output format for the generated summary."""
    NARRATIVE   = "narrative"    # Flowing prose (default)
    BULLET      = "bullet"       # Bullet-point scene list
    SCREENPLAY  = "screenplay"   # Screenplay / scene-heading format


@dataclass
class SummaryResult:
    """
    Container for a completed summarization.

    Attributes
    ----------
    text          : The final summary text.
    style         : The SummaryStyle used.
    language      : Target language of the summary.
    characters    : Key characters extracted from the story.
    mood          : Overall emotional mood of the story.
    word_count    : Number of words in the summary.
    chunk_count   : Number of chunks processed (1 = single-pass).
    raw_chunks    : Intermediate chunk summaries (for debugging).
    """
    text:         str
    style:        SummaryStyle
    language:     str
    characters:   list[str]         = field(default_factory=list)
    mood:         str               = "unknown"
    word_count:   int               = 0
    chunk_count:  int               = 1
    raw_chunks:   list[str]         = field(default_factory=list)

    def __post_init__(self) -> None:
        self.word_count = len(self.text.split())

    def __repr__(self) -> str:
        return (
            f"<SummaryResult style={self.style.value!r} "
            f"mood={self.mood!r} words={self.word_count} "
            f"chunks={self.chunk_count}>"
        )


# ─────────────────────────────────────────────
# Summarizer
# ─────────────────────────────────────────────

class Summarizer:
    """
    Summarize raw literary text into structured, scene-ready narratives.

    Usage
    -----
    >>> summarizer = Summarizer()
    >>> result = summarizer.summarize("path/to/story.txt", language="fr")
    >>> print(result.text)
    >>> print(result.characters)
    >>> print(result.mood)
    """

    def __init__(
        self,
        client:            GeminiClient | None = None,
        max_input_tokens:  int                 = DEFAULT_MAX_INPUT_TOKENS,
        max_summary_tokens:int                 = DEFAULT_MAX_SUMMARY_TOKENS,
        style:             SummaryStyle        = SummaryStyle(DEFAULT_STYLE),
        preserve_dialogue: bool                = DEFAULT_PRESERVE_DIALOGUE,
    ) -> None:
        """
        Parameters
        ----------
        client             : GeminiClient instance. Created automatically if None.
        max_input_tokens   : Max tokens the model accepts per chunk.
        max_summary_tokens : Max tokens for the output summary.
        style              : SummaryStyle (narrative | bullet | screenplay).
        preserve_dialogue  : Keep important character dialogue in the summary.
        """
        self._client             = client or get_client(
            model=GeminiModel.PRO, max_tokens=max_summary_tokens
        )
        self.max_input_tokens    = max_input_tokens
        self.max_summary_tokens  = max_summary_tokens
        self.style               = style
        self.preserve_dialogue   = preserve_dialogue
        self._max_chunk_chars    = max_input_tokens * _CHARS_PER_TOKEN

        logger.info(
            "Summarizer ready — style: %s | max_input: %d tokens | max_output: %d tokens",
            self.style.value, self.max_input_tokens, self.max_summary_tokens,
        )

    # ─────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────

    def summarize(
        self,
        source:   str | Path,
        language: str = "en",
    ) -> SummaryResult:
        """
        Summarize a story from a file path or raw text string.

        Parameters
        ----------
        source   : File path (.txt / .pdf / .epub) or a raw text string.
        language : Target language for the summary (ISO 639-1 code, e.g. "fr").

        Returns
        -------
        SummaryResult : Structured container with text, characters, mood, etc.
        """
        text = self._load_source(source)
        logger.info("Source loaded — %d characters", len(text))

        chunks = self._split_into_chunks(text)
        logger.info("Processing %d chunk(s)…", len(chunks))

        if len(chunks) == 1:
            summary_text, raw_chunks = self._summarize_single(chunks[0], language)
        else:
            summary_text, raw_chunks = self._summarize_chunked(chunks, language)

        characters = self._extract_characters(summary_text)
        mood       = self._detect_mood(summary_text)

        result = SummaryResult(
            text        = summary_text,
            style       = self.style,
            language    = language,
            characters  = characters,
            mood        = mood,
            chunk_count = len(chunks),
            raw_chunks  = raw_chunks,
        )
        logger.info("Summarization complete — %s", result)
        return result

    def summarize_text(self, text: str, language: str = "en") -> SummaryResult:
        """
        Summarize a raw text string directly (no file I/O).

        Parameters
        ----------
        text     : Raw story text.
        language : Target language code.
        """
        return self.summarize(source=text, language=language)

    # ─────────────────────────────────────────
    # Core summarization strategies
    # ─────────────────────────────────────────

    def _summarize_single(
        self,
        text:     str,
        language: str,
    ) -> tuple[str, list[str]]:
        """Single-pass summarization for texts within the token budget."""
        logger.debug("Single-pass summarization.")
        prompt = self._build_summary_prompt(text, language)
        result = self._client.generate(prompt)
        return result, [result]

    def _summarize_chunked(
        self,
        chunks:   list[str],
        language: str,
    ) -> tuple[str, list[str]]:
        """
        Map-reduce summarization for long texts:
          1. Summarize each chunk independently   (map)
          2. Merge chunk summaries into one final  (reduce)
        """
        logger.debug("Map-reduce summarization over %d chunks.", len(chunks))

        # ── MAP: summarize each chunk ──
        chunk_summaries: list[str] = []
        for i, chunk in enumerate(chunks, start=1):
            logger.debug("Summarizing chunk %d/%d…", i, len(chunks))
            prompt  = self._build_chunk_prompt(chunk, i, len(chunks), language)
            summary = self._client.generate(prompt)
            chunk_summaries.append(summary)

        # ── REDUCE: merge all chunk summaries ──
        logger.debug("Merging %d chunk summaries…", len(chunk_summaries))
        merged_input = "\n\n---\n\n".join(chunk_summaries)
        final_prompt = self._build_merge_prompt(merged_input, language)
        final        = self._client.generate(final_prompt)

        return final, chunk_summaries

    # ─────────────────────────────────────────
    # Prompt builders
    # ─────────────────────────────────────────

    def _build_summary_prompt(self, text: str, language: str) -> str:
        style_instruction = self._style_instruction()
        dialogue_note     = (
            "Preserve important character dialogue verbatim where it adds impact."
            if self.preserve_dialogue else ""
        )
        return f"""You are a professional literary editor and screenwriter.

Summarize the following story into a vivid, cohesive narrative of no more than \
{self.max_summary_tokens} tokens.

Requirements:
- Write in {language} (ISO 639-1 language code).
- {style_instruction}
- Preserve key characters, emotional arcs, and pivotal scenes.
- Capture the overall mood and atmosphere.
{f"- {dialogue_note}" if dialogue_note else ""}

Story:
{text}"""

    def _build_chunk_prompt(
        self, chunk: str, index: int, total: int, language: str
    ) -> str:
        return f"""You are summarizing part {index} of {total} of a longer story.

Provide a concise summary of THIS SECTION ONLY in {language}.
- Keep it under 300 tokens.
- Focus on: events, characters introduced, and emotional beats.
- Do not conclude the story — this is a partial section.

Section {index}/{total}:
{chunk}"""

    def _build_merge_prompt(self, merged: str, language: str) -> str:
        style_instruction = self._style_instruction()
        return f"""You are a professional literary editor.

Below are summaries of consecutive sections of the same story.
Merge them into a single, unified, flowing summary in {language}.

Requirements:
- No more than {self.max_summary_tokens} tokens.
- {style_instruction}
- Eliminate repetition and smooth transitions between sections.
- Preserve the complete narrative arc from beginning to end.

Section Summaries:
{merged}"""

    def _style_instruction(self) -> str:
        """Return the style-specific instruction line."""
        instructions = {
            SummaryStyle.NARRATIVE:  (
                "Write as flowing prose paragraphs, like a short story synopsis."
            ),
            SummaryStyle.BULLET:     (
                "Write as a numbered list of key scenes and plot points."
            ),
            SummaryStyle.SCREENPLAY: (
                "Write in screenplay format: INT./EXT. scene headings, "
                "action lines, and brief character dialogue cues."
            ),
        }
        return instructions[self.style]

    # ─────────────────────────────────────────
    # Metadata extraction
    # ─────────────────────────────────────────

    def _extract_characters(self, summary: str) -> list[str]:
        """
        Ask Gemini to extract the main character names from the summary.
        Returns a deduplicated list of names.
        """
        prompt = f"""Extract the names of all main characters from the following story summary.
Return ONLY a JSON array of name strings. No explanation, no markdown.
Example: ["Alice", "The White Rabbit", "The Queen"]

Summary:
{summary}"""
        try:
            characters: list[str] = self._client.generate_json(prompt)
            if isinstance(characters, list):
                return [str(c) for c in characters]
        except (ValueError, TypeError) as exc:
            logger.warning("Character extraction failed: %s", exc)
        return []

    def _detect_mood(self, summary: str) -> str:
        """
        Ask Gemini to classify the overall mood of the story.
        Returns one of: dramatic | serene | tense | joyful | melancholic | mysterious
        """
        valid_moods = ["dramatic", "serene", "tense", "joyful", "melancholic", "mysterious"]
        prompt = f"""Classify the overall emotional mood of the following story summary.
Choose EXACTLY ONE word from this list: {", ".join(valid_moods)}.
Respond with only that single word, nothing else.

Summary:
{summary}"""
        try:
            mood = self._client.generate(prompt).strip().lower()
            # Sanitize: only accept known moods
            mood = re.sub(r"[^a-z]", "", mood)
            if mood in valid_moods:
                return mood
            logger.warning("Unexpected mood value '%s', defaulting to 'dramatic'.", mood)
        except Exception as exc:
            logger.warning("Mood detection failed: %s", exc)
        return "dramatic"

    # ─────────────────────────────────────────
    # Source loading & chunking
    # ─────────────────────────────────────────

    def _load_source(self, source: str | Path) -> str:
        """
        Load text from a file path or return the string as-is.
        Supports .txt, .pdf (via PyMuPDF), and .epub (via ebooklib).
        """
        path = Path(source) if not isinstance(source, str) else None

        # Check if the string is a file path that exists on disk
        if isinstance(source, str):
            candidate = Path(source)
            if candidate.exists() and candidate.is_file():
                path = candidate

        if path is not None:
            return self._read_file(path)

        # Treat as raw text
        return source

    @staticmethod
    def _read_file(path: Path) -> str:
        """Read and return text content from .txt, .pdf, or .epub files."""
        suffix = path.suffix.lower()

        if suffix == ".txt":
            return path.read_text(encoding="utf-8")

        if suffix == ".pdf":
            try:
                import fitz  # PyMuPDF
                doc  = fitz.open(str(path))
                text = "\n".join(page.get_text() for page in doc)
                doc.close()
                return text
            except ImportError:
                raise ImportError(
                    "PyMuPDF is required for PDF support. "
                    "Install it with: pip install pymupdf"
                )

        if suffix == ".epub":
            try:
                import ebooklib
                from ebooklib import epub
                from bs4 import BeautifulSoup

                book  = epub.read_epub(str(path))
                parts = []
                for item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT):
                    soup = BeautifulSoup(item.get_content(), "html.parser")
                    parts.append(soup.get_text())
                return "\n".join(parts)
            except ImportError:
                raise ImportError(
                    "ebooklib and beautifulsoup4 are required for EPUB support. "
                    "Install them with: pip install ebooklib beautifulsoup4"
                )

        raise ValueError(
            f"Unsupported file format: '{suffix}'. "
            "Supported formats: .txt, .pdf, .epub"
        )

    def _split_into_chunks(self, text: str) -> list[str]:
        """
        Split text into chunks that fit within the model's token budget.
        Splits on paragraph boundaries to preserve context.
        """
        if len(text) <= self._max_chunk_chars:
            return [text]

        paragraphs = re.split(r"\n{2,}", text)
        chunks:  list[str] = []
        current: list[str] = []
        current_len = 0

        for para in paragraphs:
            para_len = len(para)
            if current_len + para_len > self._max_chunk_chars and current:
                chunks.append("\n\n".join(current))
                current     = []
                current_len = 0
            current.append(para)
            current_len += para_len

        if current:
            chunks.append("\n\n".join(current))

        logger.debug("Text split into %d chunks (max %d chars each).", len(chunks), self._max_chunk_chars)
        return chunks


# ─────────────────────────────────────────────
# Module-level convenience function
# ─────────────────────────────────────────────

def summarize(
    source:    str | Path,
    language:  str          = "en",
    style:     SummaryStyle = SummaryStyle.NARRATIVE,
    client:    GeminiClient | None = None,
) -> SummaryResult:
    """
    One-liner convenience wrapper around Summarizer.

    Usage
    -----
    >>> from core.summarizer import summarize, SummaryStyle
    >>> result = summarize("data/input/story.txt", language="fr")
    >>> result = summarize(raw_text, style=SummaryStyle.SCREENPLAY)
    """
    s = Summarizer(client=client, style=style)
    return s.summarize(source=source, language=language)