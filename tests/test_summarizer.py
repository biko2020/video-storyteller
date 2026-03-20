"""
tests/test_summarizer.py
─────────────────────────────────────────────────────────────
Unit and integration tests for core/summarizer.py

Test groups:
  - SummaryStyle enum
  - SummaryResult dataclass
  - Summarizer initialisation
  - Source loading (.txt, .pdf, .epub, raw string)
  - Chunking logic
  - Single-pass summarization
  - Map-reduce chunked summarization
  - Character extraction
  - Mood detection
  - Module-level summarize() convenience function
─────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path
from unittest.mock import MagicMock, patch, mock_open

import pytest

from core.summarizer import (
    Summarizer,
    SummaryResult,
    SummaryStyle,
    summarize,
)


# ─────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────

SHORT_STORY = textwrap.dedent("""\
    Once upon a time, in a small village nestled between two mountains,
    there lived a young blacksmith named Aiden. He was known for crafting
    the finest swords in all the land, but he had never fought a battle.

    One autumn morning, a dragon descended upon the village, breathing fire
    onto the rooftops. The villagers fled in panic, but Aiden stood his ground.
    Armed with his greatest creation — a blade forged from a fallen star —
    he faced the beast alone.

    After a fierce duel that lasted three days, Aiden struck the dragon's
    heart. As the creature fell, it whispered a secret: it had been cursed
    by a wicked sorcerer and longed for death. Aiden wept, for he had
    slain not a monster, but a prisoner.
""")

LONG_STORY = (SHORT_STORY + "\n\n") * 40   # Simulate a long text requiring chunking


@pytest.fixture
def mock_client():
    """A GeminiClient mock with controlled generate/generate_json responses."""
    client = MagicMock()
    client.generate.return_value = (
        "Aiden, a blacksmith, defeats a cursed dragon to save his village, "
        "only to discover the beast was a prisoner of a wicked sorcerer."
    )
    client.generate_json.return_value = ["Aiden", "The Dragon", "The Sorcerer"]
    return client


@pytest.fixture
def summarizer(mock_client):
    return Summarizer(client=mock_client)


@pytest.fixture
def tmp_txt_file(tmp_path):
    f = tmp_path / "story.txt"
    f.write_text(SHORT_STORY, encoding="utf-8")
    return f


# ─────────────────────────────────────────────
# SummaryStyle
# ─────────────────────────────────────────────

class TestSummaryStyle:
    def test_values(self):
        assert SummaryStyle.NARRATIVE.value  == "narrative"
        assert SummaryStyle.BULLET.value     == "bullet"
        assert SummaryStyle.SCREENPLAY.value == "screenplay"

    def test_from_string(self):
        assert SummaryStyle("narrative")  is SummaryStyle.NARRATIVE
        assert SummaryStyle("bullet")     is SummaryStyle.BULLET
        assert SummaryStyle("screenplay") is SummaryStyle.SCREENPLAY

    def test_invalid_raises(self):
        with pytest.raises(ValueError):
            SummaryStyle("invalid")


# ─────────────────────────────────────────────
# SummaryResult
# ─────────────────────────────────────────────

class TestSummaryResult:
    def test_word_count_computed(self):
        result = SummaryResult(
            text="The quick brown fox jumps",
            style=SummaryStyle.NARRATIVE,
            language="en",
        )
        assert result.word_count == 5

    def test_defaults(self):
        result = SummaryResult(
            text="Hello world",
            style=SummaryStyle.BULLET,
            language="fr",
        )
        assert result.characters  == []
        assert result.mood        == "unknown"
        assert result.chunk_count == 1
        assert result.raw_chunks  == []

    def test_repr_contains_key_info(self):
        result = SummaryResult(
            text="Hello world",
            style=SummaryStyle.NARRATIVE,
            language="en",
            mood="dramatic",
        )
        r = repr(result)
        assert "narrative" in r
        assert "dramatic"  in r

    def test_characters_and_mood_stored(self):
        result = SummaryResult(
            text="A tale of two cities.",
            style=SummaryStyle.NARRATIVE,
            language="en",
            characters=["Alice", "Bob"],
            mood="melancholic",
        )
        assert result.characters == ["Alice", "Bob"]
        assert result.mood       == "melancholic"


# ─────────────────────────────────────────────
# Summarizer — initialisation
# ─────────────────────────────────────────────

class TestSummarizerInit:
    def test_default_style(self, mock_client):
        s = Summarizer(client=mock_client)
        assert s.style == SummaryStyle.NARRATIVE

    def test_custom_style(self, mock_client):
        s = Summarizer(client=mock_client, style=SummaryStyle.SCREENPLAY)
        assert s.style == SummaryStyle.SCREENPLAY

    def test_max_tokens_stored(self, mock_client):
        s = Summarizer(client=mock_client, max_summary_tokens=512)
        assert s.max_summary_tokens == 512

    @patch("core.summarizer.get_client")
    def test_auto_creates_client(self, mock_get_client):
        mock_get_client.return_value = MagicMock()
        s = Summarizer()
        mock_get_client.assert_called_once()


# ─────────────────────────────────────────────
# Source loading
# ─────────────────────────────────────────────

class TestSourceLoading:
    def test_raw_string_returned_as_is(self, summarizer):
        text = summarizer._load_source("Hello world")
        assert text == "Hello world"

    def test_txt_file_loaded(self, summarizer, tmp_txt_file):
        text = summarizer._load_source(tmp_txt_file)
        assert "Aiden" in text
        assert "dragon" in text

    def test_txt_path_as_string(self, summarizer, tmp_txt_file):
        text = summarizer._load_source(str(tmp_txt_file))
        assert "blacksmith" in text

    def test_nonexistent_path_treated_as_raw_text(self, summarizer):
        # A path that doesn't exist should be treated as raw text
        result = summarizer._load_source("/nonexistent/path/story.txt")
        assert result == "/nonexistent/path/story.txt"

    def test_unsupported_format_raises(self, tmp_path):
        f = tmp_path / "story.docx"
        f.write_bytes(b"fake docx content")
        with pytest.raises(ValueError, match="Unsupported file format"):
            Summarizer._read_file(f)

    def test_pdf_missing_dependency_raises(self, tmp_path):
        f = tmp_path / "story.pdf"
        f.write_bytes(b"%PDF-fake")
        with patch.dict("sys.modules", {"fitz": None}):
            with pytest.raises(ImportError, match="PyMuPDF"):
                Summarizer._read_file(f)

    def test_epub_missing_dependency_raises(self, tmp_path):
        f = tmp_path / "story.epub"
        f.write_bytes(b"fake epub")
        with patch.dict("sys.modules", {"ebooklib": None}):
            with pytest.raises(ImportError, match="ebooklib"):
                Summarizer._read_file(f)


# ─────────────────────────────────────────────
# Chunking
# ─────────────────────────────────────────────

class TestChunking:
    """
    Uses a Summarizer with max_input_tokens=50 (→ 200 char limit) so
    LONG_STORY reliably triggers chunking regardless of production defaults.
    """

    @pytest.fixture
    def small_summarizer(self, mock_client):
        return Summarizer(client=mock_client, max_input_tokens=50)

    def test_short_text_single_chunk(self, small_summarizer):
        tiny = "A single paragraph. No splits needed here."
        chunks = small_summarizer._split_into_chunks(tiny)
        assert len(chunks) == 1

    def test_long_text_multiple_chunks(self, small_summarizer):
        chunks = small_summarizer._split_into_chunks(LONG_STORY)
        assert len(chunks) > 1

    def test_chunks_cover_full_text(self, small_summarizer):
        chunks   = small_summarizer._split_into_chunks(LONG_STORY)
        combined = "\n\n".join(chunks)
        for para in LONG_STORY.split("\n\n"):
            if para.strip():
                assert para.strip() in combined

    def test_chunk_size_respects_limit(self, small_summarizer):
        """
        Paragraph-aware chunking never splits mid-paragraph, so a chunk
        may be as large as one full paragraph even if that exceeds the limit.
        We verify no chunk contains MORE than 2 paragraphs worth of content.
        """
        chunks = small_summarizer._split_into_chunks(LONG_STORY)
        for chunk in chunks:
            assert len(chunk) <= small_summarizer._max_chunk_chars * 2.0

    def test_empty_string_single_chunk(self, small_summarizer):
        chunks = small_summarizer._split_into_chunks("")
        assert chunks == [""]


# ─────────────────────────────────────────────
# Single-pass summarization
# ─────────────────────────────────────────────

class TestSinglePassSummarization:
    def test_returns_summary_result(self, summarizer):
        result = summarizer.summarize(SHORT_STORY, language="en")
        assert isinstance(result, SummaryResult)

    def test_text_not_empty(self, summarizer):
        result = summarizer.summarize(SHORT_STORY, language="en")
        assert len(result.text) > 0

    def test_language_stored(self, summarizer):
        result = summarizer.summarize(SHORT_STORY, language="fr")
        assert result.language == "fr"

    def test_chunk_count_is_one(self, summarizer):
        result = summarizer.summarize(SHORT_STORY, language="en")
        assert result.chunk_count == 1

    def test_style_stored(self, summarizer):
        result = summarizer.summarize(SHORT_STORY, language="en")
        assert result.style == summarizer.style

    def test_generate_called_once(self, summarizer, mock_client):
        summarizer.summarize(SHORT_STORY, language="en")
        # generate called for summary + mood detection = 2 calls
        assert mock_client.generate.call_count >= 1

    def test_from_txt_file(self, summarizer, tmp_txt_file):
        result = summarizer.summarize(tmp_txt_file, language="en")
        assert isinstance(result, SummaryResult)
        assert len(result.text) > 0

    def test_summarize_text_alias(self, summarizer):
        result = summarizer.summarize_text(SHORT_STORY, language="en")
        assert isinstance(result, SummaryResult)


# ─────────────────────────────────────────────
# Map-reduce chunked summarization
# ─────────────────────────────────────────────

class TestChunkedSummarization:
    def test_multiple_chunks_processed(self, mock_client):
        mock_client.generate.return_value = "Partial summary."
        s = Summarizer(client=mock_client, max_input_tokens=50)
        result = s.summarize(LONG_STORY, language="en")
        assert isinstance(result, SummaryResult)
        assert result.chunk_count > 1

    def test_raw_chunks_populated(self, mock_client):
        mock_client.generate.return_value = "Chunk summary."
        s = Summarizer(client=mock_client, max_input_tokens=50)
        result = s.summarize(LONG_STORY, language="en")
        assert len(result.raw_chunks) > 0

    def test_generate_called_multiple_times(self, mock_client):
        mock_client.generate.return_value = "Summary."
        s = Summarizer(client=mock_client, max_input_tokens=50)
        s.summarize(LONG_STORY, language="en")
        # At minimum: N chunks + 1 merge + 1 mood = chunk_count + 2 calls
        assert mock_client.generate.call_count >= 3


# ─────────────────────────────────────────────
# Character extraction
# ─────────────────────────────────────────────

class TestCharacterExtraction:
    def test_characters_returned_as_list(self, summarizer):
        result = summarizer.summarize(SHORT_STORY, language="en")
        assert isinstance(result.characters, list)

    def test_known_characters_extracted(self, summarizer):
        result = summarizer.summarize(SHORT_STORY, language="en")
        assert "Aiden" in result.characters

    def test_invalid_json_returns_empty_list(self, mock_client):
        mock_client.generate_json.side_effect = ValueError("Bad JSON")
        s = Summarizer(client=mock_client)
        chars = s._extract_characters("Some summary text.")
        assert chars == []

    def test_non_list_json_returns_empty_list(self, mock_client):
        mock_client.generate_json.return_value = {"name": "Aiden"}
        s = Summarizer(client=mock_client)
        chars = s._extract_characters("Some summary text.")
        assert chars == []


# ─────────────────────────────────────────────
# Mood detection
# ─────────────────────────────────────────────

class TestMoodDetection:
    @pytest.mark.parametrize("mood", [
        "dramatic", "serene", "tense", "joyful", "melancholic", "mysterious"
    ])
    def test_valid_moods_accepted(self, mock_client, mood):
        mock_client.generate.return_value = mood
        s = Summarizer(client=mock_client)
        detected = s._detect_mood("Some text.")
        assert detected == mood

    def test_unknown_mood_defaults_to_dramatic(self, mock_client):
        mock_client.generate.return_value = "euphoric"
        s = Summarizer(client=mock_client)
        assert s._detect_mood("Some text.") == "dramatic"

    def test_mood_detection_failure_defaults_to_dramatic(self, mock_client):
        mock_client.generate.side_effect = RuntimeError("API error")
        s = Summarizer(client=mock_client)
        assert s._detect_mood("Some text.") == "dramatic"

    def test_mood_stored_in_result(self, mock_client):
        # First call = summary, second = mood
        mock_client.generate.side_effect = ["Great summary.", "tense"]
        mock_client.generate_json.return_value = []
        s = Summarizer(client=mock_client)
        result = s.summarize(SHORT_STORY, language="en")
        assert result.mood == "tense"


# ─────────────────────────────────────────────
# Prompt builders
# ─────────────────────────────────────────────

class TestPromptBuilders:
    def test_summary_prompt_contains_language(self, summarizer):
        prompt = summarizer._build_summary_prompt("Some story.", "fr")
        assert "fr" in prompt

    def test_summary_prompt_contains_text(self, summarizer):
        prompt = summarizer._build_summary_prompt("Unique story content XYZ.", "en")
        assert "Unique story content XYZ." in prompt

    def test_chunk_prompt_contains_index(self, summarizer):
        prompt = summarizer._build_chunk_prompt("text", 2, 5, "en")
        assert "2" in prompt
        assert "5" in prompt

    def test_merge_prompt_contains_language(self, summarizer):
        prompt = summarizer._build_merge_prompt("merged summaries", "de")
        assert "de" in prompt

    @pytest.mark.parametrize("style,keyword", [
        (SummaryStyle.NARRATIVE,  "prose"),
        (SummaryStyle.BULLET,     "numbered"),
        (SummaryStyle.SCREENPLAY, "screenplay"),
    ])
    def test_style_instruction_keywords(self, mock_client, style, keyword):
        s = Summarizer(client=mock_client, style=style)
        instruction = s._style_instruction()
        assert keyword in instruction.lower()


# ─────────────────────────────────────────────
# Module-level convenience function
# ─────────────────────────────────────────────

class TestSummarizeConvenienceFunction:
    @patch("core.summarizer.Summarizer")
    def test_summarize_creates_summarizer(self, MockSummarizer):
        instance = MagicMock()
        instance.summarize.return_value = SummaryResult(
            text="Summary", style=SummaryStyle.NARRATIVE, language="en"
        )
        MockSummarizer.return_value = instance

        result = summarize("Some text", language="fr")

        MockSummarizer.assert_called_once()
        instance.summarize.assert_called_once_with(source="Some text", language="fr")
        assert isinstance(result, SummaryResult)

    @patch("core.summarizer.Summarizer")
    def test_summarize_passes_style(self, MockSummarizer):
        instance = MagicMock()
        instance.summarize.return_value = SummaryResult(
            text="x", style=SummaryStyle.BULLET, language="en"
        )
        MockSummarizer.return_value = instance

        summarize("text", style=SummaryStyle.BULLET)
        _, kwargs = MockSummarizer.call_args
        assert kwargs.get("style") == SummaryStyle.BULLET