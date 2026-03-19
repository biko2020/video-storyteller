"""
tests/test_translator.py
─────────────────────────────────────────────────────────────
Unit and integration tests for core/translator.py

Test groups:
  - Language registry helpers
  - TranslationTone enum
  - TranslationResult / BatchTranslationResult dataclasses
  - Translator initialisation
  - Single-text translation
  - Same-language short-circuit
  - Batch translation
  - Batch fallback (per-item)
  - Language auto-detection
  - Chunking logic
  - SummaryResult integration
  - Module-level convenience functions
─────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import textwrap
from unittest.mock import MagicMock, call, patch

import pytest

from core.translator import (
    BatchTranslationResult,
    Translator,
    TranslationResult,
    TranslationTone,
    SUPPORTED_LANGUAGES,
    language_name,
    translate,
    translate_batch,
    validate_language_code,
)


# ─────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────

ENGLISH_TEXT = textwrap.dedent("""\
    Once upon a time, a young blacksmith named Aiden forged a legendary sword.
    He used it to defeat a cursed dragon that terrorised his village.
    In the end, he learned that the dragon was a prisoner, not a monster.
""")

FRENCH_TEXT = (
    "Il était une fois un jeune forgeron nommé Aiden qui forgea une épée légendaire."
)


@pytest.fixture
def mock_client():
    client = MagicMock()
    client.generate.return_value = FRENCH_TEXT
    client.generate_json.return_value = [
        "Il était une fois…",
        "Le dragon fut vaincu.",
    ]
    return client


@pytest.fixture
def translator(mock_client):
    return Translator(client=mock_client, target_language="fr")


# ─────────────────────────────────────────────
# Language registry helpers
# ─────────────────────────────────────────────

class TestLanguageRegistry:
    def test_supported_languages_not_empty(self):
        assert len(SUPPORTED_LANGUAGES) > 50

    def test_common_codes_present(self):
        for code in ("en", "fr", "ar", "de", "zh", "es", "pt", "ja"):
            assert code in SUPPORTED_LANGUAGES

    def test_language_name_known_code(self):
        assert language_name("fr") == "French"
        assert language_name("ar") == "Arabic"
        assert language_name("en") == "English"

    def test_language_name_unknown_returns_code(self):
        assert language_name("xx") == "xx"

    def test_validate_normalises_to_lowercase(self):
        assert validate_language_code("FR") == "fr"
        assert validate_language_code("EN") == "en"

    def test_validate_unknown_raises(self):
        with pytest.raises(ValueError, match="Unsupported language code"):
            validate_language_code("xx")

    def test_validate_whitespace_stripped(self):
        assert validate_language_code("  fr  ") == "fr"


# ─────────────────────────────────────────────
# TranslationTone
# ─────────────────────────────────────────────

class TestTranslationTone:
    def test_values(self):
        assert TranslationTone.LITERARY.value  == "literary"
        assert TranslationTone.NEUTRAL.value   == "neutral"
        assert TranslationTone.CINEMATIC.value == "cinematic"

    def test_from_string(self):
        assert TranslationTone("cinematic") is TranslationTone.CINEMATIC

    def test_invalid_raises(self):
        with pytest.raises(ValueError):
            TranslationTone("poetic")


# ─────────────────────────────────────────────
# TranslationResult
# ─────────────────────────────────────────────

class TestTranslationResult:
    def test_word_count_computed(self):
        r = TranslationResult(
            text="Bonjour le monde",
            source_language="en",
            target_language="fr",
            tone=TranslationTone.NEUTRAL,
        )
        assert r.word_count == 3

    def test_defaults(self):
        r = TranslationResult(
            text="text",
            source_language="en",
            target_language="fr",
            tone=TranslationTone.CINEMATIC,
        )
        assert r.original_text == ""
        assert r.chunk_count   == 1

    def test_repr_contains_languages(self):
        r = TranslationResult(
            text="text",
            source_language="en",
            target_language="fr",
            tone=TranslationTone.CINEMATIC,
        )
        assert "en" in repr(r)
        assert "fr" in repr(r)


# ─────────────────────────────────────────────
# BatchTranslationResult
# ─────────────────────────────────────────────

class TestBatchTranslationResult:
    def test_len(self):
        b = BatchTranslationResult(
            translations=["a", "b", "c"],
            source_language="en",
            target_language="fr",
            tone=TranslationTone.CINEMATIC,
        )
        assert len(b) == 3

    def test_failed_indices_default_empty(self):
        b = BatchTranslationResult(
            translations=["a"],
            source_language="en",
            target_language="fr",
            tone=TranslationTone.NEUTRAL,
        )
        assert b.failed_indices == []

    def test_repr_contains_count(self):
        b = BatchTranslationResult(
            translations=["x", "y"],
            source_language="en",
            target_language="de",
            tone=TranslationTone.LITERARY,
        )
        assert "2" in repr(b)


# ─────────────────────────────────────────────
# Translator — initialisation
# ─────────────────────────────────────────────

class TestTranslatorInit:
    def test_default_target_language(self, mock_client):
        t = Translator(client=mock_client)
        assert t.target_language in SUPPORTED_LANGUAGES

    def test_custom_target_language(self, mock_client):
        t = Translator(client=mock_client, target_language="de")
        assert t.target_language == "de"

    def test_invalid_target_language_raises(self, mock_client):
        with pytest.raises(ValueError):
            Translator(client=mock_client, target_language="xx")

    def test_tone_stored(self, mock_client):
        t = Translator(client=mock_client, tone=TranslationTone.LITERARY)
        assert t.tone == TranslationTone.LITERARY

    @patch("core.translator.get_client")
    def test_auto_creates_client(self, mock_get_client):
        mock_get_client.return_value = MagicMock()
        Translator(target_language="fr")
        mock_get_client.assert_called_once()


# ─────────────────────────────────────────────
# Single-text translation
# ─────────────────────────────────────────────

class TestSingleTranslation:
    def test_returns_translation_result(self, translator, mock_client):
        mock_client.generate.return_value = "fr"   # detect_language
        mock_client.generate.side_effect  = None
        mock_client.generate.return_value = FRENCH_TEXT
        result = translator.translate(ENGLISH_TEXT, source="en")
        assert isinstance(result, TranslationResult)

    def test_translated_text_not_empty(self, translator, mock_client):
        mock_client.generate.return_value = FRENCH_TEXT
        result = translator.translate(ENGLISH_TEXT, source="en")
        assert len(result.text) > 0

    def test_source_language_stored(self, translator, mock_client):
        mock_client.generate.return_value = FRENCH_TEXT
        result = translator.translate(ENGLISH_TEXT, source="en")
        assert result.source_language == "en"

    def test_target_language_stored(self, translator, mock_client):
        mock_client.generate.return_value = FRENCH_TEXT
        result = translator.translate(ENGLISH_TEXT, source="en")
        assert result.target_language == "fr"

    def test_original_text_preserved(self, translator, mock_client):
        mock_client.generate.return_value = FRENCH_TEXT
        result = translator.translate(ENGLISH_TEXT, source="en")
        assert result.original_text == ENGLISH_TEXT

    def test_empty_text_raises(self, translator):
        with pytest.raises(ValueError, match="empty"):
            translator.translate("")

    def test_whitespace_only_raises(self, translator):
        with pytest.raises(ValueError, match="empty"):
            translator.translate("   ")

    def test_generate_called(self, translator, mock_client):
        mock_client.generate.return_value = FRENCH_TEXT
        translator.translate(ENGLISH_TEXT, source="en")
        mock_client.generate.assert_called()


# ─────────────────────────────────────────────
# Same-language short-circuit
# ─────────────────────────────────────────────

class TestSameLanguageShortCircuit:
    def test_no_api_call_when_same_language(self, mock_client):
        t = Translator(client=mock_client, target_language="en")
        result = t.translate(ENGLISH_TEXT, source="en")
        mock_client.generate.assert_not_called()

    def test_original_text_returned(self, mock_client):
        t = Translator(client=mock_client, target_language="en")
        result = t.translate(ENGLISH_TEXT, source="en")
        assert result.text == ENGLISH_TEXT

    def test_chunk_count_zero(self, mock_client):
        t = Translator(client=mock_client, target_language="fr")
        result = t.translate(ENGLISH_TEXT, source="fr", target="fr")
        assert result.chunk_count == 0


# ─────────────────────────────────────────────
# Batch translation
# ─────────────────────────────────────────────

class TestBatchTranslation:
    SCENES = ["Scene one narration.", "Scene two narration.", "Scene three narration."]

    def test_returns_batch_result(self, translator, mock_client):
        mock_client.generate_json.return_value = [
            "Narration scène un.", "Narration scène deux.", "Narration scène trois."
        ]
        result = translator.translate_batch(self.SCENES, source="en")
        assert isinstance(result, BatchTranslationResult)

    def test_correct_number_of_translations(self, translator, mock_client):
        mock_client.generate_json.return_value = ["un.", "deux.", "trois."]
        result = translator.translate_batch(self.SCENES, source="en")
        assert len(result.translations) == len(self.SCENES)

    def test_source_and_target_stored(self, translator, mock_client):
        mock_client.generate_json.return_value = ["a", "b", "c"]
        result = translator.translate_batch(self.SCENES, source="en")
        assert result.source_language == "en"
        assert result.target_language == "fr"

    def test_empty_list_raises(self, translator):
        with pytest.raises(ValueError, match="empty"):
            translator.translate_batch([])

    def test_same_language_returns_originals(self, mock_client):
        t = Translator(client=mock_client, target_language="en")
        result = t.translate_batch(self.SCENES, source="en")
        assert result.translations == self.SCENES
        mock_client.generate_json.assert_not_called()

    def test_generate_json_called_once(self, translator, mock_client):
        mock_client.generate_json.return_value = ["a", "b", "c"]
        translator.translate_batch(self.SCENES, source="en")
        mock_client.generate_json.assert_called_once()


# ─────────────────────────────────────────────
# Batch translation — per-item fallback
# ─────────────────────────────────────────────

class TestBatchFallback:
    SCENES = ["Scene one.", "Scene two."]

    def test_fallback_on_json_error(self, mock_client):
        mock_client.generate_json.side_effect = ValueError("Bad JSON")
        mock_client.generate.return_value = "Translated."
        t = Translator(client=mock_client, target_language="fr")
        result = t.translate_batch(self.SCENES, source="en")
        assert len(result.translations) == 2

    def test_fallback_preserves_original_on_item_failure(self, mock_client):
        mock_client.generate_json.side_effect = ValueError("Bad JSON")
        mock_client.generate.side_effect = [
            "Scène un traduite.",
            RuntimeError("API error"),
        ]
        t = Translator(client=mock_client, target_language="fr")
        result = t.translate_batch(self.SCENES, source="en")
        assert result.translations[0] == "Scène un traduite."
        assert result.translations[1] == "Scene two."   # Original preserved
        assert 1 in result.failed_indices

    def test_fallback_on_wrong_count(self, mock_client):
        mock_client.generate_json.return_value = ["only one item"]  # Wrong count
        mock_client.generate.return_value = "Fallback translation."
        t = Translator(client=mock_client, target_language="fr")
        result = t.translate_batch(self.SCENES, source="en")
        assert len(result.translations) == len(self.SCENES)


# ─────────────────────────────────────────────
# Language detection
# ─────────────────────────────────────────────

class TestLanguageDetection:
    def test_returns_valid_code(self, translator, mock_client):
        mock_client.generate.return_value = "en"
        code = translator.detect_language(ENGLISH_TEXT)
        assert code == "en"

    def test_normalises_to_lowercase(self, translator, mock_client):
        mock_client.generate.return_value = "FR"
        code = translator.detect_language(FRENCH_TEXT)
        assert code == "fr"

    def test_unknown_code_falls_back(self, translator, mock_client):
        mock_client.generate.return_value = "xx"
        code = translator.detect_language("Unrecognised language.")
        assert code in SUPPORTED_LANGUAGES     # Must be a valid code

    def test_api_error_falls_back(self, translator, mock_client):
        mock_client.generate.side_effect = RuntimeError("API error")
        code = translator.detect_language("Some text.")
        assert code in SUPPORTED_LANGUAGES

    def test_only_uses_first_500_chars(self, translator, mock_client):
        mock_client.generate.return_value = "en"
        long_text = "A" * 5000
        translator.detect_language(long_text)
        call_args = mock_client.generate.call_args[0][0]
        # The snippet embedded in the prompt should not exceed 500 chars
        assert long_text[:500] in call_args
        assert long_text[501:] not in call_args


# ─────────────────────────────────────────────
# Chunking
# ─────────────────────────────────────────────

class TestTranslatorChunking:
    def test_short_text_single_chunk(self, translator):
        chunks = translator._split_into_chunks(ENGLISH_TEXT)
        assert len(chunks) == 1

    def test_long_text_multiple_chunks(self, translator):
        long_text = (ENGLISH_TEXT + "\n\n") * 200
        chunks = translator._split_into_chunks(long_text)
        assert len(chunks) > 1

    def test_chunks_reassemble_correctly(self, translator):
        long_text = (ENGLISH_TEXT + "\n\n") * 200
        chunks   = translator._split_into_chunks(long_text)
        combined = "\n\n".join(chunks)
        for para in long_text.split("\n\n"):
            if para.strip():
                assert para.strip() in combined

    def test_chunked_translation_concatenated(self, mock_client):
        mock_client.generate.return_value = "Traduit."
        t = Translator(client=mock_client, target_language="fr", max_chunk_tokens=20)
        long_text = (ENGLISH_TEXT + "\n\n") * 10
        result = t.translate(long_text, source="en")
        assert result.chunk_count > 1
        assert "Traduit." in result.text


# ─────────────────────────────────────────────
# Prompt builders
# ─────────────────────────────────────────────

class TestPromptBuilders:
    def test_translation_prompt_contains_languages(self, translator):
        prompt = translator._build_translation_prompt(
            "Hello", "en", "fr", TranslationTone.CINEMATIC
        )
        assert "English" in prompt
        assert "French"  in prompt

    def test_translation_prompt_contains_text(self, translator):
        prompt = translator._build_translation_prompt(
            "Unique XYZ text.", "en", "fr", TranslationTone.NEUTRAL
        )
        assert "Unique XYZ text." in prompt

    def test_batch_prompt_contains_item_count(self, translator):
        items  = ["Item one.", "Item two.", "Item three."]
        prompt = translator._build_batch_prompt(items, "en", "fr", TranslationTone.CINEMATIC)
        assert "3" in prompt

    def test_batch_prompt_contains_all_items(self, translator):
        items  = ["Alpha.", "Beta.", "Gamma."]
        prompt = translator._build_batch_prompt(items, "en", "fr", TranslationTone.CINEMATIC)
        for item in items:
            assert item in prompt

    @pytest.mark.parametrize("tone,keyword", [
        (TranslationTone.LITERARY,  "literary"),
        (TranslationTone.NEUTRAL,   "natural"),
        (TranslationTone.CINEMATIC, "voiceover"),
    ])
    def test_tone_instruction_keywords(self, tone, keyword):
        instruction = Translator._tone_instruction(tone)
        assert keyword in instruction.lower()


# ─────────────────────────────────────────────
# SummaryResult integration
# ─────────────────────────────────────────────

class TestSummaryResultIntegration:
    def test_translate_summary_result(self, translator, mock_client):
        mock_client.generate.return_value = FRENCH_TEXT

        summary_mock = MagicMock()
        summary_mock.text     = ENGLISH_TEXT
        summary_mock.language = "en"

        result = translator.translate_summary_result(summary_mock, target="fr")
        assert isinstance(result, TranslationResult)

    def test_source_language_from_summary(self, translator, mock_client):
        mock_client.generate.return_value = FRENCH_TEXT

        summary_mock = MagicMock()
        summary_mock.text     = ENGLISH_TEXT
        summary_mock.language = "en"

        result = translator.translate_summary_result(summary_mock)
        assert result.source_language == "en"

    def test_missing_language_attr_handled(self, translator, mock_client):
        mock_client.generate.return_value = "en"  # detect_language fallback

        summary_mock      = MagicMock(spec=[])     # No .language attribute
        summary_mock.text = ENGLISH_TEXT

        # Should not raise — falls back to auto-detection
        result = translator.translate_summary_result(summary_mock)
        assert isinstance(result, TranslationResult)


# ─────────────────────────────────────────────
# Module-level convenience functions
# ─────────────────────────────────────────────

class TestConvenienceFunctions:
    @patch("core.translator.Translator")
    def test_translate_creates_translator(self, MockTranslator):
        instance = MagicMock()
        instance.translate.return_value = TranslationResult(
            text="Bonjour", source_language="en",
            target_language="fr", tone=TranslationTone.CINEMATIC,
        )
        MockTranslator.return_value = instance

        result = translate("Hello", target="fr")

        MockTranslator.assert_called_once()
        instance.translate.assert_called_once()
        assert isinstance(result, TranslationResult)

    @patch("core.translator.Translator")
    def test_translate_batch_creates_translator(self, MockTranslator):
        instance = MagicMock()
        instance.translate_batch.return_value = BatchTranslationResult(
            translations=["a", "b"],
            source_language="en",
            target_language="fr",
            tone=TranslationTone.CINEMATIC,
        )
        MockTranslator.return_value = instance

        result = translate_batch(["Hello", "World"], target="fr")

        MockTranslator.assert_called_once()
        instance.translate_batch.assert_called_once()
        assert isinstance(result, BatchTranslationResult)

    @patch("core.translator.Translator")
    def test_translate_passes_tone(self, MockTranslator):
        instance = MagicMock()
        instance.translate.return_value = MagicMock()
        MockTranslator.return_value = instance

        translate("Hello", target="fr", tone=TranslationTone.LITERARY)
        _, kwargs = MockTranslator.call_args
        assert kwargs.get("tone") == TranslationTone.LITERARY