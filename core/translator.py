"""
core/translator.py
─────────────────────────────────────────────────────────────
Handles all translation tasks in the pipeline using Gemini AI.

Features:
  - Single-text translation
  - Batch translation          (list of strings in one call)
  - Tone-preserving mode       (literary / neutral / cinematic)
  - Language auto-detection
  - Chunked translation        (for texts exceeding token limits)
  - SummaryResult integration  (translate directly from summarizer output)
  - Language code validation   (ISO 639-1)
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
    """Return value as-is unless it is a ${...} placeholder, in which case use fallback."""
    if isinstance(value, str) and not value.startswith("${"):
        return value
    return fallback


_SETTINGS  = _load_settings()
_TRANS_CFG = _SETTINGS.get("translator", {})

DEFAULT_TARGET_LANGUAGE   = _resolve(_TRANS_CFG.get("target_language"),  "fr")
DEFAULT_FALLBACK_LANGUAGE = _resolve(_TRANS_CFG.get("fallback_language"), "en")

# Rough characters-per-token estimate for chunking heuristic
_CHARS_PER_TOKEN = 4
_MAX_CHUNK_TOKENS = 6000  # Leave headroom for output


# ─────────────────────────────────────────────
# Language registry (ISO 639-1)
# ─────────────────────────────────────────────

SUPPORTED_LANGUAGES: dict[str, str] = {
    "af": "Afrikaans",    "ar": "Arabic",       "bg": "Bulgarian",
    "bn": "Bengali",      "cs": "Czech",        "da": "Danish",
    "de": "German",       "el": "Greek",        "en": "English",
    "es": "Spanish",      "et": "Estonian",     "fa": "Persian",
    "fi": "Finnish",      "fr": "French",       "gu": "Gujarati",
    "he": "Hebrew",       "hi": "Hindi",        "hr": "Croatian",
    "hu": "Hungarian",    "hy": "Armenian",     "id": "Indonesian",
    "it": "Italian",      "ja": "Japanese",     "ka": "Georgian",
    "kn": "Kannada",      "ko": "Korean",       "lt": "Lithuanian",
    "lv": "Latvian",      "mk": "Macedonian",   "ml": "Malayalam",
    "mr": "Marathi",      "ms": "Malay",        "mt": "Maltese",
    "nl": "Dutch",        "no": "Norwegian",    "pl": "Polish",
    "pt": "Portuguese",   "ro": "Romanian",     "ru": "Russian",
    "sk": "Slovak",       "sl": "Slovenian",    "sq": "Albanian",
    "sr": "Serbian",      "sv": "Swedish",      "sw": "Swahili",
    "ta": "Tamil",        "te": "Telugu",       "th": "Thai",
    "tl": "Filipino",     "tr": "Turkish",      "uk": "Ukrainian",
    "ur": "Urdu",         "vi": "Vietnamese",   "zh": "Chinese",
}


def language_name(code: str) -> str:
    """Return the full language name for an ISO 639-1 code."""
    return SUPPORTED_LANGUAGES.get(code.lower(), code)


def validate_language_code(code: str) -> str:
    """
    Validate and normalise an ISO 639-1 language code.

    Returns
    -------
    str : Lower-cased, validated language code.

    Raises
    ------
    ValueError : If the code is not in the supported language registry.
    """
    normalised = code.strip().lower()
    if normalised not in SUPPORTED_LANGUAGES:
        raise ValueError(
            f"Unsupported language code: '{code}'. "
            f"Supported codes: {', '.join(sorted(SUPPORTED_LANGUAGES))}."
        )
    return normalised


# ─────────────────────────────────────────────
# Public types
# ─────────────────────────────────────────────

class TranslationTone(str, Enum):
    """
    Governs how the model preserves (or adapts) stylistic tone.

    LITERARY   — Preserves poetic, archaic, or literary voice (novels, poetry).
    NEUTRAL    — Clean, natural translation without stylistic bias.
    CINEMATIC  — Adapts the text for spoken delivery in video narration.
    """
    LITERARY  = "literary"
    NEUTRAL   = "neutral"
    CINEMATIC = "cinematic"


@dataclass
class TranslationResult:
    """
    Container for a completed translation.

    Attributes
    ----------
    text            : The translated text.
    source_language : Detected or declared source language code.
    target_language : Target language code.
    tone            : TranslationTone used.
    word_count      : Word count of the translated text.
    chunk_count     : Number of chunks processed (1 = single-pass).
    original_text   : The original text before translation.
    """
    text:            str
    source_language: str
    target_language: str
    tone:            TranslationTone
    original_text:   str             = ""
    word_count:      int             = 0
    chunk_count:     int             = 1

    def __post_init__(self) -> None:
        self.word_count = len(self.text.split())

    def __repr__(self) -> str:
        return (
            f"<TranslationResult {self.source_language!r}→{self.target_language!r} "
            f"tone={self.tone.value!r} words={self.word_count} "
            f"chunks={self.chunk_count}>"
        )


@dataclass
class BatchTranslationResult:
    """
    Container for a batch translation of multiple strings.

    Attributes
    ----------
    translations    : List of translated strings (same order as input).
    source_language : Source language code.
    target_language : Target language code.
    tone            : TranslationTone used.
    failed_indices  : Indices of items that failed and were left untranslated.
    """
    translations:    list[str]
    source_language: str
    target_language: str
    tone:            TranslationTone
    failed_indices:  list[int]       = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.translations)

    def __repr__(self) -> str:
        return (
            f"<BatchTranslationResult {self.source_language!r}→{self.target_language!r} "
            f"count={len(self)} failed={len(self.failed_indices)}>"
        )


# ─────────────────────────────────────────────
# Translator
# ─────────────────────────────────────────────

class Translator:
    """
    Translate text using Google Gemini with tone and style preservation.

    Usage
    -----
    >>> translator = Translator()
    >>> result = translator.translate("Once upon a time…", target="fr")
    >>> batch  = translator.translate_batch(["Scene 1", "Scene 2"], target="ar")
    >>> lang   = translator.detect_language("Il était une fois…")
    """

    def __init__(
        self,
        client:          GeminiClient | None = None,
        target_language: str                 = DEFAULT_TARGET_LANGUAGE,
        tone:            TranslationTone     = TranslationTone.CINEMATIC,
        max_chunk_tokens: int                = _MAX_CHUNK_TOKENS,
    ) -> None:
        """
        Parameters
        ----------
        client          : GeminiClient instance. Created automatically if None.
        target_language : Default target language (ISO 639-1 code).
        tone            : TranslationTone applied to all translations.
        max_chunk_tokens: Max tokens per chunk for long-text splitting.
        """
        self._client          = client or get_client(
            model=GeminiModel.FLASH, max_tokens=4096
        )
        self.target_language  = validate_language_code(target_language)
        self.tone             = tone
        self._max_chunk_chars = max_chunk_tokens * _CHARS_PER_TOKEN

        logger.info(
            "Translator ready — target: %s (%s) | tone: %s",
            self.target_language,
            language_name(self.target_language),
            self.tone.value,
        )

    # ─────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────

    def translate(
        self,
        text:            str,
        target:          str | None          = None,
        source:          str | None          = None,
        tone:            TranslationTone | None = None,
    ) -> TranslationResult:
        """
        Translate a single text string.

        Parameters
        ----------
        text   : The text to translate.
        target : Target language code (overrides instance default).
        source : Source language code. Auto-detected if None.
        tone   : TranslationTone (overrides instance default).

        Returns
        -------
        TranslationResult
        """
        if not text or not text.strip():
            raise ValueError("Cannot translate an empty string.")

        target_lang = validate_language_code(target or self.target_language)
        active_tone = tone or self.tone

        # Auto-detect source language if not provided
        source_lang = (
            validate_language_code(source) if source
            else self.detect_language(text)
        )

        # Skip translation if source == target
        if source_lang == target_lang:
            logger.info("Source and target languages are identical (%s). Skipping.", source_lang)
            return TranslationResult(
                text=text,
                source_language=source_lang,
                target_language=target_lang,
                tone=active_tone,
                original_text=text,
                chunk_count=0,
            )

        chunks = self._split_into_chunks(text)
        logger.info(
            "Translating %d chunk(s): %s → %s [%s]",
            len(chunks), source_lang, target_lang, active_tone.value,
        )

        if len(chunks) == 1:
            translated, chunk_count = self._translate_chunk(
                chunks[0], source_lang, target_lang, active_tone
            ), 1
        else:
            translated, chunk_count = self._translate_chunked(
                chunks, source_lang, target_lang, active_tone
            )

        result = TranslationResult(
            text=translated,
            source_language=source_lang,
            target_language=target_lang,
            tone=active_tone,
            original_text=text,
            chunk_count=chunk_count,
        )
        logger.info("Translation complete — %s", result)
        return result

    def translate_batch(
        self,
        texts:  list[str],
        target: str | None             = None,
        source: str | None             = None,
        tone:   TranslationTone | None = None,
    ) -> BatchTranslationResult:
        """
        Translate a list of strings in a single Gemini call (efficient for scenes).

        All items are sent together as a numbered JSON array so the model
        translates them with consistent terminology and style.

        Parameters
        ----------
        texts  : List of strings to translate (e.g. scene narrations).
        target : Target language code.
        source : Source language code. Auto-detected if None.
        tone   : TranslationTone override.

        Returns
        -------
        BatchTranslationResult
        """
        if not texts:
            raise ValueError("texts list must not be empty.")

        target_lang = validate_language_code(target or self.target_language)
        active_tone = tone or self.tone
        source_lang = (
            validate_language_code(source) if source
            else self.detect_language(texts[0])
        )

        if source_lang == target_lang:
            logger.info("Batch: source == target (%s). Returning originals.", source_lang)
            return BatchTranslationResult(
                translations=list(texts),
                source_language=source_lang,
                target_language=target_lang,
                tone=active_tone,
            )

        logger.info(
            "Batch translating %d items: %s → %s [%s]",
            len(texts), source_lang, target_lang, active_tone.value,
        )

        prompt = self._build_batch_prompt(texts, source_lang, target_lang, active_tone)
        failed_indices: list[int] = []

        try:
            result: list[str] = self._client.generate_json(prompt)

            if not isinstance(result, list) or len(result) != len(texts):
                raise ValueError(
                    f"Expected {len(texts)} items, got {len(result) if isinstance(result, list) else type(result)}."
                )
            translations = [str(t) for t in result]

        except (ValueError, TypeError) as exc:
            logger.warning(
                "Batch translation failed (%s). Falling back to per-item translation.", exc
            )
            translations = []
            for i, text in enumerate(texts):
                try:
                    res = self.translate(text, target=target_lang, source=source_lang, tone=active_tone)
                    translations.append(res.text)
                except Exception as item_exc:
                    logger.error("Item %d translation failed: %s", i, item_exc)
                    translations.append(text)   # Keep original on failure
                    failed_indices.append(i)

        batch_result = BatchTranslationResult(
            translations=translations,
            source_language=source_lang,
            target_language=target_lang,
            tone=active_tone,
            failed_indices=failed_indices,
        )
        logger.info("Batch translation complete — %s", batch_result)
        return batch_result

    def detect_language(self, text: str) -> str:
        """
        Detect the language of a text string using Gemini.

        Returns
        -------
        str : ISO 639-1 language code (e.g. "en", "fr", "ar").
              Falls back to DEFAULT_FALLBACK_LANGUAGE on failure.
        """
        snippet = text[:500].strip()    # Use first 500 chars for speed
        prompt  = (
            "Detect the language of the following text.\n"
            "Respond with ONLY the ISO 639-1 two-letter language code "
            "(e.g. 'en', 'fr', 'ar', 'de'). No explanation.\n\n"
            f"Text:\n{snippet}"
        )
        try:
            code = self._client.generate(prompt, temperature=0.0).strip().lower()
            code = re.sub(r"[^a-z]", "", code)[:2]
            if code in SUPPORTED_LANGUAGES:
                logger.debug("Detected language: %s (%s)", code, language_name(code))
                return code
            logger.warning("Unrecognised language code '%s'. Using fallback.", code)
        except Exception as exc:
            logger.warning("Language detection failed: %s", exc)

        return DEFAULT_FALLBACK_LANGUAGE

    def translate_summary_result(
        self,
        summary_result: Any,            # core.summarizer.SummaryResult
        target:         str | None = None,
        tone:           TranslationTone | None = None,
    ) -> "TranslationResult":
        """
        Convenience method: translate the `.text` field of a SummaryResult
        directly, passing through mood and language metadata.

        Parameters
        ----------
        summary_result : A SummaryResult from core.summarizer.
        target         : Target language override.
        tone           : TranslationTone override.

        Returns
        -------
        TranslationResult
        """
        source_lang = getattr(summary_result, "language", None)
        return self.translate(
            text=summary_result.text,
            target=target,
            source=source_lang,
            tone=tone,
        )

    # ─────────────────────────────────────────
    # Prompt builders
    # ─────────────────────────────────────────

    def _build_translation_prompt(
        self,
        text:        str,
        source_lang: str,
        target_lang: str,
        tone:        TranslationTone,
    ) -> str:
        tone_instruction = self._tone_instruction(tone)
        return f"""You are a professional literary translator.

Translate the following text from {language_name(source_lang)} to {language_name(target_lang)}.

Translation guidelines:
- {tone_instruction}
- Maintain the original meaning, intent, and emotional weight.
- Do NOT add, omit, or explain any content.
- Return ONLY the translated text — no preamble, no comments.

Text to translate:
{text}"""

    def _build_batch_prompt(
        self,
        texts:       list[str],
        source_lang: str,
        target_lang: str,
        tone:        TranslationTone,
    ) -> str:
        tone_instruction = self._tone_instruction(tone)
        numbered = "\n".join(f"{i+1}. {t}" for i, t in enumerate(texts))
        return f"""You are a professional literary translator.

Translate the following {len(texts)} texts from {language_name(source_lang)} \
to {language_name(target_lang)}.

Translation guidelines:
- {tone_instruction}
- Maintain consistent terminology and character names across all items.
- Preserve the original meaning, intent, and emotional weight of each item.
- Do NOT add, omit, or explain any content.

Return ONLY a JSON array of {len(texts)} translated strings, in the same order.
No markdown, no explanation — just the JSON array.

Texts:
{numbered}"""

    @staticmethod
    def _tone_instruction(tone: TranslationTone) -> str:
        instructions = {
            TranslationTone.LITERARY:  (
                "Preserve the literary voice, stylistic nuances, archaic expressions, "
                "and poetic rhythm of the original text."
            ),
            TranslationTone.NEUTRAL:   (
                "Use clear, natural, contemporary language without stylistic embellishment."
            ),
            TranslationTone.CINEMATIC: (
                "Adapt the text for spoken video narration: use vivid, emotive language, "
                "short punchy sentences, and a rhythm suited to voiceover delivery."
            ),
        }
        return instructions[tone]

    # ─────────────────────────────────────────
    # Chunking & internal translation
    # ─────────────────────────────────────────

    def _translate_chunk(
        self,
        text:        str,
        source_lang: str,
        target_lang: str,
        tone:        TranslationTone,
    ) -> str:
        """Translate a single chunk of text."""
        prompt = self._build_translation_prompt(text, source_lang, target_lang, tone)
        return self._client.generate(prompt)

    def _translate_chunked(
        self,
        chunks:      list[str],
        source_lang: str,
        target_lang: str,
        tone:        TranslationTone,
    ) -> tuple[str, int]:
        """
        Translate each chunk independently then concatenate the results.

        Returns
        -------
        tuple[str, int] : (translated_text, chunk_count)
        """
        translated_chunks: list[str] = []
        for i, chunk in enumerate(chunks, start=1):
            logger.debug("Translating chunk %d/%d…", i, len(chunks))
            translated = self._translate_chunk(chunk, source_lang, target_lang, tone)
            translated_chunks.append(translated)

        return "\n\n".join(translated_chunks), len(chunks)

    def _split_into_chunks(self, text: str) -> list[str]:
        """
        Split text on paragraph boundaries into chunks
        that fit within the token budget.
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

        logger.debug(
            "Text split into %d chunk(s) (max %d chars each).",
            len(chunks), self._max_chunk_chars,
        )
        return chunks


# ─────────────────────────────────────────────
# Module-level convenience functions
# ─────────────────────────────────────────────

def translate(
    text:   str,
    target: str                = DEFAULT_TARGET_LANGUAGE,
    source: str | None         = None,
    tone:   TranslationTone    = TranslationTone.CINEMATIC,
    client: GeminiClient | None = None,
) -> TranslationResult:
    """
    One-liner convenience wrapper around Translator.

    Usage
    -----
    >>> from core.translator import translate, TranslationTone
    >>> result = translate("Once upon a time…", target="fr")
    >>> result = translate(text, target="ar", tone=TranslationTone.LITERARY)
    """
    t = Translator(client=client, target_language=target, tone=tone)
    return t.translate(text=text, source=source)


def translate_batch(
    texts:  list[str],
    target: str                = DEFAULT_TARGET_LANGUAGE,
    source: str | None         = None,
    tone:   TranslationTone    = TranslationTone.CINEMATIC,
    client: GeminiClient | None = None,
) -> BatchTranslationResult:
    """
    One-liner batch translation convenience wrapper.

    Usage
    -----
    >>> from core.translator import translate_batch
    >>> result = translate_batch(["Scene 1 text", "Scene 2 text"], target="fr")
    >>> print(result.translations)
    """
    t = Translator(client=client, target_language=target, tone=tone)
    return t.translate_batch(texts=texts, source=source)