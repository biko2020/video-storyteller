"""
agents/audio_agent.py
─────────────────────────────────────────────────────────────
Converts scene narration text into voiceover audio files.

Supported providers:
  - ElevenLabs  (recommended — multilingual v2)
  - Google TTS  (WaveNet)
  - OpenAI TTS  (tts-1-hd)
─────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)


class AudioAgent:
    """Synthesises voiceover audio for each scene narration."""

    def __init__(self) -> None:
        settings = self._load_settings()
        cfg = settings.get("audio", {})

        def _r(v: Any, fallback: str) -> str:
            return v if isinstance(v, str) and not v.startswith("${") else fallback

        self.provider     = _r(os.getenv("TTS_PROVIDER"), cfg.get("provider", "elevenlabs"))
        self.output_dir   = Path(_r(os.getenv("ASSETS_AUDIO_DIR"), cfg.get("output_dir", "assets/audio")))
        self.audio_format = cfg.get("format", "mp3")
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Provider-specific config
        prov_cfg = cfg.get("providers", {})
        el_cfg   = prov_cfg.get("elevenlabs", {})
        self._el_voice_id  = os.getenv("ELEVENLABS_VOICE_ID") or el_cfg.get("voice_id", "")
        self._el_model_id  = el_cfg.get("model_id", "eleven_multilingual_v2")
        self._el_stability = float(el_cfg.get("stability", 0.5))
        self._el_similarity= float(el_cfg.get("similarity_boost", 0.8))

        goog_cfg = prov_cfg.get("google", {})
        self._goog_lang  = goog_cfg.get("language_code", "fr-FR")
        self._goog_voice = goog_cfg.get("voice_name", "fr-FR-Wavenet-D")
        self._goog_rate  = float(goog_cfg.get("speaking_rate", 0.95))

        oai_cfg = prov_cfg.get("openai", {})
        self._oai_model = oai_cfg.get("model", "tts-1-hd")
        self._oai_voice = oai_cfg.get("voice", "onyx")

        logger.info("AudioAgent ready — provider: %s", self.provider)

    # ── Public API ────────────────────────────────────────────

    def synthesise(self, scene: dict) -> Path:
        """
        Convert scene narration to audio. Returns the saved file path.

        Raises
        ------
        ValueError : If narration text is empty.
        """
        narration = scene.get("narration", "").strip()
        if not narration:
            raise ValueError(
                f"Scene {scene.get('scene_id')} has empty narration. Cannot synthesise audio."
            )

        audio_bytes = self._call_provider(scene)
        out_path = self.output_dir / f"scene_{scene['scene_id']:03d}.{self.audio_format}"
        out_path.write_bytes(audio_bytes)
        logger.info("Audio saved: %s", out_path)
        return out_path

    def synthesise_all(self, scenes: list[dict]) -> list[Path]:
        """Synthesise audio for all scenes. Returns list of file paths."""
        return [self.synthesise(scene) for scene in scenes]

    # ── Provider routing ──────────────────────────────────────

    def _call_provider(self, scene: dict) -> bytes:
        routing = {
            "elevenlabs": self._call_elevenlabs,
            "google":     self._call_google_tts,
            "openai":     self._call_openai_tts,
        }
        handler = routing.get(self.provider)
        if not handler:
            raise ValueError(f"Unknown TTS provider: '{self.provider}'")
        return handler(scene)

    def _call_elevenlabs(self, scene: dict) -> bytes:
        from elevenlabs import ElevenLabs
        api_key = os.getenv("ELEVENLABS_API_KEY")
        if not api_key:
            raise EnvironmentError("ELEVENLABS_API_KEY not set.")
        client   = ElevenLabs(api_key=api_key)
        audio_gen = client.text_to_speech.convert(
            voice_id   = self._el_voice_id,
            model_id   = self._el_model_id,
            text       = scene["narration"],
            voice_settings = {
                "stability":        self._el_stability,
                "similarity_boost": self._el_similarity,
            },
        )
        return b"".join(audio_gen)

    def _call_google_tts(self, scene: dict) -> bytes:
        from google.cloud import texttospeech
        client  = texttospeech.TextToSpeechClient()
        synthesis_input = texttospeech.SynthesisInput(text=scene["narration"])
        voice   = texttospeech.VoiceSelectionParams(
            language_code=self._goog_lang,
            name=self._goog_voice,
        )
        audio_config = texttospeech.AudioConfig(
            audio_encoding=texttospeech.AudioEncoding.MP3,
            speaking_rate=self._goog_rate,
        )
        response = client.synthesize_speech(
            input=synthesis_input, voice=voice, audio_config=audio_config
        )
        return response.audio_content

    def _call_openai_tts(self, scene: dict) -> bytes:
        import openai
        client   = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        response = client.audio.speech.create(
            model=self._oai_model,
            voice=self._oai_voice,
            input=scene["narration"],
        )
        return response.content

    # ── Settings ──────────────────────────────────────────────

    @staticmethod
    def _load_settings() -> dict:
        p = Path("config/settings.yaml")
        if p.exists():
            with p.open("r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        return {}