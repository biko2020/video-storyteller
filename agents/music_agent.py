"""
agents/music_agent.py
─────────────────────────────────────────────────────────────
Generates background music matched to the story's mood.

Supported providers:
  - Replicate  (MusicGen via Meta)
  - ElevenLabs (Sound Generation)
─────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

DEFAULT_MOOD_MAP = {
    "dramatic":    "epic orchestral score, intense strings, cinematic, Hans Zimmer style",
    "serene":      "soft ambient piano, peaceful, gentle melody, minimal",
    "tense":       "suspenseful underscore, low drones, staccato strings",
    "joyful":      "uplifting acoustic guitar, bright, warm, feel-good",
    "melancholic": "sad piano, slow tempo, emotional, minor key",
    "mysterious":  "dark ambient, subtle percussion, eerie atmosphere",
}


class MusicAgent:
    """Generates background music for the full video based on story mood."""

    def __init__(self) -> None:
        settings = self._load_settings()
        cfg = settings.get("music", {})

        def _r(v: Any, fallback: str) -> str:
            return v if isinstance(v, str) and not v.startswith("${") else fallback

        self.provider     = _r(os.getenv("MUSIC_PROVIDER"), cfg.get("provider", "replicate"))
        self.output_dir   = Path(_r(os.getenv("ASSETS_MUSIC_DIR"), cfg.get("output_dir", "assets/music")))
        self.audio_format = cfg.get("format", "mp3")
        self.volume_db    = float(cfg.get("volume_db", -18))
        self.fade_in      = float(cfg.get("fade_in_seconds", 2))
        self.fade_out     = float(cfg.get("fade_out_seconds", 3))
        self.mood_map     = cfg.get("mood_map") or DEFAULT_MOOD_MAP
        self.output_dir.mkdir(parents=True, exist_ok=True)
        logger.info("MusicAgent ready — provider: %s", self.provider)

    # ── Public API ────────────────────────────────────────────

    def generate(self, mood: str, duration: int) -> Path:
        """
        Generate background music for a given mood and duration.
        Returns the saved file path.
        """
        prompt    = self._mood_to_prompt(mood)
        audio     = self._call_provider({"prompt": prompt, "duration": duration})
        out_path  = self.output_dir / f"music_{mood}.{self.audio_format}"
        out_path.write_bytes(audio)
        logger.info("Music saved: %s", out_path)
        return out_path

    def generate_for_storybook(self, scenes: list[dict]) -> Path:
        """
        Generate a single background track for the entire storybook.
        Duration is the sum of all scene durations.
        Mood is taken from the most frequently occurring scene mood.
        """
        total_duration = sum(s.get("duration_seconds", 5) for s in scenes)
        dominant_mood  = self._dominant_mood(scenes)
        prompt         = self._mood_to_prompt(dominant_mood)

        audio    = self._call_provider({"prompt": prompt, "duration": total_duration})
        out_path = self.output_dir / f"background.{self.audio_format}"
        out_path.write_bytes(audio)
        logger.info("Background music saved: %s  (mood=%s, duration=%ds)",
                    out_path, dominant_mood, total_duration)
        return out_path

    # ── Internal helpers ──────────────────────────────────────

    def _mood_to_prompt(self, mood: str) -> str:
        """Map a mood string to a music generation prompt. Falls back to dramatic."""
        return self.mood_map.get(mood.lower(), self.mood_map.get("dramatic", "cinematic score"))

    @staticmethod
    def _dominant_mood(scenes: list[dict]) -> str:
        from collections import Counter
        moods = [s.get("mood", "dramatic") for s in scenes]
        return Counter(moods).most_common(1)[0][0] if moods else "dramatic"

    # ── Provider routing ──────────────────────────────────────

    def _call_provider(self, params: dict) -> bytes:
        routing = {
            "replicate":  self._call_replicate,
            "elevenlabs": self._call_elevenlabs,
        }
        handler = routing.get(self.provider)
        if not handler:
            raise ValueError(f"Unknown music provider: '{self.provider}'")
        return handler(params)

    def _call_replicate(self, params: dict) -> bytes:
        import replicate, requests
        output = replicate.run(
            "meta/musicgen:latest",
            input={
                "prompt":               params["prompt"],
                "duration":             params["duration"],
                "normalization_strategy": "peak",
            },
        )
        url = output if isinstance(output, str) else output[0]
        return requests.get(url, timeout=120).content

    def _call_elevenlabs(self, params: dict) -> bytes:
        import requests
        api_key = os.getenv("ELEVENLABS_API_KEY")
        if not api_key:
            raise EnvironmentError("ELEVENLABS_API_KEY not set.")
        response = requests.post(
            "https://api.elevenlabs.io/v1/sound-generation",
            headers={"xi-api-key": api_key, "Content-Type": "application/json"},
            json={"text": params["prompt"], "duration_seconds": params["duration"]},
            timeout=120,
        )
        response.raise_for_status()
        return response.content

    # ── Settings ──────────────────────────────────────────────

    @staticmethod
    def _load_settings() -> dict:
        p = Path("config/settings.yaml")
        if p.exists():
            with p.open("r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        return {}