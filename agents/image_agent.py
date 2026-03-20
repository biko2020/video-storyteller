"""
agents/image_agent.py
─────────────────────────────────────────────────────────────
Generates a visual image for each scene in the storybook.

Supported providers:
  - Stability AI  (stable-diffusion-xl)
  - Replicate     (SDXL / any model)
  - Google Imagen (via Vertex AI)
─────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import yaml

from core.gemini_client import GeminiClient, GeminiModel, get_client

logger = logging.getLogger(__name__)


class ImageAgent:
    """Generates scene images using the configured image provider."""

    def __init__(self, client: GeminiClient | None = None) -> None:
        settings = self._load_settings()
        cfg = settings.get("image", {})

        def _r(v: Any, fallback: str) -> str:
            return v if isinstance(v, str) and not v.startswith("${") else fallback

        self._client      = client or get_client(model=GeminiModel.FLASH)
        self.provider     = _r(os.getenv("IMAGE_PROVIDER"), cfg.get("provider", "stability"))
        self.output_dir   = Path(_r(os.getenv("ASSETS_IMAGES_DIR"), cfg.get("output_dir", "assets/images")))
        self.format       = cfg.get("format", "png")
        self.width        = int(cfg.get("width", 1920))
        self.height       = int(cfg.get("height", 1080))
        self.style_preset = cfg.get("style_preset", "cinematic")
        self.negative_prompt = cfg.get("negative_prompt", "blurry, low quality")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        logger.info("ImageAgent ready — provider: %s", self.provider)

    # ── Public API ────────────────────────────────────────────

    def generate(self, scene: dict) -> Path:
        """Generate an image for a single scene. Returns the saved file path."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        enhanced = self._enhance_prompt(scene)
        scene_with_enhanced = {**scene, "image_prompt": enhanced}
        image_bytes = self._call_provider(scene_with_enhanced)
        out_path = self.output_dir / f"scene_{scene['scene_id']:03d}.{self.format}"
        out_path.write_bytes(image_bytes)
        logger.info("Image saved: %s", out_path)
        return out_path

    def generate_all(self, scenes: list[dict]) -> list[Path]:
        """Generate images for all scenes. Returns list of file paths."""
        return [self.generate(scene) for scene in scenes]

    # ── Prompt enhancement ────────────────────────────────────

    def _enhance_prompt(self, scene: dict) -> str:
        """Use Gemini to enrich the raw image_prompt with cinematic detail."""
        raw = scene.get("image_prompt", "")
        mood = scene.get("mood", "dramatic")
        system = (
            "You are a professional art director for cinematic films. "
            "Enhance the following image prompt with specific visual details: "
            "lighting, color palette, camera angle, and atmosphere. "
            "Keep it under 200 words. Return only the enhanced prompt."
        )
        prompt = f"Mood: {mood}\nOriginal prompt: {raw}"
        try:
            return self._client.generate(prompt, system_prompt=system)
        except Exception as exc:
            logger.warning("Prompt enhancement failed: %s. Using original.", exc)
            return raw

    # ── Provider routing ──────────────────────────────────────

    def _call_provider(self, scene: dict) -> bytes:
        """Route to the correct image generation provider."""
        routing = {
            "stability": self._call_stability,
            "replicate":  self._call_replicate,
            "imagen":     self._call_imagen,
        }
        handler = routing.get(self.provider)
        if not handler:
            raise ValueError(f"Unknown image provider: '{self.provider}'")
        return handler(scene)

    def _call_stability(self, scene: dict) -> bytes:
        import requests
        api_key = os.getenv("STABILITY_API_KEY")
        if not api_key:
            raise EnvironmentError("STABILITY_API_KEY not set.")
        engine = "stable-diffusion-xl-1024-v1-0"
        url = f"https://api.stability.ai/v1/generation/{engine}/text-to-image"
        response = requests.post(
            url,
            headers={"Authorization": f"Bearer {api_key}", "Accept": "image/png"},
            json={
                "text_prompts": [
                    {"text": scene["image_prompt"], "weight": 1.0},
                    {"text": self.negative_prompt,  "weight": -1.0},
                ],
                "cfg_scale": 7.5,
                "width":  self.width,
                "height": self.height,
                "steps":  40,
                "style_preset": self.style_preset,
            },
            timeout=120,
        )
        response.raise_for_status()
        return response.content

    def _call_replicate(self, scene: dict) -> bytes:
        import replicate, requests
        output = replicate.run(
            "stability-ai/sdxl:latest",
            input={
                "prompt":          scene["image_prompt"],
                "negative_prompt": self.negative_prompt,
                "width":           self.width,
                "height":          self.height,
            },
        )
        url = output[0] if isinstance(output, list) else output
        return requests.get(url, timeout=60).content

    def _call_imagen(self, scene: dict) -> bytes:
        import vertexai
        from vertexai.preview.vision_models import ImageGenerationModel
        vertexai.init(project=os.getenv("GOOGLE_CLOUD_PROJECT"), location="us-central1")
        model    = ImageGenerationModel.from_pretrained("imagegeneration@006")
        response = model.generate_images(prompt=scene["image_prompt"], number_of_images=1)
        return response.images[0]._image_bytes

    # ── Settings ──────────────────────────────────────────────

    @staticmethod
    def _load_settings() -> dict:
        p = Path("config/settings.yaml")
        if p.exists():
            with p.open("r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        return {}