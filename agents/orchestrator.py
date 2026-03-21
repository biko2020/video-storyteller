"""
agents/orchestrator.py
─────────────────────────────────────────────────────────────
The main coordinator agent. Drives the full pipeline:

  1. Validate inputs
  2. Generate a JSON storybook from the story summary
  3. Validate all scenes
  4. Dispatch Image, Audio, and Music agents (parallel or serial)
  5. Hand assets to AssemblyAgent for final render

Manager-Worker pattern: Orchestrator is the manager,
all other agents are workers.
─────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from core.gemini_client import GeminiClient, GeminiModel, get_client
from core.translator import validate_language_code
from agents.image_agent    import ImageAgent
from agents.audio_agent    import AudioAgent
from agents.music_agent    import MusicAgent
from agents.assembly_agent import AssemblyAgent

logger = logging.getLogger(__name__)

VALID_MOODS = {"dramatic", "serene", "tense", "joyful", "melancholic", "mysterious"}


class Orchestrator:
    """
    Central pipeline coordinator.

    Usage
    -----
    >>> orch   = Orchestrator()
    >>> result = orch.run(summary="A blacksmith defeats a dragon…", language="fr")
    >>> print(result)   # Path to final video
    """

    def __init__(self, client: GeminiClient | None = None) -> None:
        settings = self._load_settings()
        cfg      = settings.get("orchestrator", {})
        pipe_cfg = settings.get("pipeline", {})

        def _r(v: Any, fallback: str) -> str:
            return v if isinstance(v, str) and not v.startswith("${") else fallback

        self._client       = client or get_client(model=GeminiModel.PRO)        
        self.max_scenes    = int(_r(os.getenv("MAX_SCENES"), str(cfg.get("max_scenes", 10))))
        self.min_scenes    = int(cfg.get("min_scenes", 3))
        self.parallel      = bool(pipe_cfg.get("parallel_agents", True))
        self.max_retries   = int(pipe_cfg.get("max_retries", 3))
        self.processed_dir = Path(os.getenv("PROCESSED_DIR", "data/processed"))
        self.processed_dir.mkdir(parents=True, exist_ok=True)

        self.image_agent    = ImageAgent()
        self.audio_agent    = AudioAgent()
        self.music_agent    = MusicAgent()
        self.assembly_agent = AssemblyAgent()

        logger.info("Orchestrator ready — max_scenes: %d | parallel: %s",
                    self.max_scenes, self.parallel)

    # ── Public API ────────────────────────────────────────────

    def run(
        self,
        summary:     str,
        language:    str,
        output_path: Path | None = None,
    ) -> Path:
        """
        Execute the full pipeline.

        Parameters
        ----------
        summary     : Story summary text (output of core.summarizer).
        language    : ISO 639-1 target language code.
        output_path : Override the default output video path.

        Returns
        -------
        Path : Path to the rendered video file.
        """
        # ── Validate ──
        if not summary or not summary.strip():
            raise ValueError("summary must not be empty.")
        validate_language_code(language)    # Raises ValueError on bad code

        num_scenes = min(self.max_scenes, 10)
        logger.info("Pipeline start — language: %s | scenes: %d", language, num_scenes)

        # ── Storybook ──
        storybook = self._generate_storybook_with_retry(summary, num_scenes)
        self._validate_storybook(storybook)

        storybook_path = self.processed_dir / f"storybook_{int(time.time())}.json"
        self._save_storybook(storybook, storybook_path)

        # ── Dispatch agents ──
        dominant_mood = self._dominant_mood(storybook)
        assets        = self._dispatch_agents(storybook, music_mood=dominant_mood)

        # ── Assemble ──
        video_path = self.assembly_agent.assemble(
            scenes      = storybook,
            images      = assets["images"],
            audios      = assets["audios"],
            music       = assets["music"],
            output_path = output_path,
        )
        logger.info("Pipeline complete — video: %s", video_path)
        return video_path

    # ── Storybook generation ──────────────────────────────────

    def _generate_storybook(self, summary: str, num_scenes: int) -> list[dict]:
        """Ask Gemini to break the summary into scenes."""
        capped = min(num_scenes, self.max_scenes)
        prompt = self._build_storybook_prompt(summary, capped)

        # First try generate_json (strict JSON mode)
        try:
            result = self._client.generate_json(prompt)
        except ValueError:
            # Fallback: get raw text and parse manually
            logger.warning("generate_json failed, falling back to raw text parse.")
            raw    = self._client.generate(prompt)
            clean  = self._extract_json_array(raw)
            import json
            result = json.loads(clean)

        if not isinstance(result, list):
            raise TypeError(f"Expected a JSON array of scenes, got {type(result).__name__}.")

        # Cap to max_scenes
        result = result[:self.max_scenes]

        # Ensure sequential scene_ids
        for i, scene in enumerate(result, start=1):
            scene["scene_id"] = i

        # Save to disk
        path = self.processed_dir / f"storybook_{int(time.time())}.json"
        self._save_storybook(result, path)

        return result

    def _generate_storybook_with_retry(self, summary: str, num_scenes: int) -> list[dict]:
        """Retry storybook generation up to max_retries times."""
        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                storybook = self._generate_storybook(summary, num_scenes)
                if len(storybook) >= self.min_scenes:
                    return storybook
                raise ValueError(
                    f"Only {len(storybook)} scene(s) returned; "
                    f"minimum is {self.min_scenes}."
                )
            except Exception as exc:
                logger.warning("Storybook attempt %d/%d failed: %s", attempt, self.max_retries, exc)
                last_exc = exc
                wait = 30 * attempt   # 30s, 60s, 90s — respect free tier limits
                logger.info("Waiting %ds before next attempt…", wait)
                time.sleep(wait)

        raise RuntimeError(
            f"Storybook generation failed after {self.max_retries} attempts."
        ) from last_exc

    def _build_storybook_prompt(self, summary: str, num_scenes: int) -> str:
        return f"""You are a film director and screenwriter.
        Break the following story summary into exactly {num_scenes} cinematic scenes.

        For each scene, provide:
        - scene_id        (integer, starting at 1)
        - title           (short, evocative string)
        - narration       (voiceover text, 2-3 sentences)
        - image_prompt    (detailed visual description for image generation)
        - mood            (one of: dramatic, serene, tense, joyful, melancholic, mysterious)
        - duration_seconds (integer, typically 5)

        CRITICAL: Your entire response must be a single valid JSON array.
        Start your response with [ and end with ].
        No markdown code fences. No explanation text. No preamble. JSON only.

Story Summary:
{summary}"""

    # ── Scene validation ──────────────────────────────────────

    def _validate_scene(self, scene: dict) -> None:
        required = ["scene_id", "title", "narration", "image_prompt", "mood", "duration_seconds"]
        for field in required:
            if field not in scene:
                raise KeyError(f"Scene missing required field: '{field}'.")

        if not scene["narration"].strip():
            raise ValueError(f"Scene {scene['scene_id']} has empty narration.")

        if scene["mood"] not in VALID_MOODS:
            raise ValueError(
                f"Scene {scene['scene_id']} has invalid mood '{scene['mood']}'. "
                f"Valid moods: {sorted(VALID_MOODS)}."
            )
        if int(scene["duration_seconds"]) <= 0:
            raise ValueError(
                f"Scene {scene['scene_id']} has invalid duration: {scene['duration_seconds']}."
            )

    def _validate_storybook(self, storybook: list[dict]) -> None:
        if len(storybook) < self.min_scenes:
            raise ValueError(
                f"Storybook has only {len(storybook)} scenes; "
                f"minimum required is {self.min_scenes}."
            )
        for scene in storybook:
            self._validate_scene(scene)

    # ── Agent dispatch ────────────────────────────────────────

    def _dispatch_agents(self, storybook: list[dict], music_mood: str) -> dict:
        """
        Run Image, Audio, and Music agents.
        Returns a dict with keys: images, audios, music.
        """
        if self.parallel:
            return self._dispatch_parallel(storybook, music_mood)
        return self._dispatch_serial(storybook, music_mood)

    def _dispatch_serial(self, storybook: list[dict], music_mood: str) -> dict:
        images = self.image_agent.generate_all(storybook)
        audios = self.audio_agent.synthesise_all(storybook)
        music  = self.music_agent.generate_for_storybook(storybook)
        return {"images": images, "audios": audios, "music": music}

    def _dispatch_parallel(self, storybook: list[dict], music_mood: str) -> dict:
        """Run agents concurrently using threads."""
        import concurrent.futures
        results: dict = {}
        errors:  list = []

        def run_images():
            results["images"] = self.image_agent.generate_all(storybook)

        def run_audios():
            results["audios"] = self.audio_agent.synthesise_all(storybook)

        def run_music():
            results["music"] = self.music_agent.generate_for_storybook(storybook)

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            futures = {
                pool.submit(run_images): "images",
                pool.submit(run_audios): "audios",
                pool.submit(run_music):  "music",
            }
            for future in concurrent.futures.as_completed(futures):
                key = futures[future]
                exc = future.exception()
                if exc:
                    logger.error("Agent '%s' failed: %s", key, exc)
                    raise exc

        return results

    # ── Serialisation ─────────────────────────────────────────

    def _save_storybook(self, storybook: list[dict], path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(storybook, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.debug("Storybook saved: %s", path)

    def _load_storybook(self, path: Path) -> list[dict]:
        if not path.exists():
            raise FileNotFoundError(f"Storybook file not found: {path}")
        return json.loads(path.read_text(encoding="utf-8"))

    # ── Utilities ─────────────────────────────────────────────

    @staticmethod
    def _dominant_mood(storybook: list[dict]) -> str:
        moods = [s.get("mood", "dramatic") for s in storybook]
        return Counter(moods).most_common(1)[0][0] if moods else "dramatic"

    # ── Settings ──────────────────────────────────────────────

    @staticmethod
    def _load_settings() -> dict:
        p = Path("config/settings.yaml")
        if p.exists():
            with p.open("r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        return {}


    @staticmethod
    def _extract_json_array(text: str) -> list:
        """
        Extract and parse the first JSON array from a raw text response.
        Handles markdown fences, trailing commas, and preamble text.
        """
        import json, re

        # Strip markdown fences
        text = re.sub(r"```(?:json)?", "", text).strip().rstrip("`").strip()

        # Find outermost [ ... ] block
        start = text.find("[")
        end   = text.rfind("]")
        if start == -1 or end == -1:
            raise ValueError("No JSON array found in model response.")

        json_str = text[start:end + 1]

        # Fix common Gemini issue: trailing commas before ] or }
        json_str = re.sub(r",\s*([}\]])", r"\1", json_str)

        return json.loads(json_str)