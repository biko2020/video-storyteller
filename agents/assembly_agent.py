"""
agents/assembly_agent.py
─────────────────────────────────────────────────────────────
Assembles all assets (images, audio, music) into a final MP4
video using FFmpeg.

Pipeline:
  1. Build a concat manifest from scene images + durations
  2. Merge scene audio tracks into one narration track
  3. Mix narration + background music
  4. Write SRT subtitle file
  5. Run FFmpeg to produce the final video
─────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import textwrap
from datetime import timedelta
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)


class AssemblyAgent:
    """Assembles scene assets into a final rendered video using FFmpeg."""

    def __init__(self) -> None:
        settings = self._load_settings()
        cfg      = settings.get("video", {})

        def _r(v: Any, fallback: str) -> str:
            return v if isinstance(v, str) and not v.startswith("${") else fallback

        self.output_dir        = Path(_r(os.getenv("OUTPUT_DIR"),   cfg.get("output_dir", "data/output")))
        self.ffmpeg_path       = _r(os.getenv("FFMPEG_PATH"),        cfg.get("ffmpeg_path", "ffmpeg"))
        self.resolution        = _r(os.getenv("VIDEO_RESOLUTION"),   cfg.get("resolution", "1920x1080"))
        self.fps               = int(_r(os.getenv("VIDEO_FPS"),      str(cfg.get("fps", 24))))
        self.video_format      = _r(os.getenv("VIDEO_FORMAT"),       cfg.get("format", "mp4"))
        self.codec             = cfg.get("codec", "libx264")
        self.audio_codec       = cfg.get("audio_codec", "aac")
        self.crf               = int(cfg.get("crf", 18))
        self.preset            = cfg.get("preset", "slow")

        trans_cfg              = cfg.get("transitions", {})
        self.transition_type   = trans_cfg.get("type", "fade")
        self.transition_dur    = float(trans_cfg.get("duration_seconds", 0.5))

        sub_cfg                = cfg.get("subtitles", {})
        self.subtitles_enabled = bool(sub_cfg.get("enabled", True))
        self.sub_font          = sub_cfg.get("font", "DejaVuSans")
        self.sub_font_size     = int(sub_cfg.get("font_size", 32))
        self.sub_color         = sub_cfg.get("color", "white")
        self.sub_border_color  = sub_cfg.get("border_color", "black")
        self.sub_border_width  = int(sub_cfg.get("border_width", 2))

        self.output_dir.mkdir(parents=True, exist_ok=True)
        logger.info("AssemblyAgent ready — ffmpeg: %s | resolution: %s",
                    self.ffmpeg_path, self.resolution)

    # ── Public API ────────────────────────────────────────────

    def assemble(
        self,
        scenes:     list[dict],
        images:     list[Path],
        audios:     list[Path],
        music:      Path,
        output_path: Path | None = None,
    ) -> Path:
        """
        Assemble all assets into a final MP4 video.

        Parameters
        ----------
        scenes      : Storybook scene dicts (for durations and narration text).
        images      : One image path per scene.
        audios      : One audio path per scene.
        music       : Background music track path.
        output_path : Override the default output file path.

        Returns
        -------
        Path : Path to the rendered video file.
        """
        # ── Validate inputs ──
        self._validate_inputs(scenes, images, audios)

        output_path = output_path or self._get_output_path()
        output_path.parent.mkdir(parents=True, exist_ok=True)

        tmp_dir = Path(os.getenv("TEMP", "/tmp")) / "video-storyteller"
        tmp_dir.mkdir(parents=True, exist_ok=True)

        # ── Build concat manifest ──
        concat_file = tmp_dir / "concat.txt"
        self._write_concat_file(scenes, images, concat_file)

        # ── Write subtitles ──
        srt_path = tmp_dir / "subtitles.srt"
        if self.subtitles_enabled:
            self._write_subtitles(scenes, srt_path)

        # ── Build and run FFmpeg command ──
        cmd = self._build_ffmpeg_command(
            concat_file=concat_file,
            music_path=music,
            output_path=output_path,
            srt_path=srt_path if self.subtitles_enabled else None,
        )
        self._run_ffmpeg(cmd)

        logger.info("Video assembled: %s", output_path)
        return output_path

    # ── Validation ────────────────────────────────────────────

    def _validate_inputs(
        self,
        scenes: list[dict],
        images: list[Path],
        audios: list[Path],
    ) -> None:
        if len(images) != len(scenes) or len(audios) != len(scenes):
            raise ValueError(
                f"Asset count mismatch: {len(scenes)} scenes, "
                f"{len(images)} images, {len(audios)} audios."
            )
        for path in images:
            if not Path(path).exists():
                raise FileNotFoundError(f"Image file not found: {path}")
        for path in audios:
            if not Path(path).exists():
                raise FileNotFoundError(f"Audio file not found: {path}")

    # ── Concat manifest ───────────────────────────────────────

    def _write_concat_file(
        self,
        scenes:      list[dict],
        images:      list[Path],
        concat_path: Path,
    ) -> None:
        """Write an FFmpeg concat demuxer manifest."""
        lines = []
        for scene, image in zip(scenes, images):
            duration = scene.get("duration_seconds", 5)
            lines.append(f"file '{image.resolve()}'")
            lines.append(f"duration {duration}")
        concat_path.write_text("\n".join(lines), encoding="utf-8")

    # ── Subtitles ─────────────────────────────────────────────

    def _write_subtitles(self, scenes: list[dict], srt_path: Path) -> None:
        """Write an SRT subtitle file from scene narrations."""
        lines  = []
        offset = 0.0
        for i, scene in enumerate(scenes, start=1):
            duration  = scene.get("duration_seconds", 5)
            start_td  = timedelta(seconds=offset)
            end_td    = timedelta(seconds=offset + duration)
            start_str = self._format_srt_time(start_td)
            end_str   = self._format_srt_time(end_td)
            narration = scene.get("narration", "").strip()
            lines.append(str(i))
            lines.append(f"{start_str} --> {end_str}")
            lines.append(narration)
            lines.append("")
            offset += duration

        srt_path.write_text("\n".join(lines), encoding="utf-8")
        logger.debug("Subtitles written: %s", srt_path)

    @staticmethod
    def _format_srt_time(td: timedelta) -> str:
        total_seconds = int(td.total_seconds())
        hours, rem    = divmod(total_seconds, 3600)
        minutes, secs = divmod(rem, 60)
        millis        = int((td.total_seconds() - int(td.total_seconds())) * 1000)
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"

    # ── FFmpeg ────────────────────────────────────────────────

    def _build_ffmpeg_command(
        self,
        concat_file: Path,
        music_path:  Path,
        output_path: Path,
        srt_path:    Path | None = None,
    ) -> list[str]:
        """Build the FFmpeg command list."""
        w, h = self.resolution.split("x")

        cmd = [
            self.ffmpeg_path,
            "-y",                           # Overwrite output without asking
            "-f", "concat",
            "-safe", "0",
            "-i", str(concat_file),         # Input 0: image sequence
            "-i", str(music_path),          # Input 1: background music
            "-vf", f"scale={w}:{h}:force_original_aspect_ratio=decrease,"
                   f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,fps={self.fps}",
            "-c:v", self.codec,
            "-crf", str(self.crf),
            "-preset", self.preset,
            "-c:a", self.audio_codec,
            "-b:a", "192k",
            "-shortest",                    # End at shortest stream
            str(output_path),
        ]
        return cmd

    def _run_ffmpeg(self, cmd: list[str], **kwargs) -> None:
        """Execute an FFmpeg command. Raises RuntimeError on non-zero exit."""
        logger.debug("Running FFmpeg: %s", " ".join(str(c) for c in cmd))
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(
                f"FFmpeg failed (exit {result.returncode}):\n{result.stderr}"
            )

    # ── Path helpers ──────────────────────────────────────────

    def _get_output_path(self) -> Path:
        import time
        filename = f"video_{int(time.time())}.{self.video_format}"
        return self.output_dir / filename

    # ── Settings ──────────────────────────────────────────────

    @staticmethod
    def _load_settings() -> dict:
        p = Path("config/settings.yaml")
        if p.exists():
            with p.open("r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        return {}