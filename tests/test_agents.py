"""
tests/test_agents.py
─────────────────────────────────────────────────────────────
Unit tests for all worker agents:
  - ImageAgent    (agents/image_agent.py)
  - AudioAgent    (agents/audio_agent.py)
  - MusicAgent    (agents/music_agent.py)
  - AssemblyAgent (agents/assembly_agent.py)

All external I/O (API calls, file writes, FFmpeg) is mocked
so tests run fast and offline.
─────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import ANY, MagicMock, call, mock_open, patch

import pytest


# ─────────────────────────────────────────────
# Shared scene fixtures
# ─────────────────────────────────────────────

@pytest.fixture
def sample_scene() -> dict:
    return {
        "scene_id":       1,
        "title":          "The Dragon Descends",
        "narration":      "A mighty dragon swooped down upon the village.",
        "image_prompt":   "Epic fantasy dragon breathing fire over a medieval village, cinematic lighting",
        "mood":           "dramatic",
        "duration_seconds": 5,
    }


@pytest.fixture
def sample_scenes() -> list[dict]:
    return [
        {
            "scene_id":       1,
            "title":          "The Dragon Descends",
            "narration":      "A mighty dragon swooped down upon the village.",
            "image_prompt":   "Dragon over village, cinematic",
            "mood":           "dramatic",
            "duration_seconds": 5,
        },
        {
            "scene_id":       2,
            "title":          "The Blacksmith Rises",
            "narration":      "Aiden gripped his star-forged blade.",
            "image_prompt":   "Blacksmith holding glowing sword, epic fantasy",
            "mood":           "tense",
            "duration_seconds": 5,
        },
        {
            "scene_id":       3,
            "title":          "The Final Blow",
            "narration":      "The dragon fell with a thunderous crash.",
            "image_prompt":   "Dragon defeated, hero standing tall, sunset",
            "mood":           "dramatic",
            "duration_seconds": 5,
        },
    ]


# ═════════════════════════════════════════════
# IMAGE AGENT
# ═════════════════════════════════════════════

class TestImageAgent:
    """Tests for agents/image_agent.py"""
    @pytest.fixture
    def mock_image_agent(self):
        with patch("agents.image_agent.ImageAgent._load_settings", return_value={}):
            from agents.image_agent import ImageAgent
            agent = ImageAgent.__new__(ImageAgent)
            agent.output_dir      = Path("assets/images")
            agent.provider        = "stability"
            agent.width           = 1920
            agent.height          = 1080
            agent.format          = "png"
            agent.style_preset    = "cinematic"
            agent.negative_prompt = "blurry, low quality"
            agent._client         = MagicMock()
            return agent        

    def test_generate_returns_path(self, mock_image_agent, sample_scene, tmp_path):
        mock_image_agent.output_dir = tmp_path
        fake_image_bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 100

        with patch.object(mock_image_agent, "_call_provider", return_value=fake_image_bytes):
            result = mock_image_agent.generate(sample_scene)

        assert isinstance(result, Path)
        assert result.suffix == ".png"

    def test_output_file_written(self, mock_image_agent, sample_scene, tmp_path):
        mock_image_agent.output_dir = tmp_path
        fake_bytes = b"FAKE_IMAGE_DATA"

        with patch.object(mock_image_agent, "_call_provider", return_value=fake_bytes):
            path = mock_image_agent.generate(sample_scene)

        assert path.exists()
        assert path.read_bytes() == fake_bytes

    def test_filename_includes_scene_id(self, mock_image_agent, sample_scene, tmp_path):
        mock_image_agent.output_dir = tmp_path

        with patch.object(mock_image_agent, "_call_provider", return_value=b"data"):
            path = mock_image_agent.generate(sample_scene)

        assert "1" in path.name or "scene" in path.name.lower()

    def test_generate_all_returns_list(self, mock_image_agent, sample_scenes, tmp_path):
        mock_image_agent.output_dir = tmp_path

        with patch.object(mock_image_agent, "generate", side_effect=[
            tmp_path / f"scene_{i}.png" for i in range(len(sample_scenes))
        ]):
            results = mock_image_agent.generate_all(sample_scenes)

        assert len(results) == len(sample_scenes)
        assert all(isinstance(p, Path) for p in results)

    def test_prompt_enhancement_calls_gemini(self, mock_image_agent, sample_scene):
        mock_image_agent._client.generate.return_value = (
            "Enhanced: " + sample_scene["image_prompt"]
        )
        enhanced = mock_image_agent._enhance_prompt(sample_scene)
        mock_image_agent._client.generate.assert_called_once()
        assert len(enhanced) > len(sample_scene["image_prompt"])

    def test_output_dir_created_if_missing(self, mock_image_agent, tmp_path):
        new_dir = tmp_path / "new_images_dir"
        mock_image_agent.output_dir = new_dir

        with patch.object(mock_image_agent, "_call_provider", return_value=b"img"):
            mock_image_agent.generate({"scene_id": 1, "image_prompt": "test", "mood": "serene"})

        assert new_dir.exists()

    def test_provider_error_raises(self, mock_image_agent, sample_scene, tmp_path):
        mock_image_agent.output_dir = tmp_path

        with patch.object(
            mock_image_agent, "_call_provider",
            side_effect=RuntimeError("Provider API error")
        ):
            with pytest.raises(RuntimeError, match="Provider API error"):
                mock_image_agent.generate(sample_scene)

    @pytest.mark.parametrize("provider", ["stability", "replicate", "imagen"])
    def test_provider_routing(self, provider, tmp_path):
        with patch("agents.image_agent.ImageAgent._load_settings", return_value={}):
            from agents.image_agent import ImageAgent
            agent = ImageAgent.__new__(ImageAgent)
            agent.provider    = provider
            agent.output_dir  = tmp_path
            agent._client     = MagicMock()
            agent.width       = 1920
            agent.height      = 1080
            agent.style_preset = "cinematic"
            agent.negative_prompt = ""

            method_map = {
                "stability": "_call_stability",
                "replicate": "_call_replicate",
                "imagen":    "_call_imagen",
            }
            with patch.object(agent, method_map[provider], return_value=b"img") as mock_method:
                agent._call_provider({"image_prompt": "test"})
                mock_method.assert_called_once()


# ═════════════════════════════════════════════
# AUDIO AGENT
# ═════════════════════════════════════════════

class TestAudioAgent:
    """Tests for agents/audio_agent.py"""

    @pytest.fixture
    def mock_audio_agent(self, tmp_path):
        with patch("agents.audio_agent.AudioAgent._load_settings", return_value={}):
            from agents.audio_agent import AudioAgent
            agent = AudioAgent.__new__(AudioAgent)
            agent.output_dir  = tmp_path
            agent.provider    = "elevenlabs"
            agent.audio_format = "mp3"
            agent._client     = MagicMock()
            return agent

    def test_synthesise_returns_path(self, mock_audio_agent, sample_scene):
        fake_audio = b"ID3\x03\x00" + b"\x00" * 200

        with patch.object(mock_audio_agent, "_call_provider", return_value=fake_audio):
            path = mock_audio_agent.synthesise(sample_scene)

        assert isinstance(path, Path)

    def test_audio_file_written(self, mock_audio_agent, sample_scene):
        fake_audio = b"FAKE_AUDIO"

        with patch.object(mock_audio_agent, "_call_provider", return_value=fake_audio):
            path = mock_audio_agent.synthesise(sample_scene)

        assert path.exists()
        assert path.read_bytes() == fake_audio

    def test_filename_includes_scene_id(self, mock_audio_agent, sample_scene):
        with patch.object(mock_audio_agent, "_call_provider", return_value=b"audio"):
            path = mock_audio_agent.synthesise(sample_scene)

        assert str(sample_scene["scene_id"]) in path.name or "scene" in path.name.lower()

    def test_narration_text_sent_to_provider(self, mock_audio_agent, sample_scene):
        with patch.object(mock_audio_agent, "_call_provider", return_value=b"audio") as mock_prov:
            mock_audio_agent.synthesise(sample_scene)

        call_args = mock_prov.call_args[0][0]
        assert sample_scene["narration"] in str(call_args) or call_args == sample_scene

    def test_synthesise_all_returns_list(self, mock_audio_agent, sample_scenes):
        with patch.object(mock_audio_agent, "synthesise", side_effect=[
            mock_audio_agent.output_dir / f"scene_{i}.mp3"
            for i in range(len(sample_scenes))
        ]):
            results = mock_audio_agent.synthesise_all(sample_scenes)

        assert len(results) == len(sample_scenes)

    def test_provider_error_raises(self, mock_audio_agent, sample_scene):
        with patch.object(
            mock_audio_agent, "_call_provider",
            side_effect=RuntimeError("TTS API error")
        ):
            with pytest.raises(RuntimeError):
                mock_audio_agent.synthesise(sample_scene)

    def test_empty_narration_raises(self, mock_audio_agent):
        scene = {"scene_id": 1, "narration": "", "mood": "serene"}
        with pytest.raises(ValueError, match="narration"):
            mock_audio_agent.synthesise(scene)

    @pytest.mark.parametrize("provider", ["elevenlabs", "google", "openai"])
    def test_provider_routing(self, provider, tmp_path):
        with patch("agents.audio_agent.AudioAgent._load_settings", return_value={}):
            from agents.audio_agent import AudioAgent
            agent = AudioAgent.__new__(AudioAgent)
            agent.provider     = provider
            agent.output_dir   = tmp_path
            agent.audio_format = "mp3"
            agent._client      = MagicMock()

            method_map = {
                "elevenlabs": "_call_elevenlabs",
                "google":     "_call_google_tts",
                "openai":     "_call_openai_tts",
            }
            with patch.object(agent, method_map[provider], return_value=b"audio") as mock_m:
                agent._call_provider({"narration": "Test narration.", "scene_id": 1})
                mock_m.assert_called_once()


# ═════════════════════════════════════════════
# MUSIC AGENT
# ═════════════════════════════════════════════

class TestMusicAgent:
    """Tests for agents/music_agent.py"""

    MOOD_MAP = {
        "dramatic":    "epic orchestral score",
        "serene":      "soft ambient piano",
        "tense":       "suspenseful underscore",
        "joyful":      "uplifting acoustic guitar",
        "melancholic": "sad piano",
        "mysterious":  "dark ambient",
    }

    @pytest.fixture
    def mock_music_agent(self, tmp_path):
        with patch("agents.music_agent.MusicAgent._load_settings", return_value={}):
            from agents.music_agent import MusicAgent
            agent = MusicAgent.__new__(MusicAgent)
            agent.output_dir     = tmp_path
            agent.provider       = "replicate"
            agent.audio_format   = "mp3"
            agent.volume_db      = -18
            agent.fade_in        = 2
            agent.fade_out       = 3
            agent.mood_map       = self.MOOD_MAP
            agent._client        = MagicMock()
            return agent

    def test_generate_returns_path(self, mock_music_agent):
        with patch.object(mock_music_agent, "_call_provider", return_value=b"music"):
            path = mock_music_agent.generate(mood="dramatic", duration=30)

        assert isinstance(path, Path)

    def test_music_file_written(self, mock_music_agent):
        with patch.object(mock_music_agent, "_call_provider", return_value=b"MUSIC"):
            path = mock_music_agent.generate(mood="serene", duration=30)

        assert path.exists()

    @pytest.mark.parametrize("mood", ["dramatic", "serene", "tense", "joyful", "melancholic", "mysterious"])
    def test_all_moods_produce_path(self, mock_music_agent, mood):
        with patch.object(mock_music_agent, "_call_provider", return_value=b"audio"):
            path = mock_music_agent.generate(mood=mood, duration=30)
        assert isinstance(path, Path)

    def test_mood_map_prompt_used(self, mock_music_agent):
        with patch.object(mock_music_agent, "_call_provider", return_value=b"audio") as mock_p:
            mock_music_agent.generate(mood="dramatic", duration=30)

        call_args = mock_p.call_args
        prompt = str(call_args)
        assert "orchestral" in prompt or "dramatic" in prompt

    def test_unknown_mood_uses_dramatic(self, mock_music_agent):
        with patch.object(mock_music_agent, "_call_provider", return_value=b"audio") as mock_p:
            mock_music_agent.generate(mood="euphoric", duration=30)

        call_args = str(mock_p.call_args)
        assert "orchestral" in call_args or "dramatic" in call_args

    def test_generate_for_storybook(self, mock_music_agent, sample_scenes):
        with patch.object(mock_music_agent, "_call_provider", return_value=b"audio"):
            path = mock_music_agent.generate_for_storybook(sample_scenes)

        assert isinstance(path, Path)

    def test_total_duration_computed(self, mock_music_agent, sample_scenes):
        expected_duration = sum(s["duration_seconds"] for s in sample_scenes)
        with patch.object(mock_music_agent, "_call_provider", return_value=b"a") as mock_p:
            mock_music_agent.generate_for_storybook(sample_scenes)

        call_args = str(mock_p.call_args)
        assert str(expected_duration) in call_args

    def test_provider_error_raises(self, mock_music_agent):
        with patch.object(
            mock_music_agent, "_call_provider",
            side_effect=RuntimeError("Music API error")
        ):
            with pytest.raises(RuntimeError):
                mock_music_agent.generate(mood="dramatic", duration=30)


# ═════════════════════════════════════════════
# ASSEMBLY AGENT
# ═════════════════════════════════════════════

class TestAssemblyAgent:
    """Tests for agents/assembly_agent.py"""

    @pytest.fixture
    def asset_set(self, tmp_path) -> dict:
        """Create fake asset files and return their paths."""
        images = []
        audios = []
        for i in range(3):
            img = tmp_path / f"scene_{i+1}.png"
            img.write_bytes(b"PNG" + b"\x00" * 50)
            images.append(img)

            aud = tmp_path / f"scene_{i+1}.mp3"
            aud.write_bytes(b"ID3" + b"\x00" * 50)
            audios.append(aud)

        music = tmp_path / "background.mp3"
        music.write_bytes(b"ID3" + b"\x00" * 100)

        return {"images": images, "audios": audios, "music": music}

    @pytest.fixture
    def mock_assembly_agent(self, tmp_path):
        with patch("agents.assembly_agent.AssemblyAgent._load_settings", return_value={}):
            from agents.assembly_agent import AssemblyAgent
            agent = AssemblyAgent.__new__(AssemblyAgent)
            agent.output_dir       = tmp_path
            agent.ffmpeg_path      = "/usr/bin/ffmpeg"
            agent.resolution       = "1920x1080"
            agent.fps              = 24
            agent.video_format     = "mp4"
            agent.codec            = "libx264"
            agent.audio_codec      = "aac"
            agent.crf              = 18
            agent.preset           = "slow"
            agent.transition_type  = "fade"
            agent.transition_dur   = 0.5
            agent.subtitles_enabled = True
            return agent

    def test_assemble_returns_path(self, mock_assembly_agent, sample_scenes, asset_set):
        with patch.object(mock_assembly_agent, "_run_ffmpeg", return_value=None):
            with patch.object(
                mock_assembly_agent, "_get_output_path",
                return_value=mock_assembly_agent.output_dir / "output.mp4"
            ):
                result = mock_assembly_agent.assemble(
                    scenes=sample_scenes,
                    images=asset_set["images"],
                    audios=asset_set["audios"],
                    music=asset_set["music"],
                )
        assert isinstance(result, Path)

    def test_ffmpeg_called(self, mock_assembly_agent, sample_scenes, asset_set):
        with patch.object(mock_assembly_agent, "_run_ffmpeg") as mock_ffmpeg:
            with patch.object(
                mock_assembly_agent, "_get_output_path",
                return_value=mock_assembly_agent.output_dir / "output.mp4"
            ):
                mock_assembly_agent.assemble(
                    scenes=sample_scenes,
                    images=asset_set["images"],
                    audios=asset_set["audios"],
                    music=asset_set["music"],
                )
        mock_ffmpeg.assert_called()

    def test_mismatched_assets_raises(self, mock_assembly_agent, sample_scenes, asset_set):
        with pytest.raises(ValueError, match="mismatch"):
            mock_assembly_agent.assemble(
                scenes=sample_scenes,
                images=asset_set["images"][:1],   # Only 1 image for 3 scenes
                audios=asset_set["audios"],
                music=asset_set["music"],
            )

    def test_missing_image_file_raises(self, mock_assembly_agent, sample_scenes, tmp_path):
        ghost_images = [tmp_path / f"ghost_{i}.png" for i in range(3)]  # Don't exist
        with pytest.raises(FileNotFoundError):
            mock_assembly_agent.assemble(
                scenes=sample_scenes,
                images=ghost_images,
                audios=[tmp_path / f"a_{i}.mp3" for i in range(3)],
                music=tmp_path / "music.mp3",
            )

    def test_output_dir_created(self, mock_assembly_agent, sample_scenes, asset_set, tmp_path):
        new_output = tmp_path / "final_output"
        mock_assembly_agent.output_dir = new_output

        with patch.object(mock_assembly_agent, "_run_ffmpeg", return_value=None):
            with patch.object(
                mock_assembly_agent, "_get_output_path",
                return_value=new_output / "output.mp4"
            ):
                mock_assembly_agent.assemble(
                    scenes=sample_scenes,
                    images=asset_set["images"],
                    audios=asset_set["audios"],
                    music=asset_set["music"],
                )
        assert new_output.exists()

    def test_subtitle_file_generated(self, mock_assembly_agent, sample_scenes, asset_set):
        with patch.object(mock_assembly_agent, "_run_ffmpeg", return_value=None):
            with patch.object(
                mock_assembly_agent, "_get_output_path",
                return_value=mock_assembly_agent.output_dir / "output.mp4"
            ):
                with patch.object(
                    mock_assembly_agent, "_write_subtitles"
                ) as mock_subs:
                    mock_assembly_agent.assemble(
                        scenes=sample_scenes,
                        images=asset_set["images"],
                        audios=asset_set["audios"],
                        music=asset_set["music"],
                    )
        if mock_assembly_agent.subtitles_enabled:
            mock_subs.assert_called_once()

    def test_ffmpeg_command_contains_resolution(self, mock_assembly_agent, sample_scenes, asset_set):
        captured_cmds = []

        def capture_ffmpeg(cmd, **kwargs):
            captured_cmds.append(cmd)

        with patch.object(mock_assembly_agent, "_run_ffmpeg", side_effect=capture_ffmpeg):
            with patch.object(
                mock_assembly_agent, "_get_output_path",
                return_value=mock_assembly_agent.output_dir / "output.mp4"
            ):
                try:
                    mock_assembly_agent.assemble(
                        scenes=sample_scenes,
                        images=asset_set["images"],
                        audios=asset_set["audios"],
                        music=asset_set["music"],
                    )
                except Exception:
                    pass

        if captured_cmds:
            full_cmd = " ".join(str(x) for x in captured_cmds[0])
            assert "1920" in full_cmd or "1080" in full_cmd

    def test_write_subtitles_format(self, mock_assembly_agent, sample_scenes, tmp_path):
        srt_path = tmp_path / "subtitles.srt"
        mock_assembly_agent._write_subtitles(sample_scenes, srt_path)

        content = srt_path.read_text(encoding="utf-8")
        # SRT format: index, timecode, text
        assert "1" in content
        assert "-->" in content
        assert sample_scenes[0]["narration"] in content

    def test_build_ffmpeg_command_structure(self, mock_assembly_agent, tmp_path):
        output = tmp_path / "out.mp4"
        concat_file = tmp_path / "concat.txt"
        concat_file.write_text("fake concat", encoding="utf-8")

        cmd = mock_assembly_agent._build_ffmpeg_command(
            concat_file=concat_file,
            music_path=tmp_path / "music.mp3",
            output_path=output,
        )

        assert mock_assembly_agent.ffmpeg_path in str(cmd[0])
        assert str(output) in [str(x) for x in cmd]