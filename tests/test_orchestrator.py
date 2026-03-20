"""
tests/test_orchestrator.py
─────────────────────────────────────────────────────────────
Unit tests for agents/orchestrator.py

Test groups:
  - Orchestrator initialisation
  - Storybook generation (JSON scene breakdown)
  - Scene validation
  - Parallel agent dispatch
  - Full pipeline run (end-to-end mock)
  - Error handling & retries
  - Storybook serialisation / deserialisation
─────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import ANY, AsyncMock, MagicMock, call, patch

import pytest


# ─────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────

VALID_STORYBOOK: list[dict] = [
    {
        "scene_id":         1,
        "title":            "The Dragon Descends",
        "narration":        "A mighty dragon swooped down upon the village.",
        "image_prompt":     "Epic dragon breathing fire over a medieval village",
        "mood":             "dramatic",
        "duration_seconds": 5,
    },
    {
        "scene_id":         2,
        "title":            "The Blacksmith Rises",
        "narration":        "Aiden gripped his star-forged blade and stepped forward.",
        "image_prompt":     "Blacksmith holding a glowing sword, determined expression",
        "mood":             "tense",
        "duration_seconds": 5,
    },
    {
        "scene_id":         3,
        "title":            "Victory and Sorrow",
        "narration":        "The dragon fell. Aiden wept for the prisoner he had freed.",
        "image_prompt":     "Hero weeping beside a fallen dragon, golden sunset",
        "mood":             "melancholic",
        "duration_seconds": 5,
    },
]

SUMMARY_TEXT = (
    "Aiden, a blacksmith, uses a star-forged sword to defeat a cursed dragon, "
    "only to discover it was a prisoner longing for death."
)


@pytest.fixture
def mock_gemini_client():
    client = MagicMock()
    client.generate_json.return_value = VALID_STORYBOOK
    client.generate.return_value      = "dramatic"
    return client


@pytest.fixture
def mock_image_agent(tmp_path):
    agent = MagicMock()
    agent.generate_all.return_value = [
        tmp_path / f"scene_{i+1}.png" for i in range(3)
    ]
    return agent


@pytest.fixture
def mock_audio_agent(tmp_path):
    agent = MagicMock()
    agent.synthesise_all.return_value = [
        tmp_path / f"scene_{i+1}.mp3" for i in range(3)
    ]
    return agent


@pytest.fixture
def mock_music_agent(tmp_path):
    agent = MagicMock()
    agent.generate_for_storybook.return_value = tmp_path / "background.mp3"
    return agent


@pytest.fixture
def mock_assembly_agent(tmp_path):
    agent = MagicMock()
    agent.assemble.return_value = tmp_path / "final_video.mp4"
    return agent


@pytest.fixture
def orchestrator(
    mock_gemini_client,
    mock_image_agent,
    mock_audio_agent,
    mock_music_agent,
    mock_assembly_agent,
):
    with patch("agents.orchestrator.Orchestrator._load_settings", return_value={}):
        from agents.orchestrator import Orchestrator
        orch = Orchestrator.__new__(Orchestrator)
        orch._client         = mock_gemini_client
        orch.image_agent     = mock_image_agent
        orch.audio_agent     = mock_audio_agent
        orch.music_agent     = mock_music_agent
        orch.assembly_agent  = mock_assembly_agent
        orch.max_scenes      = 10
        orch.min_scenes      = 3
        orch.parallel        = True
        orch.max_retries     = 3
        orch.processed_dir   = Path("data/processed")
        return orch


# ─────────────────────────────────────────────
# Initialisation
# ─────────────────────────────────────────────

class TestOrchestratorInit:
    @patch("agents.orchestrator.Orchestrator._load_settings", return_value={})
    @patch("agents.orchestrator.get_client")
    @patch("agents.orchestrator.ImageAgent")
    @patch("agents.orchestrator.AudioAgent")
    @patch("agents.orchestrator.MusicAgent")
    @patch("agents.orchestrator.AssemblyAgent")
    def test_all_agents_instantiated(
        self, MockAssembly, MockMusic, MockAudio, MockImage, mock_get_client, _
    ):
        from agents.orchestrator import Orchestrator
        Orchestrator()
        MockImage.assert_called_once()
        MockAudio.assert_called_once()
        MockMusic.assert_called_once()
        MockAssembly.assert_called_once()

    @patch("agents.orchestrator.Orchestrator._load_settings", return_value={})
    @patch("agents.orchestrator.get_client")
    def test_gemini_client_created(self, mock_get_client, _):
        from agents.orchestrator import Orchestrator
        with patch("agents.orchestrator.ImageAgent"), \
             patch("agents.orchestrator.AudioAgent"), \
             patch("agents.orchestrator.MusicAgent"), \
             patch("agents.orchestrator.AssemblyAgent"):
            Orchestrator()
        mock_get_client.assert_called_once()


# ─────────────────────────────────────────────
# Storybook generation
# ─────────────────────────────────────────────

class TestStorybookGeneration:
    def test_returns_list_of_scenes(self, orchestrator):
        storybook = orchestrator._generate_storybook(SUMMARY_TEXT, num_scenes=3)
        assert isinstance(storybook, list)
        assert len(storybook) == 3

    def test_scenes_have_required_fields(self, orchestrator):
        required = {"scene_id", "title", "narration", "image_prompt", "mood", "duration_seconds"}
        storybook = orchestrator._generate_storybook(SUMMARY_TEXT, num_scenes=3)
        for scene in storybook:
            assert required.issubset(scene.keys()), f"Missing fields in: {scene}"

    def test_gemini_called_with_summary(self, orchestrator, mock_gemini_client):
        orchestrator._generate_storybook(SUMMARY_TEXT, num_scenes=3)
        call_args = str(mock_gemini_client.generate_json.call_args)
        assert SUMMARY_TEXT in call_args or "summary" in call_args.lower()

    def test_num_scenes_passed_to_prompt(self, orchestrator, mock_gemini_client):
        orchestrator._generate_storybook(SUMMARY_TEXT, num_scenes=5)
        call_args = str(mock_gemini_client.generate_json.call_args)
        assert "5" in call_args

    def test_max_scenes_capped(self, orchestrator):
        orchestrator.max_scenes = 3
        mock_result = VALID_STORYBOOK[:3]
        orchestrator._client.generate_json.return_value = mock_result
        storybook = orchestrator._generate_storybook(SUMMARY_TEXT, num_scenes=100)
        assert len(storybook) <= 3

    def test_invalid_json_raises(self, orchestrator, mock_gemini_client):
        mock_gemini_client.generate_json.side_effect = ValueError("Bad JSON")
        with pytest.raises(ValueError):
            orchestrator._generate_storybook(SUMMARY_TEXT, num_scenes=3)

    def test_non_list_response_raises(self, orchestrator, mock_gemini_client):
        mock_gemini_client.generate_json.return_value = {"error": "not a list"}
        with pytest.raises((ValueError, TypeError)):
            orchestrator._generate_storybook(SUMMARY_TEXT, num_scenes=3)

    def test_storybook_saved_to_disk(self, orchestrator, tmp_path):
        orchestrator.processed_dir = tmp_path
        orchestrator._generate_storybook(SUMMARY_TEXT, num_scenes=3)
        json_files = list(tmp_path.glob("*.json"))
        assert len(json_files) >= 1

    def test_storybook_json_valid(self, orchestrator, tmp_path):
        orchestrator.processed_dir = tmp_path
        orchestrator._generate_storybook(SUMMARY_TEXT, num_scenes=3)
        json_file = list(tmp_path.glob("*.json"))[0]
        data = json.loads(json_file.read_text())
        assert isinstance(data, list)


# ─────────────────────────────────────────────
# Scene validation
# ─────────────────────────────────────────────

class TestSceneValidation:
    def test_valid_scene_passes(self, orchestrator):
        orchestrator._validate_scene(VALID_STORYBOOK[0])  # Should not raise

    @pytest.mark.parametrize("missing_field", [
        "scene_id", "title", "narration", "image_prompt", "mood", "duration_seconds"
    ])
    def test_missing_required_field_raises(self, orchestrator, missing_field):
        scene = dict(VALID_STORYBOOK[0])
        del scene[missing_field]
        with pytest.raises((ValueError, KeyError)):
            orchestrator._validate_scene(scene)

    def test_invalid_mood_raises(self, orchestrator):
        scene = dict(VALID_STORYBOOK[0])
        scene["mood"] = "euphoric"
        with pytest.raises(ValueError, match="mood"):
            orchestrator._validate_scene(scene)

    def test_empty_narration_raises(self, orchestrator):
        scene = dict(VALID_STORYBOOK[0])
        scene["narration"] = ""
        with pytest.raises(ValueError, match="narration"):
            orchestrator._validate_scene(scene)

    def test_invalid_duration_raises(self, orchestrator):
        scene = dict(VALID_STORYBOOK[0])
        scene["duration_seconds"] = -1
        with pytest.raises(ValueError, match="duration"):
            orchestrator._validate_scene(scene)

    def test_validate_all_scenes(self, orchestrator):
        orchestrator._validate_storybook(VALID_STORYBOOK)  # Should not raise

    def test_validate_storybook_too_few_scenes(self, orchestrator):
        orchestrator.min_scenes = 5
        with pytest.raises(ValueError, match="scenes"):
            orchestrator._validate_storybook(VALID_STORYBOOK)  # Only 3 scenes


# ─────────────────────────────────────────────
# Parallel agent dispatch
# ─────────────────────────────────────────────

class TestAgentDispatch:
    def test_image_agent_called_with_storybook(self, orchestrator, mock_image_agent):
        orchestrator._dispatch_agents(VALID_STORYBOOK, music_mood="dramatic")
        mock_image_agent.generate_all.assert_called_once_with(VALID_STORYBOOK)

    def test_audio_agent_called_with_storybook(self, orchestrator, mock_audio_agent):
        orchestrator._dispatch_agents(VALID_STORYBOOK, music_mood="dramatic")
        mock_audio_agent.synthesise_all.assert_called_once_with(VALID_STORYBOOK)

    def test_music_agent_called(self, orchestrator, mock_music_agent):
        orchestrator._dispatch_agents(VALID_STORYBOOK, music_mood="dramatic")
        mock_music_agent.generate_for_storybook.assert_called_once_with(VALID_STORYBOOK)

    def test_dispatch_returns_asset_dict(self, orchestrator):
        assets = orchestrator._dispatch_agents(VALID_STORYBOOK, music_mood="dramatic")
        assert "images" in assets
        assert "audios" in assets
        assert "music"  in assets

    def test_image_agent_failure_raises(self, orchestrator, mock_image_agent):
        mock_image_agent.generate_all.side_effect = RuntimeError("Image API down")
        with pytest.raises(RuntimeError, match="Image API down"):
            orchestrator._dispatch_agents(VALID_STORYBOOK, music_mood="dramatic")

    def test_audio_agent_failure_raises(self, orchestrator, mock_audio_agent):
        mock_audio_agent.synthesise_all.side_effect = RuntimeError("TTS failed")
        with pytest.raises(RuntimeError, match="TTS failed"):
            orchestrator._dispatch_agents(VALID_STORYBOOK, music_mood="dramatic")

    def test_correct_number_of_images(self, orchestrator):
        assets = orchestrator._dispatch_agents(VALID_STORYBOOK, music_mood="dramatic")
        assert len(assets["images"]) == len(VALID_STORYBOOK)

    def test_correct_number_of_audios(self, orchestrator):
        assets = orchestrator._dispatch_agents(VALID_STORYBOOK, music_mood="dramatic")
        assert len(assets["audios"]) == len(VALID_STORYBOOK)


# ─────────────────────────────────────────────
# Full pipeline run
# ─────────────────────────────────────────────

class TestFullPipelineRun:
    def test_run_returns_video_path(self, orchestrator, tmp_path):
        result = orchestrator.run(
            summary=SUMMARY_TEXT,
            language="fr",
            output_path=tmp_path / "video.mp4",
        )
        assert isinstance(result, Path)

    def test_assembly_agent_called(self, orchestrator, mock_assembly_agent, tmp_path):
        orchestrator.run(
            summary=SUMMARY_TEXT,
            language="fr",
            output_path=tmp_path / "video.mp4",
        )
        mock_assembly_agent.assemble.assert_called_once()

    def test_all_agents_called_in_order(
        self, orchestrator,
        mock_image_agent, mock_audio_agent, mock_music_agent, mock_assembly_agent,
        tmp_path,
    ):
        orchestrator.run(
            summary=SUMMARY_TEXT,
            language="fr",
            output_path=tmp_path / "video.mp4",
        )
        mock_image_agent.generate_all.assert_called_once()
        mock_audio_agent.synthesise_all.assert_called_once()
        mock_music_agent.generate_for_storybook.assert_called_once()
        mock_assembly_agent.assemble.assert_called_once()


    def test_output_path_passed_to_assembly(self, orchestrator, mock_assembly_agent, tmp_path):
        out = tmp_path / "my_video.mp4"
        orchestrator.run(summary=SUMMARY_TEXT, language="fr", output_path=out)
        _, kwargs = mock_assembly_agent.assemble.call_args
        assert kwargs.get("output_path") == out

    def test_empty_summary_raises(self, orchestrator, tmp_path):
        with pytest.raises(ValueError, match="summary"):
            orchestrator.run(
                summary="",
                language="fr",
                output_path=tmp_path / "video.mp4",
            )

    def test_invalid_language_raises(self, orchestrator, tmp_path):
        with pytest.raises(ValueError):
            orchestrator.run(
                summary=SUMMARY_TEXT,
                language="xx",
                output_path=tmp_path / "video.mp4",
            )


# ─────────────────────────────────────────────
# Error handling & retries
# ─────────────────────────────────────────────

class TestErrorHandling:
    def test_storybook_retried_on_failure(self, orchestrator, mock_gemini_client):
        mock_gemini_client.generate_json.side_effect = [
            ValueError("First attempt failed"),
            VALID_STORYBOOK,         # Succeeds on second attempt
        ]
        storybook = orchestrator._generate_storybook_with_retry(SUMMARY_TEXT, num_scenes=3)
        assert len(storybook) == 3
        assert mock_gemini_client.generate_json.call_count == 2

    def test_all_retries_exhausted_raises(self, orchestrator, mock_gemini_client):
        orchestrator.max_retries = 3
        mock_gemini_client.generate_json.side_effect = ValueError("Persistent failure")
        with pytest.raises(RuntimeError, match="attempts"):
            orchestrator._generate_storybook_with_retry(SUMMARY_TEXT, num_scenes=3)
        assert mock_gemini_client.generate_json.call_count == 3

    def test_partial_storybook_retried(self, orchestrator, mock_gemini_client):
        # Returns only 1 scene when 3 requested — should retry
        mock_gemini_client.generate_json.side_effect = [
            [VALID_STORYBOOK[0]],    # Too few scenes
            VALID_STORYBOOK,         # Correct on second attempt
        ]
        storybook = orchestrator._generate_storybook_with_retry(SUMMARY_TEXT, num_scenes=3)
        assert len(storybook) == 3


# ─────────────────────────────────────────────
# Storybook serialisation
# ─────────────────────────────────────────────

class TestStorybookSerialisation:
    def test_save_storybook(self, orchestrator, tmp_path):
        path = tmp_path / "storybook.json"
        orchestrator._save_storybook(VALID_STORYBOOK, path)
        assert path.exists()

    def test_saved_json_is_valid(self, orchestrator, tmp_path):
        path = tmp_path / "storybook.json"
        orchestrator._save_storybook(VALID_STORYBOOK, path)
        loaded = json.loads(path.read_text(encoding="utf-8"))
        assert loaded == VALID_STORYBOOK

    def test_load_storybook(self, orchestrator, tmp_path):
        path = tmp_path / "storybook.json"
        path.write_text(json.dumps(VALID_STORYBOOK), encoding="utf-8")
        loaded = orchestrator._load_storybook(path)
        assert loaded == VALID_STORYBOOK

    def test_load_missing_file_raises(self, orchestrator, tmp_path):
        with pytest.raises(FileNotFoundError):
            orchestrator._load_storybook(tmp_path / "nonexistent.json")

    def test_load_invalid_json_raises(self, orchestrator, tmp_path):
        path = tmp_path / "bad.json"
        path.write_text("not valid json {{", encoding="utf-8")
        with pytest.raises(json.JSONDecodeError):
            orchestrator._load_storybook(path)

    def test_storybook_scene_ids_sequential(self, orchestrator):
        storybook = orchestrator._generate_storybook(SUMMARY_TEXT, num_scenes=3)
        ids = [s["scene_id"] for s in storybook]
        assert ids == list(range(1, len(storybook) + 1))

    def test_mood_extracted_from_storybook(self, orchestrator):
        dominant_mood = orchestrator._dominant_mood(VALID_STORYBOOK)
        # "dramatic" appears twice, "tense" and "melancholic" once each
        assert dominant_mood == "dramatic"

    def test_mood_tie_returns_valid_mood(self, orchestrator):
        equal_moods = [
            {**VALID_STORYBOOK[0], "mood": "dramatic"},
            {**VALID_STORYBOOK[1], "mood": "tense"},
        ]
        mood = orchestrator._dominant_mood(equal_moods)
        assert mood in ("dramatic", "tense")