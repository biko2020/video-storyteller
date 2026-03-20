# 🎬 Video Storyteller — Automated Story-to-Video Pipeline

> Transform public domain literature into cinematic short videos using a multi-agent AI orchestration system powered by **Google Gemini**.

[![Python](https://img.shields.io/badge/Python-3.9+-blue?logo=python)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Gemini AI](https://img.shields.io/badge/Powered%20by-Gemini%20AI-orange?logo=google)](https://deepmind.google/technologies/gemini/)
[![Tests](https://img.shields.io/badge/Tests-209%20passing-brightgreen)](#-running-tests)

---

## 📖 Overview

**Video Storyteller** is an end-to-end agentic AI pipeline that automates the entire creative process — from fetching raw story text (e.g., Project Gutenberg) to rendering a fully synchronized, narrated short film.

A team of specialized AI agents handles every stage of production: script extraction, scene breakdown, image generation, voiceover synthesis, background music selection, and final video assembly — all orchestrated intelligently without manual intervention.

---

## 🧠 Agent Architecture

The system follows a **Manager-Worker** pattern where a central orchestrator delegates tasks to specialized agents running in parallel.

```
Orchestrator Agent
       │
       ├──▶  Image Generation Agent   →  Scene visuals
       ├──▶  Narration Agent          →  Voiceover (TTS)
       ├──▶  Music Agent              →  Background score
       └──▶  Assembly Agent           →  Final video render
```

| Agent | Role |
|---|---|
| **Orchestrator** | Parses the story, breaks it into scenes, and coordinates all agents |
| **Image Agent** | Generates high-fidelity visual prompts and scene assets |
| **Narration Agent** | Converts the translated script into emotive voiceovers |
| **Music Agent** | Analyzes story mood to select or generate background scores |
| **Assembly Agent** | Stitches all assets, syncs audio/subtitles, and exports the final MP4 |

---

## 🔄 Pipeline Flow

```
1. Ingestion       →  Fetch raw text (local file, raw string, or Gutenberg URL)
2. Summarization   →  Gemini condenses the plot into a scene-ready narrative
3. Translation     →  Gemini translates the summary to the target language
4. Dispatch        →  Orchestrator generates a JSON storybook and assigns tasks
5. Production      →  Parallel execution: Image + Audio + Music generation
6. Post-Production →  Assembly agent renders the final HD/4K MP4 video
```

---

## 🛠 Tech Stack

| Component | Technology |
|---|---|
| Core LLM | Google Gemini 1.5 Pro / Flash (`google-genai`) |
| Orchestration | Python multi-agent framework |
| Image Generation | Stability AI / Replicate (SDXL) / Google Imagen |
| Text-to-Speech | ElevenLabs / Google TTS / OpenAI TTS |
| Music Generation | MusicGen via Replicate / ElevenLabs |
| Video Processing | FFmpeg / MoviePy |
| Configuration | YAML + `.env` |

---

## 📁 Project Structure

```
video-storyteller/
├── agents/
│   ├── __init__.py
│   ├── orchestrator.py      # Main coordinator agent
│   ├── image_agent.py       # Visual generation
│   ├── audio_agent.py       # Narration / TTS
│   ├── music_agent.py       # Background music
│   └── assembly_agent.py    # Final video assembly (FFmpeg)
│
├── core/
│   ├── __init__.py
│   ├── gemini_client.py     # Gemini SDK wrapper (google-genai)
│   ├── summarizer.py        # Story summarization logic
│   └── translator.py        # Translation logic
│
├── data/
│   ├── input/               # Source texts (.txt, .pdf, .epub)
│   ├── processed/           # Storybook JSON + translated summaries
│   └── output/              # Final rendered videos
│
├── assets/
│   ├── images/              # Generated scene images
│   ├── audio/               # Generated voiceover files
│   └── music/               # Generated background music
│
├── config/
│   └── settings.yaml        # Runtime configuration
│
├── tests/
│   ├── __init__.py
│   ├── test_agents.py
│   ├── test_orchestrator.py
│   ├── test_summarizer.py
│   └── test_translator.py
│
├── main.py                  # Pipeline entry point (CLI)
├── setup.py                 # First-time project bootstrapper
├── conftest.py              # Pytest configuration
├── .env                     # Local secrets (never committed)
├── .env.example             # Environment variable template
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites

Before you begin, make sure you have the following installed:

| Requirement | Version | Link |
|---|---|---|
| Python | 3.9+ | [python.org](https://www.python.org/downloads/) |
| FFmpeg | Any recent | [ffmpeg.org](https://ffmpeg.org/download.html) |
| Git | Any | [git-scm.com](https://git-scm.com/) |

You will also need at least one API key from each category:

| Category | Provider | Where to get it |
|---|---|---|
| **LLM** (required) | Google Gemini | [aistudio.google.com](https://aistudio.google.com/app/apikey) |
| **Image** (pick one) | Stability AI | [platform.stability.ai](https://platform.stability.ai/) |
| | Replicate | [replicate.com](https://replicate.com/) |
| **TTS** (pick one) | ElevenLabs | [elevenlabs.io](https://elevenlabs.io/) |
| | OpenAI | [platform.openai.com](https://platform.openai.com/) |

---

### Step 1 — Clone the repository

```bash
git clone https://github.com/biko2020/video-storyteller.git
cd video-storyteller
```

---

### Step 2 — Create and activate a virtual environment

```bash
python -m venv .venv
```

```bash
# Windows (PowerShell)
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

> You should see `(.venv)` at the start of your terminal prompt. All subsequent commands must be run with this environment active.

---

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

> **Tip:** If you hit a `resolution-too-deep` error, use `pip install -r requirements.txt --no-deps` followed by `pip install -r requirements.txt`.

---

### Step 4 — Configure environment variables

```bash
# macOS / Linux
cp .env.example .env

# Windows (PowerShell)
Copy-Item .env.example .env
```

Open `.env` and fill in your credentials:

```env
# ── Required ──────────────────────────────────
GEMINI_API_KEY=your_gemini_api_key_here

# ── Image generation (pick one) ───────────────
STABILITY_API_KEY=your_stability_key_here
# REPLICATE_API_TOKEN=your_replicate_token_here

# ── Text-to-speech (pick one) ─────────────────
ELEVENLABS_API_KEY=your_elevenlabs_key_here
ELEVENLABS_VOICE_ID=your_voice_id_here
# OPENAI_API_KEY=your_openai_key_here

# ── Pipeline defaults (optional) ──────────────
DEFAULT_LANGUAGE=fr
MAX_SCENES=10
FFMPEG_PATH=ffmpeg
```

> `.env` is listed in `.gitignore` and will **never** be committed to version control.

---

### Step 5 — Run the setup script

```bash
python setup.py
```

This will automatically:
- Create all required `data/` and `assets/` subdirectories
- Add `.gitkeep` files so the empty folders are tracked by Git
- Validate your environment variables
- Verify that FFmpeg is accessible
- Report any missing dependencies

Expected output:

```
🎬  Video Storyteller — Project Setup
════════════════════════════════════════

Python Version          ✓  Python 3.x.x
Project Directories     ✓  data/input, data/processed, data/output ...
                        ✓  assets/images, assets/audio, assets/music
Environment Variables   ✓  GEMINI_API_KEY = AIzaSy…key
                        ⚠  ELEVENLABS_API_KEY — not set (optional)
FFmpeg                  ✓  Found: ffmpeg version 6.1.1
Dependencies            ✓  All core packages installed
```

Fix any `✗` errors before proceeding. `⚠` warnings are for optional providers you don't plan to use.

---

## ▶️ Running the Pipeline

### Basic usage

```bash
python main.py --source data/input/story.txt --lang fr
```

### All available options

| Option | Short | Default | Description |
|---|---|---|---|
| `--source` | `-s` | — | Path to a `.txt`, `.pdf`, or `.epub` file |
| `--text` | `-t` | — | Raw story text passed directly as a string |
| `--gutenberg` | `-g` | — | Project Gutenberg book ID (fetched automatically) |
| `--lang` | `-l` | `fr` | Target language — ISO 639-1 code (e.g. `fr`, `ar`, `en`) |
| `--scenes` | `-n` | `10` | Number of scenes to generate (1–20) |
| `--style` | | `narrative` | Summary style: `narrative` / `bullet` / `screenplay` |
| `--output` | `-o` | auto | Output video file path |
| `--dry-run` | | off | Summarize + translate only — skip video generation |
| `--verbose` | `-v` | off | Enable DEBUG-level logging |

### Examples

```bash
# Local file → French video (default)
python main.py --source data/input/story.txt --lang fr

# Inline text → Arabic, 6 scenes
python main.py --text "A brave knight saved the kingdom." --lang ar --scenes 6

# Fetch Alice in Wonderland from Project Gutenberg → French
python main.py --gutenberg 11 --lang fr

# Preview summary without generating video
python main.py --source data/input/story.txt --lang fr --dry-run

# Screenplay style, custom output, verbose logs
python main.py --source data/input/story.txt --lang en \
  --style screenplay \
  --output data/output/my_film.mp4 \
  --verbose
```

---

## 🧪 Running Tests

```bash
# Run the full test suite (209 tests)
pytest tests/ -v

# Core module tests only
pytest tests/test_summarizer.py tests/test_translator.py -v

# Agent and orchestrator tests only
pytest tests/test_agents.py tests/test_orchestrator.py -v

# With coverage report
pytest tests/ --cov=core --cov=agents --cov-report=term-missing
```

## 🌍 Supported Languages

The pipeline supports **55+ languages** via ISO 639-1 codes:

| Code | Language | Code | Language | Code | Language |
|---|---|---|---|---|---|
| `fr` | French | `ar` | Arabic | `de` | German |
| `en` | English | `es` | Spanish | `zh` | Chinese |
| `pt` | Portuguese | `ja` | Japanese | `ru` | Russian |
| `it` | Italian | `ko` | Korean | `hi` | Hindi |

Full list available in `core/translator.py → SUPPORTED_LANGUAGES`.

---

## 🔧 Configuration Reference

All runtime settings live in `config/settings.yaml`. Sensitive values always stay in `.env`.

| Section | What it controls |
|---|---|
| `api` | Gemini model (Pro vs Flash), temperature, timeout |
| `image` | Provider, resolution (1920×1080), style preset, negative prompt |
| `audio` | TTS provider, voice ID, speaking rate, sample rate |
| `music` | Mood-to-prompt mapping, volume, fade in/out durations |
| `video` | Resolution, FPS, codec (libx264), CRF quality, subtitle styling |
| `pipeline` | Parallel agents toggle, retry count, cleanup after render |

---

## 📄 License

**MIT** © 2025 — Free to use, modify, and distribute.

See the [LICENSE](LICENSE) file for details.

---

## 👤 Author

**Brahim Ait Oufkir** — *Full Stack Developer*

[![Email](https://img.shields.io/badge/Email-aitoufkirbrahimab%40gmail.com-red?logo=gmail)](mailto:aitoufkirbrahimab@gmail.com)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-brahim--ait--oufkir-blue?logo=linkedin)](https://linkedin.com/in/brahim-ait-oufkir)
[![GitHub](https://img.shields.io/badge/GitHub-biko2020-black?logo=github)](https://github.com/biko2020)