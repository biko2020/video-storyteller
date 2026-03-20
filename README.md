# 🎬 Video Storyteller — Automated Story-to-Video Pipeline

> Transform public domain literature into cinematic short videos using a multi-agent AI orchestration system powered by **Google Gemini**.

[![Python](https://img.shields.io/badge/Python-3.9+-blue?logo=python)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Gemini AI](https://img.shields.io/badge/Powered%20by-Gemini%20AI-orange?logo=google)](https://deepmind.google/technologies/gemini/)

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
1. Ingestion       →  Fetch raw text from public sources (Gutenberg, local files)
2. Refinement      →  Gemini summarizes the plot and translates to the target language
3. Dispatch        →  Orchestrator creates a JSON-based "Storybook" for all agents
4. Production      →  Parallel execution: Image + Audio + Music generation
5. Post-Production →  Assembly agent renders the final HD/4K video
```

---

## 🛠 Tech Stack

| Component | Technology |
|---|---|
| Core LLM | Google Gemini 1.5 Pro / Flash |
| Orchestration | Python Agent Framework |
| Image Generation | Imagen / Stable Diffusion / Midjourney |
| Video Processing | FFmpeg / MoviePy |
| Translation & Summary | Gemini CLI & Python SDK |
| Configuration | YAML + `.env` |

---

## 📁 Project Structure

```
video-storyteller/
├── agents/                  # Individual agent logic
│   ├── __init__.py
│   ├── orchestrator.py      # Main coordinator agent
│   ├── image_agent.py       # Visual generation
│   ├── audio_agent.py       # Narration / TTS
│   ├── music_agent.py       # Background music
│   └── assembly_agent.py    # Final video assembly (FFmpeg / MoviePy)
│
├── core/                    # Shared utility functions
│   ├── __init__.py
│   ├── gemini_client.py     # Gemini CLI/API wrapper
│   ├── summarizer.py        # Story summarization logic
│   └── translator.py        # Translation logic
│
├── data/                    # Data storage
│   ├── input/               # Source texts (Gutenberg, etc.)
│   ├── processed/           # Intermediate summaries and translations
│   └── output/              # Final generated videos
│
├── assets/                  # Temporary agent-generated files
│   ├── images/
│   ├── audio/
│   └── music/
│
├── config/
│   └── settings.yaml        # API keys, prompts, system config
│
├── main.py                  # Pipeline entry point
├── .env                     # Environment variables (not committed)
├── .env.example             # Environment variable template
├── .gitignore
├── requirements.txt         # Python dependencies
├── conftest.py
├── README.md 
└── tests/
    ├── __init__.py
    ├── test_agents.py
    ├── test_orchestrator.py 
    ├── test_summarizer.py
    └── test_translator.py
```

---

## 🚀 Getting Started

### Prerequisites

- Python **3.9+**
- A valid **Gemini API Key** — [Get one here](https://aistudio.google.com/app/apikey)
- **FFmpeg** installed on your system — [Download here](https://ffmpeg.org/download.html)

### Installation

**1. Clone the repository**
```bash
git clone https://github.com/biko2020/video-storyteller.git
cd video-storyteller
```

**2. Create a Virtual Environment**
```bash
# From the project root
python -m venv .venv

# Activate the environment
# On Windows (PowerShell):
.venv\Scripts\activate
# On macOS/Linux:
source .venv/bin/activate
```

**3. Install Python dependencies**
```bash
pip install -r requirements.txt
```

**4. Configure environment variables**
```bash
cp .env.example .env
```

Open `.env` and fill in your credentials:
```env
GEMINI_API_KEY=your_gemini_api_key_here
```

Alternatively, export directly in your shell:
```bash
export GEMINI_API_KEY='your_api_key_here'
```

### Usage

```bash
python main.py --source "path/to/story.txt" --lang "fr"
```

| Argument | Description | Example |
|---|---|---|
| `--source` | Path to the source text file | `data/input/story.txt` |
| `--lang` | Target output language code | `fr`, `en`, `ar` |

---

## 📄 License

**MIT** © 2025 — Free to use, modify, and distribute.

See the [LICENSE](LICENSE) file for details.

---

## 👤 Author

**Brahim Ait Oufkir**
*Full Stack Developer*

[![Email](https://img.shields.io/badge/Email-aitoufkirbrahimab%40gmail.com-red?logo=gmail)](mailto:aitoufkirbrahimab@gmail.com)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-brahim--ait--oufkir-blue?logo=linkedin)](https://linkedin.com/in/brahim-ait-oufkir)
[![GitHub](https://img.shields.io/badge/GitHub-biko2020-black?logo=github)](https://github.com/biko2020)