"""
setup.py
─────────────────────────────────────────────────────────────
First-time project setup script.

Run once after cloning the repository:
    python setup.py

What it does:
  - Creates all required data/ and assets/ directories
  - Creates .env from .env.example if .env doesn't exist
  - Verifies that required environment variables are set
  - Checks that FFmpeg is installed and accessible
  - Validates the Python version
─────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def _ok(msg: str)   -> None: print(f"  \033[32m✓\033[0m  {msg}")
def _warn(msg: str) -> None: print(f"  \033[33m⚠\033[0m  {msg}")
def _err(msg: str)  -> None: print(f"  \033[31m✗\033[0m  {msg}")
def _info(msg: str) -> None: print(f"  \033[36m→\033[0m  {msg}")
def _section(title: str) -> None:
    print(f"\n\033[1m{title}\033[0m")
    print("─" * 40)


# ─────────────────────────────────────────────
# Checks
# ─────────────────────────────────────────────

def check_python_version() -> bool:
    _section("Python Version")
    major, minor = sys.version_info[:2]
    version_str  = f"{major}.{minor}.{sys.version_info[2]}"
    if (major, minor) < (3, 9):
        _err(f"Python {version_str} detected. Python 3.9+ is required.")
        return False
    _ok(f"Python {version_str}")
    return True


def create_directories() -> None:
    _section("Project Directories")
    dirs = [
        Path("data/input"),
        Path("data/processed"),
        Path("data/output"),
        Path("assets/images"),
        Path("assets/audio"),
        Path("assets/music"),
        Path("logs"),
        Path("config"),
    ]
    for d in dirs:
        if d.exists():
            _ok(f"{d}  [already exists]")
        else:
            d.mkdir(parents=True, exist_ok=True)
            _ok(f"{d}  [created]")

        # Add .gitkeep so Git tracks the empty folder
        gitkeep = d / ".gitkeep"
        if not gitkeep.exists():
            gitkeep.touch()


def setup_env_file() -> None:
    _section(".env Configuration")
    env_path     = Path(".env")
    example_path = Path(".env.example")

    if env_path.exists():
        _ok(".env already exists — skipping.")
        return

    if example_path.exists():
        shutil.copy(example_path, env_path)
        _ok(".env created from .env.example")
        _warn("Open .env and fill in your API keys before running the pipeline.")
    else:
        _warn(".env.example not found. Creating a minimal .env template.")
        env_path.write_text(
            "GEMINI_API_KEY=\n"
            "ELEVENLABS_API_KEY=\n"
            "STABILITY_API_KEY=\n"
            "DEFAULT_LANGUAGE=fr\n"
            "MAX_SCENES=10\n"
            "FFMPEG_PATH=ffmpeg\n",
            encoding="utf-8",
        )
        _warn("Open .env and fill in your API keys before running the pipeline.")


def check_env_variables() -> None:
    _section("Environment Variables")
    from dotenv import load_dotenv
    load_dotenv()

    required = {"OPENROUTER_API_KEY": "Required for all AI operations (LLM via OpenRouter)"}
    optional = {
        "ELEVENLABS_API_KEY": "Required for ElevenLabs TTS",
        "STABILITY_API_KEY":  "Required for Stability AI image generation",
        "REPLICATE_API_TOKEN":"Required for Replicate (SDXL / MusicGen)",
        "OPENAI_API_KEY":     "Required for OpenAI TTS",
    }

    all_good = True
    for key, desc in required.items():
        value = os.getenv(key)
        if not value:
            _err(f"{key} — NOT SET  ({desc})")
            all_good = False
        else:
            masked = value[:6] + "…" + value[-4:] if len(value) > 12 else "****"
            _ok(f"{key} = {masked}")

    for key, desc in optional.items():
        value = os.getenv(key)
        if not value:
            _warn(f"{key} — not set  ({desc})")
        else:
            masked = value[:6] + "…" + value[-4:] if len(value) > 12 else "****"
            _ok(f"{key} = {masked}")

    if not all_good:
        _info("Set missing keys in your .env file and re-run setup.py")


def check_ffmpeg() -> None:
    _section("FFmpeg")
    ffmpeg_path = os.getenv("FFMPEG_PATH", "ffmpeg")

    # Try the configured path first, then fall back to PATH
    for candidate in [ffmpeg_path, "ffmpeg"]:
        found = shutil.which(candidate)
        if found:
            try:
                result = subprocess.run(
                    [found, "-version"],
                    capture_output=True, text=True, timeout=5
                )
                version_line = result.stdout.splitlines()[0] if result.stdout else "unknown"
                _ok(f"Found at: {found}")
                _ok(f"Version:  {version_line}")
                return
            except (subprocess.TimeoutExpired, OSError):
                continue

    _err("FFmpeg not found.")
    _info("Install FFmpeg:")
    if platform.system() == "Windows":
        _info("  winget install ffmpeg")
        _info("  Or download from: https://ffmpeg.org/download.html")
    elif platform.system() == "Darwin":
        _info("  brew install ffmpeg")
    else:
        _info("  sudo apt install ffmpeg")


def check_dependencies() -> None:
    _section("Python Dependencies")
    packages = [
        ("google.genai",       "google-genai"),
        ("yaml",               "pyyaml"),
        ("dotenv",             "python-dotenv"),
        ("click",              "click"),
        ("rich",               "rich"),
        ("requests",           "requests"),
        ("PIL",                "Pillow"),
    ]
    missing = []
    for module, package in packages:
        try:
            __import__(module)
            _ok(package)
        except ImportError:
            _err(f"{package}  — NOT INSTALLED")
            missing.append(package)

    if missing:
        _info(f"Install missing packages: pip install {' '.join(missing)}")
        _info("Or install everything:      pip install -r requirements.txt")


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────

def main() -> None:
    print("\n\033[1m🎬  Video Storyteller — Project Setup\033[0m")
    print("=" * 40)

    ok = check_python_version()
    if not ok:
        sys.exit(1)

    create_directories()
    setup_env_file()
    check_env_variables()
    check_ffmpeg()
    check_dependencies()

    print("\n" + "=" * 40)
    print("\033[1mSetup complete.\033[0m")
    print("\nNext steps:")
    print("  1. Fill in your API keys in .env")
    print("  2. pip install -r requirements.txt")
    print("  3. python main.py --source data/input/story.txt --lang fr")
    print()


if __name__ == "__main__":
    main()