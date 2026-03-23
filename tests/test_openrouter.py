"""
test_openrouter.py
Quick diagnostic — run this to verify your OpenRouter connection.
Usage: python test_openrouter.py
"""

import os
import requests
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("OPENROUTER_API_KEY")
if not API_KEY:
    print("❌  OPENROUTER_API_KEY not set in .env")
    exit(1)

print(f"✓  API key found: {API_KEY[:12]}…")

# ── Test 1: list available models ──────────────────────────
print("\n── Checking account / credits ──")
r = requests.get(
    "https://openrouter.ai/api/v1/auth/key",
    headers={"Authorization": f"Bearer {API_KEY}"},
    timeout=10,
)
print(f"Status: {r.status_code}")
print(r.json())

# ── Test 2: minimal chat completion ────────────────────────
MODELS_TO_TEST = [
    "meta-llama/llama-3.3-70b-instruct:free",
    "google/gemini-2.0-flash-001",
    "google/gemini-2.5-flash-preview",
]

for model in MODELS_TO_TEST:
    print(f"\n── Testing model: {model} ──")
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Say hello in one word."}],
        "max_tokens": 10,
        "stream": False,
    }
    r = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={
            "Authorization":  f"Bearer {API_KEY}",
            "Content-Type":   "application/json",
            "HTTP-Referer":   "https://github.com/biko2020/video-storyteller",
            "X-Title":        "Video Storyteller",
        },
        json=payload,
        timeout=30,
    )
    print(f"  Status : {r.status_code}")
    print(f"  Response: {r.text[:300]}")