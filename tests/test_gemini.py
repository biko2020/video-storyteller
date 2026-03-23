"""
test_gemini.py — run this to isolate the Gemini API issue.
Usage: python test_gemini.py
"""
import os
from dotenv import load_dotenv
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
print(f"API key: {api_key[:12]}…" if api_key else "❌ GEMINI_API_KEY not set")

from google import genai
from google.genai import types

client = genai.Client(api_key=api_key)

models_to_test = [
    "gemini-2.0-flash",
    "gemini-2.0-flash-001",
    "gemini-1.5-flash",
]

for model in models_to_test:
    print(f"\n── Testing: {model} ──")
    try:
        response = client.models.generate_content(
            model=model,
            contents="Say hello in one word.",
            config=types.GenerateContentConfig(
                temperature=0.7,
                max_output_tokens=10,
            ),
        )
        print(f"  ✓  Response: {response.text.strip()}")
    except Exception as exc:
        print(f"  ✗  {type(exc).__name__}: {exc}")