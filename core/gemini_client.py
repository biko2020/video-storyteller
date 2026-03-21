"""
core/gemini_client.py
─────────────────────────────────────────────────────────────
Centralized wrapper for all LLM interactions via OpenRouter.

OpenRouter provides an OpenAI-compatible API that routes to
hundreds of models — including Gemini, Claude, GPT-4, etc.
This replaces the google-genai SDK entirely.

Provides:
  - Text generation          (generate)
  - Structured JSON output   (generate_json)
  - Chat / multi-turn        (GeminiChat)
  - Token counting           (count_tokens — estimated)
  - Retry logic              (exponential back-off)
  - Model selection          (Pro vs Flash)
─────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from enum import Enum
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MAX_RETRIES = int(os.getenv("MAX_RETRIES", 3))
DEFAULT_RETRY_DELAY = float(os.getenv("RETRY_DELAY_SECONDS", 5))


class GeminiModel(str, Enum):
    """
    Available model identifiers on OpenRouter.
    Full list: https://openrouter.ai/models
    """
    PRO   = "google/gemini-2.0-flash-001"   # Confirmed working on OpenRouter
    FLASH = "google/gemini-2.0-flash-001"
    FREE  = "meta-llama/llama-3.3-70b-instruct:free"  # Free fallback

# ─────────────────────────────────────────────
# Client
# ─────────────────────────────────────────────

class GeminiClient:
    """
    LLM wrapper backed by OpenRouter (OpenAI-compatible API).

    Usage
    -----
    >>> client = GeminiClient()
    >>> text = client.generate("Tell me a short story.")
    >>> data = client.generate_json("List 3 fruits.")
    >>> chat = client.start_chat(system_prompt="You are a helpful assistant.")
    >>> reply = chat.send("Hello!")
    """

    def __init__(
        self,
        api_key:     str | None  = None,
        model:       GeminiModel = GeminiModel.PRO,
        temperature: float       = 0.7,
        max_tokens:  int         = 2048,
        max_retries: int         = DEFAULT_MAX_RETRIES,
        retry_delay: float       = DEFAULT_RETRY_DELAY,
    ) -> None:
        resolved_key = api_key or os.getenv("OPENROUTER_API_KEY")
        if not resolved_key:
            raise EnvironmentError(
                "OpenRouter API key not found. "
                "Set OPENROUTER_API_KEY in your .env file."
            )

        self._api_key    = resolved_key
        self.model_name  = model.value if isinstance(model, GeminiModel) else model
        self.temperature = temperature
        self.max_tokens  = max_tokens
        self.max_retries = max_retries
        self.retry_delay = retry_delay

        self._headers = {
            "Authorization":  f"Bearer {self._api_key}",
            "Content-Type":   "application/json",
            "HTTP-Referer":   "https://github.com/biko2020/video-storyteller",
            "X-Title":        "Video Storyteller",
        }

        logger.info("GeminiClient (OpenRouter) initialised — model: %s", self.model_name)

    # ─────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────

    def generate(
        self,
        prompt:        str,
        system_prompt: str | None   = None,
        temperature:   float | None = None,
        max_tokens:    int   | None = None,
    ) -> str:
        """Generate a plain-text response for a given prompt."""
        messages = self._build_messages(prompt, system_prompt)
        response = self._call_with_retry(
            messages    = messages,
            temperature = temperature if temperature is not None else self.temperature,
            max_tokens  = max_tokens  if max_tokens  is not None else self.max_tokens,
        )
        return self._extract_text(response)

    def generate_json(
        self,
        prompt:        str,
        system_prompt: str | None   = None,
        temperature:   float | None = None,
        max_tokens:    int   | None = None,
    ) -> Any:
        """
        Generate a structured JSON response.
        Markdown fences and preamble are stripped automatically.

        Returns
        -------
        Any : Parsed Python object (dict / list).
        """
        json_instruction = (
            "You must respond ONLY with valid JSON. "
            "Do not include markdown code fences, explanations, or any text "
            "outside of the JSON structure. No preamble. JSON only."
        )
        combined = f"{json_instruction}\n\n{system_prompt}" if system_prompt else json_instruction
        raw      = self.generate(
            prompt,
            system_prompt=combined,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        clean = self._strip_markdown_fences(raw)
        try:
            return json.loads(clean)
        except json.JSONDecodeError as exc:
            logger.error("JSON parse failed.\nRaw response:\n%s", raw)
            raise ValueError(f"Model did not return valid JSON: {exc}") from exc

    def generate_with_file(
        self,
        prompt:      str,
        file_path:   str | Path,
        mime_type:   str | None = None,
        temperature: float | None = None,
        max_tokens:  int   | None = None,
    ) -> str:
        """
        Generate a response using a local text file as context.
        Inlines the file content directly into the prompt.
        """
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        content    = file_path.read_text(encoding="utf-8")
        full_prompt = f"{prompt}\n\nFile content:\n{content}"
        return self.generate(full_prompt, temperature=temperature, max_tokens=max_tokens)

    def count_tokens(self, prompt: str) -> int:
        """
        Estimate token count (4 chars per token approximation).
        No API call required.
        """
        return len(prompt) // 4

    def start_chat(
        self,
        system_prompt: str | None   = None,
        history:       list[dict] | None = None,
    ) -> "GeminiChat":
        """Open a stateful multi-turn chat session."""
        return GeminiChat(
            client=self,
            system_prompt=system_prompt,
            history=history or [],
        )

    def switch_model(self, model: GeminiModel) -> None:
        """Hot-swap the model without creating a new client."""
        self.model_name = model.value if isinstance(model, GeminiModel) else model
        logger.info("GeminiClient switched to model: %s", self.model_name)

    # ─────────────────────────────────────────
    # Internal helpers
    # ─────────────────────────────────────────

    def _call_with_retry(
        self,
        messages:    list[dict],
        temperature: float,
        max_tokens:  int,
    ) -> dict:
        """POST to OpenRouter with exponential back-off retry logic."""
        payload = {
            "model":       self.model_name,
            "messages":    messages,
            "temperature": temperature,
            "max_tokens":  max_tokens,
        }
        last_exc: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            try:
                logger.debug("OpenRouter request — model: %s attempt: %d/%d",
                             self.model_name, attempt, self.max_retries)

                response = requests.post(
                    OPENROUTER_BASE_URL,
                    headers=self._headers,
                    json=payload,
                    timeout=120,
                )

                if response.status_code == 429:
                    wait = self._extract_retry_delay(response) or self.retry_delay * (2 ** (attempt - 1))
                    logger.warning("Rate limited (429). Waiting %.1fs before retry…", wait)
                    time.sleep(wait)
                    last_exc = Exception(f"429 rate limited: {response.text}")
                    continue

                if response.status_code in (500, 502, 503, 504):
                    wait = self.retry_delay * (2 ** (attempt - 1))
                    logger.warning("Server error %d. Retrying in %.1fs…",
                                   response.status_code, wait)
                    time.sleep(wait)
                    last_exc = Exception(f"HTTP {response.status_code}: {response.text}")
                    continue

                if not response.ok:
                    logger.error(
                        "OpenRouter HTTP %d — %s",
                        response.status_code, response.text
                    )
                response.raise_for_status()
                return response.json()

            except requests.Timeout as exc:
                wait = self.retry_delay * (2 ** (attempt - 1))
                logger.warning("Request timed out. Retrying in %.1fs…", wait)
                time.sleep(wait)
                last_exc = exc

            except requests.RequestException as exc:
                logger.error("Request error on attempt %d: %s", attempt, exc)
                last_exc = exc
                break

        raise RuntimeError(
            f"OpenRouter call failed after {self.max_retries} attempts."
        ) from last_exc

    @staticmethod
    def _build_messages(prompt: str, system_prompt: str | None) -> list[dict]:
        """Build the OpenAI-format messages list."""
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt.strip()})
        messages.append({"role": "user", "content": prompt.strip()})
        return messages

    @staticmethod
    def _extract_text(response: dict) -> str:
        """Extract text content from an OpenAI-format response dict."""
        try:
            text = response["choices"][0]["message"]["content"]
            if text is None:
                raise ValueError("Model returned null content.")
            return text.strip()
        except (KeyError, IndexError) as exc:
            logger.error("Unexpected response structure: %s", response)
            raise RuntimeError(f"Could not extract text from response: {exc}") from exc

    @staticmethod
    def _strip_markdown_fences(text: str) -> str:
        """Remove ```json ... ``` or ``` ... ``` code fences."""
        text = text.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            lines = lines[1:] if lines[0].startswith("```") else lines
            lines = lines[:-1] if lines and lines[-1].strip() == "```" else lines
            text  = "\n".join(lines).strip()
        return text

    @staticmethod
    def _extract_retry_delay(response: requests.Response) -> float | None:
        """Parse Retry-After header or body delay from a 429 response."""
        retry_after = response.headers.get("Retry-After")
        if retry_after:
            try:
                return float(retry_after) + 2
            except ValueError:
                pass
        try:
            body  = response.json()
            match = re.search(r"retry.*?(\d+(?:\.\d+)?)\s*s", str(body), re.IGNORECASE)
            if match:
                return float(match.group(1)) + 2
        except Exception:
            pass
        return None


# ─────────────────────────────────────────────
# Multi-turn Chat Session
# ─────────────────────────────────────────────

class GeminiChat:
    """
    Stateful multi-turn conversation session backed by GeminiClient.

    Usage
    -----
    >>> chat = client.start_chat(system_prompt="You are a film director.")
    >>> print(chat.send("Give me a dramatic scene idea."))
    >>> print(chat.send("Make it shorter."))
    >>> chat.clear()
    """

    def __init__(
        self,
        client:        GeminiClient,
        system_prompt: str | None,
        history:       list[dict],
    ) -> None:
        self._client        = client
        self._system_prompt = system_prompt
        self._history: list[dict] = list(history)

    def send(self, message: str) -> str:
        """Send a message and return the model's reply."""
        messages = []
        if self._system_prompt:
            messages.append({"role": "system", "content": self._system_prompt})
        messages.extend(self._history)
        messages.append({"role": "user", "content": message})

        response = self._client._call_with_retry(
            messages    = messages,
            temperature = self._client.temperature,
            max_tokens  = self._client.max_tokens,
        )
        reply = self._client._extract_text(response)

        self._history.append({"role": "user",      "content": message})
        self._history.append({"role": "assistant",  "content": reply})
        return reply

    def clear(self) -> None:
        """Reset conversation history."""
        self._history = []
        logger.debug("GeminiChat history cleared.")

    @property
    def history(self) -> list[dict]:
        return list(self._history)

    def __len__(self) -> int:
        return len(self._history) // 2


# ─────────────────────────────────────────────
# Module-level convenience factory
# ─────────────────────────────────────────────

def get_client(
    model:       GeminiModel = GeminiModel.PRO,
    temperature: float       = 0.7,
    max_tokens:  int         = 2048,
) -> GeminiClient:
    """
    Convenience factory — returns a GeminiClient from environment variables.

    Usage
    -----
    >>> from core.gemini_client import get_client, GeminiModel
    >>> client = get_client(model=GeminiModel.FLASH)
    >>> print(client.generate("Hello!"))
    """
    return GeminiClient(model=model, temperature=temperature, max_tokens=max_tokens)