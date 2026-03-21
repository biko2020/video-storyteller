"""
core/gemini_client.py
─────────────────────────────────────────────────────────────
Centralized wrapper for all Google Gemini API interactions.

Provides:
  - Text generation          (generate)
  - Structured JSON output   (generate_json)
  - Chat / multi-turn        (GeminiChat)
  - File / vision input      (generate_with_file)
  - Token counting           (count_tokens)
  - Retry logic              (exponential back-off)
  - Model selection          (Pro vs Flash)
─────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import json
import logging
import os
import time
from enum import Enum
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types
from google.api_core.exceptions import GoogleAPICallError
from google.genai.errors import ClientError
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────

DEFAULT_MAX_RETRIES = int(os.getenv("MAX_RETRIES", 3))
DEFAULT_RETRY_DELAY = float(os.getenv("RETRY_DELAY_SECONDS", 5))


class GeminiModel(str, Enum):
    """Available Gemini model variants."""
    PRO   = "gemini-2.5-flash"
    FLASH = "gemini-2.5-flash"


# ─────────────────────────────────────────────
# Client
# ─────────────────────────────────────────────

class GeminiClient:
    """
    Thread-safe wrapper around the Google Generative AI SDK.

    Usage
    -----
    >>> client = GeminiClient()
    >>> text = client.generate("Tell me a short story.")
    >>> data = client.generate_json("List 3 fruits.", schema={"fruits": list})
    >>> chat = client.start_chat(system_prompt="You are a helpful assistant.")
    >>> reply = chat.send("Hello!")
    """

    def __init__(
        self,
        api_key:     str | None     = None,
        model:       GeminiModel    = GeminiModel.PRO,
        temperature: float          = 0.7,
        max_tokens:  int            = 2048,
        max_retries: int            = DEFAULT_MAX_RETRIES,
        retry_delay: float          = DEFAULT_RETRY_DELAY,
    ) -> None:
        """
        Parameters
        ----------
        api_key     : Gemini API key. Falls back to GEMINI_API_KEY env var.
        model       : GeminiModel.PRO (quality) or GeminiModel.FLASH (speed).
        temperature : Sampling temperature [0.0 – 1.0].
        max_tokens  : Maximum output tokens per request.
        max_retries : Number of retry attempts on transient errors.
        retry_delay : Base delay in seconds between retries (doubles each attempt).
        """
        resolved_key = api_key or os.getenv("GEMINI_API_KEY")
        if not resolved_key:
            raise EnvironmentError(
                "Gemini API key not found. Set GEMINI_API_KEY in your .env file "
                "or pass it explicitly to GeminiClient()."
            )

        self._sdk            = genai.Client(api_key=resolved_key)
        self.model_name      = model.value if isinstance(model, GeminiModel) else model
        self.temperature     = temperature
        self.max_tokens      = max_tokens
        self.max_retries     = max_retries
        self.retry_delay     = retry_delay
        self._generate_config = types.GenerateContentConfig(
            temperature=self.temperature,
            max_output_tokens=self.max_tokens,
        )

        logger.info("GeminiClient initialised — model: %s", self.model_name)

    # ─────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────

    def generate(
        self,
        prompt:        str,
        system_prompt: str | None = None,
        temperature:   float | None = None,
        max_tokens:    int   | None = None,
    ) -> str:
        """
        Generate a plain-text response for a given prompt.

        Parameters
        ----------
        prompt        : The user prompt.
        system_prompt : Optional system-level instruction prepended to the prompt.
        temperature   : Override the client-level temperature for this call.
        max_tokens    : Override the client-level max_tokens for this call.

        Returns
        -------
        str : The model's text response.
        """
        full_prompt = self._build_prompt(prompt, system_prompt)
        config      = self._build_config(temperature, max_tokens)
        response    = self._call_with_retry(full_prompt, config)
        return self._extract_text(response)

    def generate_json(
        self,
        prompt:        str,
        system_prompt: str | None = None,
        temperature:   float | None = None,
        max_tokens:    int   | None = None,
    ) -> Any:
        """
        Generate a structured JSON response.

        The model is instructed to return only valid JSON.
        Markdown fences (```json ... ```) are stripped automatically.

        Returns
        -------
        Any : Parsed Python object (dict / list).

        Raises
        ------
        ValueError : If the response cannot be parsed as JSON.
        """
        json_system = (
            "You must respond ONLY with valid JSON. "
            "Do not include markdown code fences, explanations, or any text "
            "outside of the JSON structure."
        )
        combined_system = f"{json_system}\n\n{system_prompt}" if system_prompt else json_system

        raw  = self.generate(prompt, system_prompt=combined_system,
                             temperature=temperature, max_tokens=max_tokens)
        clean = self._strip_markdown_fences(raw)

        try:
            return json.loads(clean)
        except json.JSONDecodeError as exc:
            logger.error("JSON parse failed.\nRaw response:\n%s", raw)
            raise ValueError(f"Gemini did not return valid JSON: {exc}") from exc

    def generate_with_file(
        self,
        prompt:      str,
        file_path:   str | Path,
        mime_type:   str | None = None,
        temperature: float | None = None,
        max_tokens:  int   | None = None,
    ) -> str:
        """
        Generate a response using a local file as additional context.
        Supports images, PDFs, audio, and video (as supported by the model).

        Parameters
        ----------
        prompt    : The user prompt accompanying the file.
        file_path : Path to the local file.
        mime_type : MIME type override (auto-detected if None).

        Returns
        -------
        str : The model's text response.
        """
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        resolved_mime = mime_type or self._infer_mime_type(file_path)

        logger.debug("Uploading file: %s (%s)", file_path.name, resolved_mime)
        uploaded = self._sdk.files.upload(
            path=str(file_path),
            config=types.UploadFileConfig(mime_type=resolved_mime),
        )
        config   = self._build_config(temperature, max_tokens)
        contents = [uploaded, prompt]
        response = self._call_with_retry(contents, config)
        return self._extract_text(response)

    def count_tokens(self, prompt: str) -> int:
        """Return the token count for a given prompt string."""
        response = self._sdk.models.count_tokens(
            model=self.model_name,
            contents=prompt,
        )
        return response.total_tokens

    def start_chat(
        self,
        system_prompt: str | None = None,
        history:       list[dict] | None = None,
    ) -> "GeminiChat":
        """
        Open a stateful multi-turn chat session.

        Parameters
        ----------
        system_prompt : Optional system instruction for the session.
        history       : Pre-seeded conversation history
                        (list of {"role": "user"|"model", "parts": [str]} dicts).

        Returns
        -------
        GeminiChat : A stateful chat object with a .send() method.
        """
        return GeminiChat(
            client=self,
            system_prompt=system_prompt,
            history=history or [],
        )

    def switch_model(self, model: GeminiModel) -> None:
        """Hot-swap the underlying Gemini model."""
        self.model_name = model.value
        logger.info("GeminiClient switched to model: %s", self.model_name)

    # ─────────────────────────────────────────
    # Internal helpers
    # ─────────────────────────────────────────

    def _call_with_retry(
        self,
        contents: Any,
        config:   types.GenerateContentConfig,
    ) -> types.GenerateContentResponse:
        """Execute a generation call with exponential back-off retry logic."""
        last_exc: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            try:
                logger.debug("Gemini request — attempt %d/%d", attempt, self.max_retries)
                return self._sdk.models.generate_content(
                    model=self.model_name,
                    contents=contents,
                    config=config,
                )
            except ClientError as exc:
                status = getattr(exc, "status_code", 0)
                if status == 429:
                    wait = self._extract_retry_delay(exc) or self.retry_delay * (2 ** (attempt - 1))
                    logger.warning("Rate limited (429). Waiting %.1fs before retry…", wait)
                    time.sleep(wait)
                    last_exc = exc
                elif status == 503:
                    wait = self.retry_delay * (2 ** (attempt - 1))
                    logger.warning("Service unavailable (503). Retrying in %.1fs…", wait)
                    time.sleep(wait)
                    last_exc = exc
                else:
                    logger.error("Gemini ClientError %s on attempt %d: %s", status, attempt, exc)
                    last_exc = exc
                    break

            except GoogleAPICallError as exc:
                logger.error("Gemini API error on attempt %d: %s", attempt, exc)
                last_exc = exc
                break 

        raise RuntimeError(
            f"Gemini call failed after {self.max_retries} attempts."
        ) from last_exc

    @staticmethod
    def _build_prompt(prompt: str, system_prompt: str | None) -> str:
        """Prepend a system instruction to the user prompt if provided."""
        if system_prompt:
            return f"{system_prompt.strip()}\n\n{prompt.strip()}"
        return prompt.strip()

    @staticmethod
    def _extract_retry_delay(exc: Exception) -> float | None:
        """Parse retryDelay seconds from a 429 error message and add a 2s buffer."""
        import re
        try:
            match = re.search(r"retryDelay.*?(\d+(?:\.\d+)?)s", str(exc))
            if match:
                return float(match.group(1)) + 2
        except Exception:
            pass
        return None

    def _build_config(
        self,
        temperature: float | None,
        max_tokens:  int   | None,
    ) -> types.GenerateContentConfig:
        """Return a config, optionally overriding client-level defaults."""
        if temperature is None and max_tokens is None:
            return self._generate_config
        return types.GenerateContentConfig(
            temperature=temperature if temperature is not None else self.temperature,
            max_output_tokens=max_tokens if max_tokens is not None else self.max_tokens,
        )

    @staticmethod
    def _extract_text(response: types.GenerateContentResponse) -> str:
        """Safely extract the text from a Gemini response object."""
        try:
            return response.text.strip()
        except (AttributeError, ValueError) as exc:
            logger.error("Could not extract text from Gemini response: %s", exc)
            raise RuntimeError("Gemini returned an empty or blocked response.") from exc

    @staticmethod
    def _strip_markdown_fences(text: str) -> str:
        """Remove ```json ... ``` or ``` ... ``` code fences from a string."""
        text = text.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            # Strip opening fence (```json or ```)
            lines = lines[1:] if lines[0].startswith("```") else lines
            # Strip closing fence
            lines = lines[:-1] if lines and lines[-1].strip() == "```" else lines
            text  = "\n".join(lines).strip()
        return text

    @staticmethod
    def _infer_mime_type(path: Path) -> str:
        """Infer MIME type from file extension."""
        mime_map = {
            ".jpg":  "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png":  "image/png",
            ".webp": "image/webp",
            ".gif":  "image/gif",
            ".pdf":  "application/pdf",
            ".mp3":  "audio/mpeg",
            ".wav":  "audio/wav",
            ".mp4":  "video/mp4",
            ".txt":  "text/plain",
        }
        mime = mime_map.get(path.suffix.lower())
        if not mime:
            raise ValueError(
                f"Cannot infer MIME type for '{path.suffix}'. "
                "Pass mime_type explicitly."
            )
        return mime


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
        """
        Send a message in the ongoing conversation.

        Parameters
        ----------
        message : The user's message.

        Returns
        -------
        str : The model's reply.
        """
        # Build contents as full conversation history
        contents = list(self._history)
        if self._system_prompt and not contents:
            # Inject system prompt as the first turn on fresh sessions
            contents.append({"role": "user",  "parts": [self._system_prompt]})
            contents.append({"role": "model", "parts": ["Understood."]})

        contents.append({"role": "user", "parts": [message]})

        response = self._client._call_with_retry(
            contents, self._client._generate_config
        )
        reply = self._client._extract_text(response)

        # Persist to history
        self._history.append({"role": "user",  "parts": [message]})
        self._history.append({"role": "model", "parts": [reply]})

        return reply

    def clear(self) -> None:
        """Reset the conversation history."""
        self._history = []
        logger.debug("GeminiChat history cleared.")

    @property
    def history(self) -> list[dict]:
        """Return a copy of the current conversation history."""
        return list(self._history)

    def __len__(self) -> int:
        """Return the number of turns in the conversation."""
        return len(self._history) // 2

    @staticmethod
    def _extract_retry_delay(exc: Exception) -> float | None:
        """Parse retryDelay seconds from a 429 error response if available."""
        import re
        try:
            msg = str(exc)
            match = re.search(r"retryDelay.*?(\d+(?:\.\d+)?)s", msg)
            if match:
                return float(match.group(1)) + 2   # Add 2s buffer
        except Exception:
            pass
        return None

# ─────────────────────────────────────────────
# Module-level convenience factory
# ─────────────────────────────────────────────

def get_client(
    model:       GeminiModel = GeminiModel.PRO,
    temperature: float       = 0.7,
    max_tokens:  int         = 2048,
) -> GeminiClient:
    """
    Convenience factory — returns a GeminiClient configured from environment variables.

    Usage
    -----
    >>> from core.gemini_client import get_client, GeminiModel
    >>> client = get_client(model=GeminiModel.FLASH)
    >>> print(client.generate("Hello!"))
    """
    return GeminiClient(model=model, temperature=temperature, max_tokens=max_tokens)