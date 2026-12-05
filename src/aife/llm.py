"""Teacher LLM client: deterministic Gemini calls with a response cache, resume and a spend cap."""

from __future__ import annotations

import hashlib
import json
import logging
import random
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from threading import Lock
from typing import Any

from pydantic import BaseModel, ValidationError

log = logging.getLogger(__name__)

#: (prompt, JSON schema) -> (response text, input tokens, output tokens)
Generate = Callable[[str, dict[str, Any]], tuple[str, int, int]]


class BudgetExceededError(RuntimeError):
    """Raised when the next call would push estimated spend past the configured cap."""


@dataclass(frozen=True)
class LLMConfig:
    model: str = "gemini-2.0-flash-001"
    temperature: float = 0.0
    top_k: int = 1
    usd_per_million_input: float = 0.10
    usd_per_million_output: float = 0.40
    budget_usd: float = 25.0
    workers: int = 8
    retries: int = 5
    offline: bool = False


def prompt(name: str) -> str:
    """Load a prompt file shipped in ``aife/prompts``."""
    return resources.files("aife.prompts").joinpath(f"{name}.txt").read_text(encoding="utf-8")


def gemini(config: LLMConfig) -> Generate:
    """Build a Gemini caller with the paper's decoding settings (section 4.2.1, Appendix C).

    Credentials come from the environment, as read by ``google-genai``: ``GOOGLE_API_KEY`` for the
    Gemini API, or ``GOOGLE_GENAI_USE_VERTEXAI=true`` with ``GOOGLE_CLOUD_PROJECT`` for Vertex AI.
    """
    from google import genai
    from google.genai import types

    client = genai.Client()
    off = [
        types.SafetySetting(category=c, threshold=types.HarmBlockThreshold.BLOCK_NONE)
        for c in (
            types.HarmCategory.HARM_CATEGORY_HARASSMENT,
            types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
            types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
            types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
        )
    ]

    def call(text: str, schema: dict[str, Any]) -> tuple[str, int, int]:
        response = client.models.generate_content(
            model=config.model,
            contents=text,
            config=types.GenerateContentConfig(
                temperature=config.temperature,
                top_k=config.top_k,
                safety_settings=off,
                response_mime_type="application/json",
                response_json_schema=schema,
            ),
        )
        usage = response.usage_metadata
        return (
            response.text or "",
            (usage.prompt_token_count or 0) if usage else 0,
            (usage.candidates_token_count or 0) if usage else 0,
        )

    return call


@dataclass
class Teacher:
    """Runs prompts through a model; every validated response is appended to ``cache`` at once.

    The cache doubles as the checkpoint (a rerun skips everything already answered) and as the
    replay fixture (``offline=True`` answers only from the cache and never calls the model).
    """

    config: LLMConfig
    cache: Path
    generate: Generate | None = None
    spent_usd: float = 0.0
    _answers: dict[str, dict[str, Any]] = field(default_factory=dict)
    _lock: Lock = field(default_factory=Lock)

    def __post_init__(self) -> None:
        if self.cache.exists():
            for line in self.cache.read_text(encoding="utf-8").splitlines():
                record = json.loads(line)
                self._answers[record["key"]] = record["response"]

    def key(self, text: str) -> str:
        return hashlib.sha256(f"{self.config.model}\n{text}".encode()).hexdigest()

    def estimate_usd(self, texts: Iterable[str], output_tokens: int = 300) -> float:
        """Price uncached prompts at four characters per token."""
        todo = [t for t in texts if self.key(t) not in self._answers]
        tokens_in = sum(len(t) for t in todo) / 4
        return (
            tokens_in * self.config.usd_per_million_input
            + len(todo) * output_tokens * self.config.usd_per_million_output
        ) / 1e6

    def ask(self, text: str, schema: type[BaseModel]) -> BaseModel | None:
        """Return a validated answer, or ``None`` when every attempt fails validation."""
        key = self.key(text)
        if key in self._answers:
            return schema.model_validate(self._answers[key])
        if self.config.offline:
            raise KeyError(f"no cached response for prompt {key[:12]} under model {self.config.model}")
        if self.generate is None:
            self.generate = gemini(self.config)
        for attempt in range(self.config.retries):
            if self.spent_usd >= self.config.budget_usd:
                raise BudgetExceededError(f"spent ${self.spent_usd:.2f} of ${self.config.budget_usd}")
            try:
                raw, tokens_in, tokens_out = self.generate(text, schema.model_json_schema(by_alias=True))
                with self._lock:
                    self.spent_usd += (
                        tokens_in * self.config.usd_per_million_input + tokens_out * self.config.usd_per_million_output
                    ) / 1e6
                answer = schema.model_validate_json(raw)
            except ValidationError as error:
                log.warning("invalid response (attempt %d): %s", attempt + 1, error)
                continue
            except Exception as error:  # transport errors, quota, blocked candidates
                log.warning("call failed (attempt %d): %s", attempt + 1, error)
                time.sleep(min(60.0, 2.0**attempt) * (0.5 + random.random()))
                continue
            response = answer.model_dump(by_alias=True)
            record = {"key": key, "model": self.config.model, "response": response}
            with self._lock:
                self._answers[key] = response
                with self.cache.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            return answer
        return None

    def ask_all(self, texts: list[str], schema: type[BaseModel]) -> list[BaseModel | None]:
        """Answer prompts concurrently, keeping input order."""
        with ThreadPoolExecutor(self.config.workers) as pool:
            return list(pool.map(lambda t: self.ask(t, schema), texts))
