"""Thin client wrapper around Ollama's /api/chat endpoint."""
from __future__ import annotations

from typing import List, Mapping

import httpx


class LLMError(RuntimeError):
    """Raised when the upstream LLM service fails."""


class LLMClient:
    def __init__(self, base_url: str, model: str, timeout: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def chat(self, messages: List[Mapping[str, str]]) -> str:
        url = f"{self.base_url}/api/chat"
        payload = {"model": self.model, "messages": list(messages), "stream": False}
        try:
            resp = httpx.post(url, json=payload, timeout=self.timeout)
            resp.raise_for_status()
        except httpx.HTTPError as e:
            raise LLMError(f"LLM request failed: {e}") from e

        data = resp.json()
        try:
            return data["message"]["content"]
        except (KeyError, TypeError) as e:
            raise LLMError(f"Unexpected LLM response: {data!r}") from e

    def has_model(self) -> bool:
        """Return True if the configured model is already present locally."""
        try:
            resp = httpx.get(f"{self.base_url}/api/tags", timeout=10)
            resp.raise_for_status()
        except httpx.HTTPError:
            return False
        names = {m.get("name", "") for m in resp.json().get("models", [])}
        return self.model in names or f"{self.model}:latest" in names

    def pull_model(self) -> None:
        """Pull the model from the Ollama registry, streaming progress to stdout."""
        url = f"{self.base_url}/api/pull"
        try:
            with httpx.stream(
                "POST", url, json={"name": self.model, "stream": True}, timeout=None
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if line:
                        print(f"[pull] {line}", flush=True)
        except httpx.HTTPError as e:
            raise LLMError(f"Failed to pull model {self.model!r}: {e}") from e
