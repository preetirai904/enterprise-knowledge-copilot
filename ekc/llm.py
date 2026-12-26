"""Optional LLM over any OpenAI-compatible API (Groq, OpenAI, Ollama...). The app works without one."""
from __future__ import annotations

import logging
import os

import requests

log = logging.getLogger(__name__)


class LLM:
    def __init__(self):
        self.key = os.getenv("LLM_API_KEY") or os.getenv("GROQ_API_KEY")
        self.base = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
        self.model = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")

    @property
    def available(self) -> bool:
        return bool(self.key)

    def complete(self, system: str, user: str) -> str | None:
        """Returns None on any failure so callers can fall back to the rule based path."""
        if not self.available:
            return None
        try:
            res = requests.post(
                f"{self.base}/chat/completions",
                headers={"Authorization": f"Bearer {self.key}"},
                json={"model": self.model, "temperature": 0,
                      "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]},
                timeout=30,
            )
            res.raise_for_status()
            return res.json()["choices"][0]["message"]["content"].strip()
        except (requests.RequestException, KeyError, ValueError) as exc:
            log.warning("LLM call failed: %s", type(exc).__name__)
            return None
