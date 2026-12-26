"""Optional LLM over any OpenAI-compatible API (Groq, OpenAI, Ollama...). The app works without one."""
from __future__ import annotations

import logging
import os
import re
import time

import requests

log = logging.getLogger(__name__)


def _retry_after(res) -> float | None:
    """Seconds to wait before retrying a 429, if the provider says it is short (at most 8 s)."""
    hint = res.headers.get("retry-after") or ""
    match = re.search(r"try again in ([\d.]+)s", res.text) if not hint else None
    try:
        seconds = float(hint or (match.group(1) if match else "nan"))
    except ValueError:
        return None
    return seconds if 0 <= seconds <= 8 else None


class LLM:
    def __init__(self):
        self.key = os.getenv("LLM_API_KEY") or os.getenv("GROQ_API_KEY")
        self.base = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
        # Groq shut down llama-3.3-70b-versatile on 16 Aug 2026; gpt-oss-120b is its recommended replacement.
        self.model = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
        self.last_error: str | None = None  # shown in the UI so a broken key or model is not silent

    @property
    def available(self) -> bool:
        return bool(self.key)

    def complete(self, system: str, user: str) -> str | None:
        """Returns None on any failure so callers can fall back to the rule based path."""
        if not self.available:
            return None
        body = {"model": self.model, "temperature": 0,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if "gpt-oss" in self.model:
            body["reasoning_effort"] = "low"  # short internal reasoning keeps answers fast
        try:
            for attempt in range(2):
                res = requests.post(f"{self.base}/chat/completions", headers={"Authorization": f"Bearer {self.key}"},
                                    json=body, timeout=30)
                wait = _retry_after(res) if res.status_code == 429 and attempt == 0 else None
                if wait is None:
                    break
                time.sleep(wait)  # free tiers rate-limit per minute; one short retry often succeeds
            if res.status_code >= 400:
                self.last_error = f"HTTP {res.status_code}: {res.text[:160]}"
                log.warning("LLM call failed: %s", self.last_error)
                return None
            content = (res.json()["choices"][0]["message"].get("content") or "").strip()
            self.last_error = None if content else "empty reply"
            return content or None
        except (requests.RequestException, KeyError, ValueError, IndexError) as exc:
            self.last_error = type(exc).__name__
            log.warning("LLM call failed: %s", self.last_error)
            return None
