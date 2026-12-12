"""Optional LLM wrapper with strict no-API-key fallback exception."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request


class LLMUnavailable(RuntimeError):
    """Raised when no LLM API key is configured or the API request fails."""


def complete(prompt: str, system: str = "") -> str:
    """Call an OpenAI-compatible or Gemini API if configured; else raise LLMUnavailable."""
    openai_key = os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY")
    gemini_key = os.getenv("GEMINI_API_KEY")

    if openai_key:
        model = os.getenv("LLM_MODEL", "gpt-4o-mini")
        base_url = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system or "You are a concise security analyst."},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.2,
            "max_tokens": 220,
        }
        req = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {openai_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return str(data["choices"][0]["message"]["content"]).strip()
        except (urllib.error.URLError, KeyError, IndexError, TimeoutError, ValueError) as exc:
            raise LLMUnavailable(f"OpenAI-compatible request failed: {exc}") from exc

    if gemini_key:
        model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={gemini_key}"
        full_prompt = f"{system}\n\n{prompt}".strip() if system else prompt
        payload = {"contents": [{"parts": [{"text": full_prompt}]}]}
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return str(data["candidates"][0]["content"]["parts"][0]["text"]).strip()
        except (urllib.error.URLError, KeyError, IndexError, TimeoutError, ValueError) as exc:
            raise LLMUnavailable(f"Gemini request failed: {exc}") from exc

    raise LLMUnavailable("No OPENAI_API_KEY, LLM_API_KEY, or GEMINI_API_KEY configured.")
