"""MYGPT — minimal OpenRouter chat client (OPTIONAL external mode).

Uses ONLY Python's standard library (urllib) so you need to install
nothing extra. Talks to https://openrouter.ai/api/v1/chat/completions,
which is an OpenAI-compatible endpoint.

This is the ONE place a real online LLM is reached. It is optional and
clearly separated: the hand-built MYGPT training/inference code never
touches this module.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request

API_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-4o-mini"   # cheap + available on OpenRouter free


class OpenRouterError(Exception):
    """Wraps HTTP/auth/parse failures with human-readable messages."""


class OpenRouterClient:
    """Tiny chat client. chat() -> the model's reply text."""

    def __init__(self, api_key: str, model: str = DEFAULT_MODEL,
                 site_url: str = "", site_name: str = ""):
        if not api_key or not isinstance(api_key, str) or " " in api_key.strip():
            raise OpenRouterError("empty/invalid api key")
        self.api_key = api_key.strip()
        self.model = model or DEFAULT_MODEL
        self.site_url = site_url
        self.site_name = site_name

    def chat(self, messages: list, *, max_tokens: int = 400,
             temperature: float = 0.7) -> str:
        """messages: [{"role": "user"|"assistant"|"system", "content": str}]"""
        body = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        req = urllib.request.Request(
            API_URL,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": self.site_url,
                "X-Title": self.site_name or "MYGPT",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:300]
            raise OpenRouterError(
                f"HTTP {exc.code} from OpenRouter: {detail}") from exc
        except urllib.error.URLError as exc:
            raise OpenRouterError(
                f"network error (offline? no internet?): {exc.reason}") from exc
        try:
            return payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise OpenRouterError(
                f"unexpected response shape: {str(payload)[:200]}") from exc


def interactive(client, messages: list = None) -> None:
    """A tiny REPL for the launcher: user <-> OpenRouter client."""
    conv = messages if messages is not None else []
    while True:
        try:
            q = input("You     > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if q.lower() in {"exit", "quit", "q", "bye"} or not q:
            break
        conv.append({"role": "user", "content": q})
        print("OpenAI  > ", end="", flush=True)
        reply = client.chat(conv)
        conv.append({"role": "assistant", "content": reply})
        print(reply)
        print("-" * 70)


if __name__ == "__main__":
    print("run via:  python chat_ext.py")