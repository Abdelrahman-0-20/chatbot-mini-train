"""Tests for the OPTIONAL external mode (keys + OpenRouter client).

These run OFFLINE: the HTTP layer is mocked, never really called.
"""

import json

import pytest

from mygpt.external_keys import (
    DEFAULT_KEYS_FILE,
    ask_have_key_prompt,
    choose_key,
    get_openrouter_key,
    load_keys,
    resolve_key,
)
from mygpt.openrouter_client import OpenRouterClient, OpenRouterError


# ---------------------------------------------------------------------------
# load_keys
# ---------------------------------------------------------------------------


def test_load_keys_missing_file_returns_empty(tmp_path):
    keys = load_keys(tmp_path / "nope.json")
    assert keys == []


def test_load_keys_parses_list(tmp_path):
    p = tmp_path / "keys.json"
    p.write_text(json.dumps([{"provider": "openrouter", "key": "sk-x"}]),
                 encoding="utf-8")
    keys = load_keys(p)
    assert len(keys) == 1
    assert keys[0]["key"] == "sk-x"


def test_load_keys_ignores_entries_without_key(tmp_path):
    p = tmp_path / "keys.json"
    p.write_text(json.dumps([{"provider": "openrouter", "name": "x"},
                             {"provider": "openrouter", "key": "sk-ok"}]),
                 encoding="utf-8")
    keys = load_keys(p)
    assert len(keys) == 1
    assert keys[0]["key"] == "sk-ok"


def test_load_keys_bad_json_is_empty(tmp_path):
    p = tmp_path / "keys.json"
    p.write_text("not json at all", encoding="utf-8")
    assert load_keys(p) == []


def test_load_keys_bad_shape_is_empty(tmp_path):
    p = tmp_path / "keys.json"
    p.write_text(json.dumps({"provider": "openrouter"}), encoding="utf-8")
    assert load_keys(p) == []


# ---------------------------------------------------------------------------
# get_openrouter_key / choose_key
# ---------------------------------------------------------------------------


def test_get_openrouter_key_prefers_openrouter():
    keys = [
        {"provider": "other", "key": "a"},
        {"provider": "openrouter", "key": "b"},
    ]
    assert get_openrouter_key(keys)["key"] == "b"


def test_choose_key_single_picks_it(monkeypatch, capsys):
    keys = [{"provider": "openrouter", "name": "only", "key": "sk-1"}]
    chosen = choose_key(keys)
    assert chosen["key"] == "sk-1"
    assert "only" in capsys.readouterr().out


def test_choose_key_empty_returns_none(monkeypatch, capsys):
    assert choose_key([]) is None


# ---------------------------------------------------------------------------
# The [yes/no/skip] prompt
# ---------------------------------------------------------------------------


def test_prompt_yes(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _: "yes")
    assert ask_have_key_prompt() == "yes"


def test_prompt_no(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _: "no")
    assert ask_have_key_prompt() == "no"


def test_prompt_skip(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _: "skip")
    assert ask_have_key_prompt() == "skip"


def test_prompt_retries_on_garbage(monkeypatch):
    answers = iter(["banana", "yEs"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    assert ask_have_key_prompt() == "yes"


def test_resolve_key_no_uses_local(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _: "no")
    assert resolve_key(prompt=True) is None


def test_resolve_key_skip_uses_local(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _: "skip")
    assert resolve_key(prompt=True) is None


def test_resolve_key_yes_without_file_returns_none(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda _: "yes")
    monkeypatch.setattr("mygpt.external_keys.DEFAULT_KEYS_FILE",
                        tmp_path / "missing.json")
    assert resolve_key(prompt=True) is None
    assert "keys.json" in capsys.readouterr().out


def test_resolve_key_yes_with_key(tmp_path, monkeypatch):
    p = tmp_path / "keys.json"
    p.write_text(json.dumps([{"provider": "openrouter", "key": "sk-ok"}]),
                 encoding="utf-8")
    monkeypatch.setattr("builtins.input", lambda _: "yes")
    monkeypatch.setattr("mygpt.external_keys.DEFAULT_KEYS_FILE", p)
    key = resolve_key(prompt=True)
    assert key is not None and key["key"] == "sk-ok"


# ---------------------------------------------------------------------------
# OpenRouterClient (mock HTTP — NO network)
# ---------------------------------------------------------------------------


def test_client_rejects_empty_key():
    with pytest.raises(OpenRouterError):
        OpenRouterClient("")


def test_client_chat_mocked_ok(monkeypatch):
    recorded = {}

    class FakeResp:
        def read(self):
            return json.dumps(
                {"choices": [{"message": {"content": "hello from mock"}}]}
            ).encode("utf-8")

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout):  # noqa: A002 (matches stdlib name)
        recorded["url"] = req.full_url
        recorded["headers"] = req.headers
        return FakeResp()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    client = OpenRouterClient("sk-test-123", model="openai/gpt-4o-mini")
    reply = client.chat([{"role": "user", "content": "hi"}])
    assert reply == "hello from mock"
    assert recorded["url"] == "https://openrouter.ai/api/v1/chat/completions"
    assert recorded["headers"]["Authorization"] == "Bearer sk-test-123"


def test_client_chat_http_error(monkeypatch):
    import urllib.error

    def boom(req, timeout):  # noqa: A002
        raise urllib.error.HTTPError(
            "http://x", 401, "Unauthorized", {}, None)

    monkeypatch.setattr("urllib.request.urlopen", boom)
    client = OpenRouterClient("sk-bad")
    with pytest.raises(OpenRouterError, match="401"):
        client.chat([{"role": "user", "content": "hi"}])


def test_client_chat_bad_shape(monkeypatch):
    import urllib.error

    class FakeResp:
        def read(self):
            return json.dumps({"no": "choices"}).encode("utf-8")

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda req, timeout: FakeResp(),  # noqa: A002
    )
    client = OpenRouterClient("sk-test")
    with pytest.raises(OpenRouterError, match="unexpected"):
        client.chat([{"role": "user", "content": "hi"}])