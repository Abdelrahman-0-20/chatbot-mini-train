"""Tests for Phase 19 — chatbot mode (phase19/test_chat.py).

Run:  python -m pytest phase19 -q
"""

from __future__ import annotations

import pytest

from phase19.prompt_format import ChatFormatter, default_markers
from phase19.conversation import Conversation


def enc(s, vocab="abcdefghijklmnopqrstuvwxyz \n:ABCDEFGHIJKLMNOPQRSTUVWXYZ!"):
    return sum(1 for c in s if c in vocab)


def make_conv(max_context=64, encode_len=None, system="You are MYGPT."):
    fmt = ChatFormatter({
        "system": "<SYSTEM>\n",
        "user": "\n<USER>\n",
        "assistant": "\n<ASSISTANT>\n",
    })
    return Conversation(system, fmt, encode_len or enc, max_context)


class TestFormatter:
    def test_brief_example_exactly(self):
        fmt = ChatFormatter({
            "system": "<SYSTEM>\n",
            "user": "\n<USER>\n",
            "assistant": "\n<ASSISTANT>\n",
        })
        # add a trailing newline to the assistant text like the brief's
        out = fmt.render([
            ("system", "You are MyGPT."),
            ("user", "Hello"),
            ("assistant", "Hello! How can I help?"),
        ])
        assert out == ("<SYSTEM>\nYou are MyGPT."
                       "\n<USER>\nHello"
                       "\n<ASSISTANT>\nHello! How can I help?")

    def test_formatter_renders_in_given_order(self):
        """The FORMATTER is a dumb renderer (order-preserving); the
        Conversation object is what enforces 'system first'."""
        fmt = ChatFormatter({"system": "S:", "user": "U:", "assistant": "A:"})
        out = fmt.render([("user", "hi"), ("assistant", "yo")])
        assert out == "U:hiA:yo"

    def test_conversation_enforces_system_first(self):
        c = make_conv(max_context=10_000)
        c.add("assistant", "yo")
        c.add("user", "hi")
        prompt = c.render(max_tokens=10_000)
        assert prompt.startswith("<SYSTEM>\nYou are MYGPT.")

    def test_unknown_role_rejected(self):
        fmt = ChatFormatter({"system": "S:", "user": "U:", "assistant": "A:"})
        with pytest.raises(ValueError, match="unknown role"):
            fmt.render([("system", "x"), ("hacker", "y")])

    def test_missing_marker_rejected(self):
        with pytest.raises(ValueError, match="markers"):
            ChatFormatter({"system": "S:", "user": "U:"})

    def test_default_markers_adapt_to_vocab(self):
        tag_vocab = {c: i for i, c in enumerate("<>:\nSYSTEMUSERASSISTANT")}
        m1 = default_markers(tag_vocab)
        assert "<SYSTEM>" in m1["system"]          # angle tags possible

        no_tags = {c: i for i, c in enumerate("\n:ABCDE")}
        m2 = default_markers(no_tags)
        assert "<" not in m2["user"]               # labels instead
        assert m2["user"] == "\nUSER:\n"

        minimal = {c: i for i, c in enumerate("AB")}   # no \n, no ':'
        m3 = default_markers(minimal)
        assert "<" not in m3 and ":" not in m3 and "\n" not in m3["user"]


class TestConversation:
    def test_history_and_render(self):
        c = make_conv(max_context=10_000)          # big -> no truncation
        c.add_user("Hello")
        c.add_assistant("Hi there")
        c.add_user("How are you?")
        text = c.render(max_tokens=10_000)
        assert text.count("<USER>") == 2
        assert text.count("<ASSISTANT>") == 1
        assert "<SYSTEM>" in text

    def test_system_prompt_kept_under_load(self):
        c = make_conv(max_context=40, encode_len=enc)
        for i in range(30):
            c.add_user("message number " + str(i))
            c.add_assistant("short reply")
        prompt = c.render()
        assert "<SYSTEM>" in prompt               # system survives
        assert enc(prompt) <= 40
        # the OLDEST messages were dropped (history truncated)
        assert "message number 0" not in prompt

    def test_max_tokens_respected_with_long_fit(self):
        c = make_conv(max_context=10, encode_len=enc)
        c.add_user("this is a very long user message that exceeds the limit")
        prompt = c.render()
        assert enc(prompt) <= 10
        assert len(prompt) > 0                     # never returns None

    def test_truncate_drops_oldest_first(self):
        """With short markers, a strict limit keeps system + newest turn."""
        fmt = ChatFormatter({"system": "S:", "user": "U:", "assistant": "A:"})
        c = Conversation("You are MYGPT.", fmt, enc, max_context_tokens=10_000)
        for i in range(10):
            c.add_user("turn-%d" % i)
            c.add_assistant("ok")
        prompt = c.render(max_tokens=30)      # fits system (17) + 1 turn
        assert "turn-0" not in prompt         # oldest dropped
        assert "turn-9" in prompt             # newest kept
        assert "S:You are MYGPT." in prompt   # system survives

    def test_empty_message_rejected(self):
        c = make_conv()
        with pytest.raises(ValueError, match="empty"):
            c.add_user("")

    def test_clear(self):
        c = make_conv()
        c.add_user("x")
        c.clear()
        assert len(c) == 0
        assert c.render() == "<SYSTEM>\nYou are MYGPT."

    def test_unknown_role_rejected(self):
        c = make_conv()
        with pytest.raises(ValueError, match="unknown role"):
            c.add("boss", "hi")