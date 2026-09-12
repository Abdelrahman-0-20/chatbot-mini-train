"""Phase 19 — Conversation: rolling history + context-window management.

A language model sees only `block_size` tokens. Conversations grow forever,
so EVERY turn must rebuild the prompt and TRUNCATE it to fit:

    keep  -> the SYSTEM prompt (never dropped)
    drop  -> the oldest non-system turns first
    trim  -> from the left, until the prompt fits max_tokens

max_tokens should be set to the model's usable context (e.g. its
block_size, de-rated for the tokens the reply itself needs).
"""

from __future__ import annotations

from typing import Callable, List, Optional, Tuple

from phase19.prompt_format import ChatFormatter


class Conversation:
    def __init__(
        self,
        system_prompt: str,
        formatter: ChatFormatter,
        encode_len: Callable[[str], int],
        max_context_tokens: int,
    ):
        """
        encode_len(text) -> int  must count tokens the way the model
        actually tokenizes (char-level: chars in vocab; BPE: real tokens).
        """
        self.system_prompt = system_prompt
        self.formatter = formatter
        self.encode_len = encode_len
        self.max_context_tokens = int(max_context_tokens)
        self.messages: List[Tuple[str, str]] = []
        self._frozen_system: Optional[List[Tuple[str, str]]] = None

    # -- history ops -------------------------------------------------------

    def add(self, role: str, text: str) -> None:
        if role not in ChatFormatter.roles:
            raise ValueError(f"unknown role {role!r}")
        if not text:
            raise ValueError("empty message (Rule 4: no silent empty turns)")
        self.messages.append((role, text))

    def add_user(self, text: str) -> None:
        self.add("user", text)

    def add_assistant(self, text: str) -> None:
        self.add("assistant", text)

    def clear(self) -> None:
        self.messages.clear()

    def __len__(self) -> int:
        return len(self.messages)

    # -- prompt building ----------------------------------------------------

    def _history(self, include_system: bool = True) -> List[Tuple[str, str]]:
        first = [] if not include_system else [("system", self.system_prompt)]
        return first + list(self.messages)

    def render(self, max_tokens: Optional[int] = None) -> str:
        """The model prompt for the CURRENT conversation.

        max_tokens=None uses the conversation's own context limit (the safe
        default for chat — always truncates to fit); pass a big integer to
        inspect untruncated text in tests.
        Truncation keeps the system prompt, drops the OLDEST non-system
        turns, then trims characters from the LEFT if still too long.
        """
        limit = self.max_context_tokens if max_tokens is None else max_tokens

        # 1) drop the OLDEST non-system turns until the prompt fits
        prompt = self.formatter.render(self._history())
        while self.encode_len(prompt) > limit and len(self.messages) > 0:
            self.messages.pop(0)                       # oldest turn gone
            prompt = self.formatter.render(self._history())
        # 2) still too long? trim characters from the left (coarse; real
        #    tokenizers would trim whole tokens — documented tradeoff).
        while self.encode_len(prompt) > limit and len(prompt) > 1:
            prompt = prompt[1:]
        if len(prompt) == 1 and self.encode_len(prompt) > limit:
            return ""
        return prompt

    def size_tokens(self) -> int:
        return self.encode_len(self.formatter.render(self._history()))