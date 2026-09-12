"""Phase 19 — prompt formatting: conversation -> the model's input text.

The archetype from the brief:

    <SYSTEM>You are MyGPT.

    <USER>Hello

    <ASSISTANT>Hello! How can I help?

The model continues the text after <ASSISTANT> — that continuation IS the
chatbot's reply (Phase 17's sampler does the talking).

IMPORTANT ADAPTATION: the brief's angle-bracket tokens (<SYSTEM> ...)
exist in OUR phase-4 BPE tokenizer, but Phase 14/17/18 train on the
character pipeline, whose vocabulary is just the corpus characters — '<'
and '>' are usually NOT in it. So markers are chosen to fit the ACTUAL
vocabulary: prefer tag style when possible, otherwise label style
("SYSTEM:" / "USER:" / "ASSISTANT:"). `default_markers(stoi)` does this
detection; every piece of the format is explicit and testable.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple


class ChatFormatter:
    """Renders (role, text) conversation history into one prompt string.

    markers: dict with keys "system", "user", "assistant" mapping to the
    literal strings inserted before each message:
        {"system": "<SYSTEM>\n", "user": "\n<USER>\n", "assistant": "\n<ASSISTANT>\n"}
    order: system always first, then the transcript in order.
    """

    roles = ("system", "user", "assistant")

    def __init__(self, markers: Optional[Dict[str, str]] = None):
        if markers is None:
            markers = {
                "system": "<SYSTEM>\n",
                "user": "\n<USER>\n",
                "assistant": "\n<ASSISTANT>\n",
            }
        missing = set(self.roles) - set(markers)
        if missing:
            raise ValueError(f"markers must cover roles {self.roles}, got "
                             f"missing {missing}")
        for r in self.roles:
            if not isinstance(markers[r], str):
                raise TypeError(f"marker for {r!r} must be a string")
        self.markers = dict(markers)

    def render(self, messages: Sequence[Tuple[str, str]]) -> str:
        """messages: list of (role, text). system first, then transcript."""
        out: List[str] = []
        for role, text in messages:
            if role not in self.roles:
                raise ValueError(f"unknown role {role!r}; roles: {self.roles}")
            out.append(self.markers[role] + text)
        return "".join(out)

    def next_turn_separator(self, role: str) -> str:
        """The marker where an assistant reply should stop (the role that
        FOLLOWS the assistant in the format, i.e. the next user/system)."""
        return self.markers[role]


def default_markers(stoi: Dict[str, int]) -> Dict[str, str]:
    """Markers that FIT the given character vocabulary (Rule 4: never send
    chars the tokenizer can't encode)."""
    has = lambda ch: ch in stoi
    nl = "\n" if has("\n") else " "
    if has("<") and has(">"):
        return {
            "system": f"<SYSTEM>{nl}",
            "user": f"{nl}<USER>{nl}",
            "assistant": f"{nl}<ASSISTANT>{nl}",
        }
    if has(":"):
        return {
            "system": f"SYSTEM:{nl}",
            "user": f"{nl}USER:{nl}",
            "assistant": f"{nl}ASSISTANT:{nl}",
        }
    return {
        "system": f"SYSTEM{nl}",
        "user": f"{nl}USER{nl}",
        "assistant": f"{nl}ASSISTANT{nl}",
    }