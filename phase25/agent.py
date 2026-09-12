"""Phase 25 — the agent loop: a *system* that lets the MODEL use tools.

THE SEPARATION (Phase 25's whole point):
    model  — owns text. It reads a prompt and writes text. It never
             executes anything, never touches files, never calls the
             sandbox. It does not even know tools exist as objects.
    agent  — owns the loop. It builds prompts, parses "TOOL: ..." lines
             out of the model's text, runs the requested tool in the
             sandboxed application layer, feeds RESULT back into the
             prompt, and stops when the model answers with "ANSWER: ...".

The prompt format deliberately matches the Phase-23 SFT format
(INSTRUCTION:/INPUT:/OUTPUT:) so the SAME format machinery trains the
model to emit tool calls (see phase25/transcripts.py + train_tools.py):

    INSTRUCTION: You are MYGPT with tools. Tools: calc EXPR, ...
    TOOL: calc 6*7            <- tool trace (only present after step 1)
    RESULT: 42
    INPUT: What is 6 times 7?
    OUTPUT: TOOL: calc 6*7            (step 1 — the model's continuation)
    OUTPUT: ANSWER: the answer is 42. (step 2, result now in the prompt)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch

from mygpt.config import ToolsConfig
from mygpt.repro import set_seed
from phase17.generation import generate
from phase23.data import format_prompt
from phase25.tools import Tool

# ---------------------------------------------------------------------------
# Parser: text <-> structured tool calls
# ---------------------------------------------------------------------------

# One tool call occupies ONE line: "TOOL: <name> <args...>" (the single-line
# format keeps the char-level model's task learnable and the parser simple).
TOOL_CALL_RE = re.compile(r"^\s*TOOL:\s*([a-z_][a-z0-9_]*)\s*(.*)$",
                          re.IGNORECASE)
ANSWER_RE = re.compile(r"^\s*ANSWER:\s*(.*)$", re.IGNORECASE)


def parse_tool_call(text: str) -> Optional[Tuple[str, str]]:
    """(name, args) of the FIRST 'TOOL: name args' line in `text`, else None."""
    for line in text.splitlines():
        match = TOOL_CALL_RE.match(line)
        if match:
            return match.group(1).lower(), match.group(2).strip()
    return None


def parse_answer(text: str) -> str:
    """The model's final answer: the text of the last 'ANSWER: ...' line(s).

    If no ANSWER: marker appears, the whole continuation is the answer
    (a fresh / untrained model just writes plain text).
    """
    parts = []
    for line in text.splitlines():
        match = ANSWER_RE.match(line)
        if match:
            parts.append(match.group(1).strip())
    if parts:
        return "\n".join(parts).strip()
    return text.strip()


# ---------------------------------------------------------------------------
# Completers — pluggable text engines behind the agent
# ---------------------------------------------------------------------------


class Completer:
    """Anything with `complete(prompt, max_new_tokens) -> str`."""

    def complete(self, prompt: str, max_new_tokens: int) -> str:
        raise NotImplementedError


class ScriptedCompleter(Completer):
    """Test double: returns recorded continuations, one per call.

    ``sequencer`` is a callable receiving the 1-based step number and the
    prompt text, returning the continuation the "model" produces for it.
    """

    def __init__(self, sequencer):
        self.sequencer = sequencer
        self.calls: List[Tuple[str, str]] = []

    def complete(self, prompt: str, max_new_tokens: int) -> str:
        step = len(self.calls) + 1
        text = self.sequencer(step, prompt)
        self.calls.append((prompt, text))
        return text


class ModelCompleter(Completer):
    """OUR OWN char-level transformer behind the Phase-17 generator.

    This is the ONLY place the model is invoked: everything else in this
    module only manipulates strings.
    """

    def __init__(self, model, stoi, itos, *, device="cpu",
                 temperature: float = 0.8, top_k: int = 40,
                 top_p: Optional[float] = 0.9, seed: Optional[int] = None,
                 repetition_penalty: float = 1.0):
        self.model = model
        self.stoi = stoi
        self.itos = itos
        self.device = device
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.seed = seed
        self.repetition_penalty = repetition_penalty

    def complete(self, prompt: str, max_new_tokens: int) -> str:
        ids = []                     # drop characters outside the corpus vocab
        for ch in prompt:
            idx = self.stoi.get(ch)
            if idx is not None:
                ids.append(idx)
        if not ids:
            return ""
        if self.seed is not None:
            set_seed(self.seed)
        prompt_ids = torch.tensor([ids], dtype=torch.long,
                                  device=torch.device(self.device))
        full, _ = generate(
            self.model, prompt_ids,
            max_new_tokens=max_new_tokens,
            temperature=self.temperature,
            top_k=self.top_k,
            top_p=self.top_p,
            repetition_penalty=self.repetition_penalty,
        )
        new_ids = full[0, prompt_ids.size(1):].tolist()
        return "".join(self.itos[int(i)] for i in new_ids)


# ---------------------------------------------------------------------------
# The agent
# ---------------------------------------------------------------------------


@dataclass
class ToolStep:
    """One executed tool call inside an agent turn."""

    tool: str
    args: str
    result: str
    ok: bool


@dataclass
class AgentResult:
    """The outcome of one agent turn."""

    question: str
    final_answer: str
    steps: List[ToolStep] = field(default_factory=list)
    transcript: str = ""
    completed: bool = True           # False => hit the step limit

    @property
    def n_steps(self) -> int:
        return len(self.steps)


def make_system_prompt(tools: Dict[str, Tool]) -> str:
    """The compact system prompt the agent shows the model.

    KEEP THIS SHORT: the same text appears in the SFT training prompts, and
    the char-level model's context is only ``block_size`` tokens (chars).
    The protocol details are learned from the training examples, not
    spelled out here.
    """
    listing = ", ".join(f"{name} {tool.usage}"
                        for name, tool in sorted(tools.items()))
    return f"You are MYGPT with tools. {listing}."


class Agent:
    """The tool-use loop. Pure logic — all model contact goes through the
    injected Completer, all capability through the injected tools dict.
    """

    def __init__(self, completer: Completer, tools: Dict[str, Tool],
                 cfg: ToolsConfig,
                 system_prompt: Optional[str] = None,
                 result_cap: int = 180):
        self.completer = completer
        self.tools = tools
        self.cfg = cfg
        self.system_prompt = system_prompt or make_system_prompt(tools)
        self.max_steps = cfg.max_steps
        self.max_new_tokens = cfg.max_new_tokens
        # Tool results stay small so the whole prompt (system + history +
        # results) fits inside the char model's block_size context. A long
        # result would be cropped by the generator anyway (oldest tokens
        # dropped) — better to show the model a short, complete result.
        self.result_cap = result_cap
        self._known = ", ".join(sorted(tools))

    # -- internals ---------------------------------------------------------

    def _cap_result(self, result: str) -> str:
        if len(result) > self.result_cap:
            return result[: self.result_cap] + "\n[result truncated]"
        return result

    def _instruction_with_trace(self, trace: List[str]) -> str:
        if trace:
            return self.system_prompt + "\n" + "\n".join(trace)
        return self.system_prompt

    def _execute(self, name: str, args: str) -> Tuple[str, bool]:
        tool = self.tools.get(name)
        if tool is None:
            return (f"TOOL ERROR: unknown tool {name!r}; known tools are "
                    f"{self._known}", False)
        try:
            return tool.run(args), True
        except Exception as exc:             # noqa: BLE001 - tools must not crash the agent
            return f"TOOL ERROR: {type(exc).__name__}: {exc}", False

    # -- the loop ------------------------------------------------------------

    def run(self, question: str) -> AgentResult:
        trace: List[str] = []
        steps: List[ToolStep] = []

        for _ in range(self.max_steps):
            prompt = format_prompt(self._instruction_with_trace(trace), question)
            continuation = self.completer.complete(prompt, self.max_new_tokens)
            transcript = prompt + continuation

            call = parse_tool_call(continuation)
            if call is None:
                return AgentResult(
                    question=question,
                    final_answer=parse_answer(continuation),
                    steps=steps,
                    transcript=transcript,
                    completed=True,
                )

            name, args = call
            result, ok = self._execute(name, args)
            result = self._cap_result(result)
            steps.append(ToolStep(tool=name, args=args, result=result, ok=ok))
            trace.append(f"TOOL: {name} {args}")
            trace.append(f"RESULT: {result}")

        # Step budget exhausted without a final answer.
        final_prompt = format_prompt(self._instruction_with_trace(trace), question)
        return AgentResult(
            question=question,
            final_answer=(
                f"AGENT ERROR: tool loop exceeded {self.max_steps} steps "
                "without producing an answer."
            ),
            steps=steps,
            transcript=final_prompt,
            completed=False,
        )

    def make_transcript(self, question: str, steps: List[ToolStep]) -> str:
        """Human-readable conversation record (for logs/demos)."""
        lines = [self.system_prompt, f"USER: {question}"]
        for step in steps:
            lines.append(f"TOOL: {step.tool} {step.args}")
            lines.append(f"RESULT: {step.result}")
        return "\n".join(lines)