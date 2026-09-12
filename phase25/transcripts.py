"""Phase 25 — synthetic tool-use transcripts for SFT (function calling).

To teach the model the tool protocol we generate SHORT conversations in
which the model calls a tool, receives the result, and answers — then we
split each conversation into the two SFT examples the agent loop mirrors:

    E1: prompt (system + user)            -> output "TOOL: <name> <args>\n"
    E2: prompt (+ "TOOL:..\nRESULT: <output>") -> output "ANSWER: ...\n"

Ground truth: the RESULT is not guessed from the template — the transcript
generator *actually runs the real tool* on the args and uses its output.
Deterministic given the seed (the tools themselves are deterministic for
these inputs), so a fixed seed reproduces the exact dataset.

Characters stay inside the (English-books) corpus alphabet on purpose:
letters, digits, spaces and common punctuation only, so no training
examples get dropped for unknown characters (an apostrophe or a double
quote inside an argument is fine — both occur in the corpus).

Answer envelope: "the answer is <result>." — the SAME envelope Phase 23
uses (see phase23/data.py), so tool training extends a model that already
knows how to phrase answers.
"""

from __future__ import annotations

import random
import re
from pathlib import Path
from typing import Dict, List, Optional

from phase25.agent import make_system_prompt
from phase23.data import format_example
from phase25.tools import Tool
from mygpt.config import ConfigError

# Result text shown in a training prompt is kept short on purpose: the char
# model's context is block_size tokens (= chars), and the E2 training prompt
# must fit: system + "\nINPUT: <user>" + "\nTOOL: ..\nRESULT: <result>" +
# "\nOUTPUT: " + answer. A longer result would silently truncate the answer
# out of the training window (see instructions in train_tools.py).
RESULT_CAP = 40

# Where the model answers from: E2 search answers reference the FIRST
# [source] token the search tool printed, e.g. "1. [alice.txt] (0.31)".
_SOURCE_RE = re.compile(r"\[([^]]+)\]")

# Words guaranteed inside the corpus vocabulary (all appear in the books).
_WORDS = [
    "alice", "rabbit", "queen", "white", "hatter", "march", "cheshire",
    "dormouse", "king", "cat", "tea", "river", "hill", "door", "key",
    "smile", "cake", "clock", "garden", "pool",
]


def _randint_str(rng: random.Random, lo: int, hi: int) -> str:
    return str(rng.randint(lo, hi))


# ---------------------------------------------------------------------------
# Generators: one per tool kind. Each returns (user, args, answer_template)
# where answer_template formats the RESULT string.
# ---------------------------------------------------------------------------


def _calc_tasks(rng: random.Random, pool: Optional[list] = None) -> List[tuple]:
    if pool:
        a, b = rng.choice(pool)
        a, b = str(a), str(b)
    else:
        a, b = _randint_str(rng, 2, 99), _randint_str(rng, 2, 99)
    return [
        (f"What is {a} times {b}?", f"{a}*{b}"),
        (f"Add {a} and {b}.", f"{a}+{b}"),
        (f"Calculate {a} minus {b}.", f"{a}-{b}"),
        (f"What is {a} divided by {b}?", f"{a}//{b}"),
    ]


def _python_tasks(rng: random.Random) -> List[tuple]:
    k = _randint_str(rng, 3, 12)
    w = rng.choice(_WORDS)
    return [
        (f"What is the sum of the first {k} counting numbers?",
         f"print(sum(range(1,{k}+1)))"),
        (f"How many letters are in the word {w}?",
         f"print(len(\"{w}\"))"),
        (f"What is the sum of squares from 1 to {k}?",
         f"print(sum(i*i for i in range(1,{k}+1)))"),
    ]


_SEARCH_PHRASES = [
    "rabbit hole", "white rabbit", "mad tea party", "queen of hearts",
    "checkers garden", "little door", "golden key", "smoking caterpillar",
]


def _search_tasks(rng: random.Random) -> List[tuple]:
    phrase = rng.choice(_SEARCH_PHRASES)
    return [
        (f"Find a passage about {phrase}.", phrase),
    ]


_TASK_KINDS = {
    "calc": _calc_tasks,
    "python": _python_tasks,
    "search": _search_tasks,
}

# Optional small pool of (a, b) pairs for calc: with a tiny pool every
# question -> tool-call example repeats across transcripts, which is what a
# small model needs to memorise the protocol exactly (see the Phase-25
# end-to-end tests). None = random pairs (production diversity).
DEFAULT_CALC_POOL: Optional[List[tuple]] = [
    (6, 7), (12, 4), (3, 8), (15, 3), (25, 4), (81, 9),
]


def make_tool_transcripts(
    n: int,
    seed: int,
    *,
    tools: Dict[str, Tool],
    kinds: Optional[List[str]] = None,
    search_index_dir: Optional[str] = None,
    calc_pool: Optional[List[tuple]] = None,
) -> List[dict]:
    """Generate `n` tool-use transcripts.

    Each transcript is {"user", "tool", "args", "result", "answer"}.
    `tools` must contain at least the kinds requested. If `search_index_dir`
    is provided and the index exists, search transcripts are included;
    otherwise the search kind is silently skipped (reported).
    `calc_pool` is an optional list of (a, b) pairs whose phrasings repeat
    (deterministic memorisation-friendly task set; see DEFAULT_CALC_POOL).
    """
    if kinds is None:
        kinds = sorted(_TASK_KINDS)
    kinds = [k for k in kinds if k in _TASK_KINDS]
    if not kinds:
        raise ValueError("no valid transcript kinds requested")

    search_ok = bool(search_index_dir) and Path(search_index_dir).is_dir()
    effective_kinds = [k for k in kinds if k != "search" or search_ok]
    if not effective_kinds:
        raise ConfigError(
            "nothing to generate: requested kinds "
            f"{sorted(kinds)} and no search index at "
            f"{search_index_dir!r} (pass search_index_dir or drop 'search')"
        )

    rng = random.Random(seed)
    transcripts: List[dict] = []
    i = 0
    attempts = 0
    max_attempts = n * 20 + 30
    while len(transcripts) < n and attempts < max_attempts:
        attempts += 1
        kind = effective_kinds[i % len(effective_kinds)]
        i += 1
        if kind not in tools:
            raise KeyError(
                f"cannot generate '{kind}' transcripts: tool not provided"
            )
        # Try each candidate until the REAL tool returns a usable result.
        # (Search phrases may not exist in a given corpus; the generator
        # skips those rather than training the model on failing calls.)
        got = _one_successful(
            kind, rng, tools[kind],
            calc_pool=calc_pool if kind == "calc" else None)
        if got is None:
            if kind == "search":
                continue
            raise RuntimeError(
                f"transcript kind {kind!r} produced tool errors for all "
                "candidate tasks; fix the generator templates"
            )
        user, args, result = got
        result = result.strip()
        if len(result) > RESULT_CAP:
            result = result[:RESULT_CAP] + "..."
        if kind == "search":
            match = _SOURCE_RE.search(result)
            answer = ("the answer is in "
                      + (match.group(1) if match else "the corpus") + ".")
        else:
            answer = f"the answer is {result}."
        transcripts.append({
            "user": user,
            "tool": kind,
            "args": args,
            "result": result,
            "answer": answer,
        })
    if len(transcripts) < n:
        skipped = ", ".join(effective_kinds)
        raise RuntimeError(
            f"could only generate {len(transcripts)}/{n} transcripts "
            f"(kinds: {skipped}) before hitting the attempt cap"
        )
    return transcripts


def _one_successful(kind: str, rng: random.Random,
                    tool: Tool,
                    calc_pool: Optional[List[tuple]] = None) -> Optional[tuple]:
    """First (user, args) whose tool call returns a non-error result."""
    if kind == "calc":
        tasks = _TASK_KINDS[kind](rng, calc_pool)
    else:
        tasks = _TASK_KINDS[kind](rng)
    for user, args in tasks:
        result = tool.run(args)
        if not result.startswith("TOOL ERROR:"):
            return user, args, result
    return None


def to_sft_examples(
    transcripts: List[dict],
    system_prompt: str,
) -> List[dict]:
    """Split each transcript into its two SFT examples (E1/E2 above).

    Each example uses the Phase-23 schema {instruction, input, output} so
    it drops straight into the existing InstructionDataset:
        E1 output = "TOOL: <name> <args>\\n"                  (learn to CALL)
        E2 output = "ANSWER: the answer is <result>.\\n"      (use the result)
    The instruction of E2 carries the tool trace, exactly like the live
    agent rebuilds the prompt after each step (agent.py).
    """
    examples: List[dict] = []
    for tr in transcripts:
        call_line = f"TOOL: {tr['tool']} {tr['args']}"
        examples.append({
            "instruction": system_prompt,
            "input": tr["user"],
            "output": call_line + "\n",
        })
        examples.append({
            "instruction": f"{system_prompt}\n{call_line}\n"
                           f"RESULT: {tr['result']}",
            "input": tr["user"],
            "output": f"ANSWER: {tr['answer']}\n",
        })
    return examples


def default_system_prompt(tools: Dict[str, Tool]) -> str:
    return make_system_prompt(tools)


def check_examples_fit(examples: List[dict], stoi: Dict[str, int],
                       seq_len: int, block_size: int) -> int:
    """Longest example in tokens; fails loudly if any response would be
    truncated out of its training window.

    InstructionDataset packs examples into seq_len+1-token windows and
    TRUNCATES anything longer. If the truncation cuts off the ANSWER span we
    would silently train on nothing — so we refuse (Rule 4) with a hint to
    raise seq_len/block_size or shorten tool results.
    """
    longest = 0
    for ex in examples:
        text = format_example(ex["instruction"], ex.get("input", ""),
                              ex["output"])
        longest = max(longest, sum(1 for c in text if c in stoi))
    if longest > seq_len + 1:
        raise ConfigError(
            f"longest tool example is {longest} tokens but seq_len {seq_len} "
            f"fits at most {seq_len + 1} (block_size {block_size}); the "
            "ANSWER would be truncated out of training. Raise data.seq_len / "
            "model.block_size, or shorten tool results (RESULT_CAP in "
            "phase25/transcripts.py)."
        )
    return longest