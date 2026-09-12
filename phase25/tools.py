"""Phase 25 — the tools the agent can call.

The core separation of Phase 25: the MODEL only produces text (either a
tool call or an answer); every tool lives HERE, in the application layer,
sandboxed and hand-written. The model never executes anything itself.

TOOL CONTRACT
    Tool.run(args: str) -> str
Every tool takes a single line of text (the agent's parser format is
one line per call — see agent.py) and returns a plain string: either the
result the model should read, or an error message beginning
"TOOL ERROR: ...". Tools never raise — they convert problems into text
the model can react to (that is how real agent systems recover from
tool failures).

Tools (each registered under a short name):
    calc   — safe arithmetic evaluator (hand-written AST walk; the ONLY
              eval() involved runs on a tree we just validated).
    python — the restricted Python executor: AST allow-list + a child
              interpreter with a hard timeout (sandbox_runner.py).
    files  — read / list files under a configured root, with path-
              traversal protection.
    search — free-text search over the Phase-24 lexical index (reuses the
              RAG retriever verbatim: same index, same TF-IDF embedder).
"""

from __future__ import annotations

import ast
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

from mygpt.config import ConfigError, ToolsConfig
from phase24.embeddings import embedder_for_store
from phase24.vector_store import VectorStore
from phase25.sandbox_runner import analyze_code as sandbox_analyze


class ToolError(RuntimeError):
    """Raised by a tool when it cannot do the job; run() converts it to text."""


# ---------------------------------------------------------------------------
# calc — safe arithmetic evaluator
# ---------------------------------------------------------------------------

# AST node types the calculator may use (a strict subset of Python).
_CALC_NODE_TYPES = frozenset({
    "Expression", "BinOp", "UnaryOp", "Constant", "Call", "Name",
    "Add", "Sub", "Mult", "Div", "FloorDiv", "Mod", "Pow", "USub", "UAdd",
    "Load",   # the ctx hanging off ast.Name nodes
    "List", "Tuple", "Set", "Dict",   # literals for sum/len over collections
})

# The only callables the expression may use.
_CALC_FUNCS = {
    "abs": abs, "min": min, "max": max, "round": round, "len": len,
    "sum": sum, "pow": pow, "sqrt": math.sqrt, "log": math.log,
}


def calc_eval(expression: str) -> object:
    """Evaluate a safe arithmetic expression without touching eval() on
    raw text: parse, allow-list the AST, then eval() only the validated tree
    against a namespace of hand-picked functions (abs/min/max/round/len/
    sum/pow/sqrt/log).
    """
    try:
        tree = ast.parse(expression, mode="eval")
    except (SyntaxError, ValueError) as exc:
        raise ValueError(f"bad expression: {exc}") from exc

    for node in ast.walk(tree):
        t = type(node).__name__
        if t not in _CALC_NODE_TYPES:
            raise ValueError(f"disallowed element {t!r} in expression")
        if isinstance(node, ast.Name):
            if node.id not in _CALC_FUNCS:
                raise ValueError(f"unknown function or name {node.id!r}")
        if isinstance(node, ast.Call):
            func = node.func
            if not (isinstance(func, ast.Name) and func.id in _CALC_FUNCS):
                raise ValueError("only abs/min/max/round/len/sum/pow/sqrt/log "
                                 "may be called")
    return eval(compile(tree, "<calc>", "eval"), dict(_CALC_FUNCS))  # noqa: S307


def format_number(value: object) -> str:
    """Pretty-print a numeric result: 14.0 -> '14', 0.3333 -> '0.333333'."""
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return str(value)
        if value.is_integer() and abs(value) < 1e15:
            return str(int(value))
        return f"{value:.6g}"
    return str(value)


# ---------------------------------------------------------------------------
# Tool base + implementations
# ---------------------------------------------------------------------------


class Tool:
    """Base class. name/usage are visible to the model in the system prompt."""

    name = "tool"
    usage = "ARGS"           # short one-liner describing the args
    description = ""

    def run(self, args: str) -> str:
        raise NotImplementedError


class CalculatorTool(Tool):
    """calc — arithmetic and a few safe functions. No variables, no code."""

    name = "calc"
    usage = "EXPR"
    description = ("evaluate an arithmetic expression such as 17*9, "
                   "(2.5+3)*4, 2**10, sqrt(16); functions: abs min max "
                   "round len sum pow sqrt log")

    def run(self, args: str) -> str:
        expression = args.strip()
        if not expression:
            return "TOOL ERROR: calc needs an expression, e.g. 'calc 17*9'"
        try:
            value = calc_eval(expression)
        except (ValueError, ZeroDivisionError, OverflowError, TypeError,
                SyntaxError) as exc:
            return f"TOOL ERROR: {exc}"
        return format_number(value)


class PythonTool(Tool):
    """python — restricted Python: AST allow-list + child-interpreter jail."""

    name = "python"
    usage = "CODE"
    description = ("run a short Python snippet (single line; print() for "
                   "output; only a few safe builtins: print sum range len "
                   "abs min max pow int float str list dict ... no import, "
                   "no files, no attributes)")

    def __init__(self, timeout_s: float = 3.0, output_limit: int = 2000):
        self.timeout_s = float(timeout_s)
        self.output_limit = int(output_limit)
        self._runner = str(Path(__file__).resolve().parent / "sandbox_runner.py")

    def run(self, args: str) -> str:
        code = args.strip()
        if not code:
            return "TOOL ERROR: python needs a code snippet"
        # Layer 1 & 2 checks happen in the child too; parent-side check is a
        # fast early return for obviously blocked code (and makes the
        # rejection message deterministic for the tests).
        err = sandbox_analyze(code)
        if err is not None:
            return f"TOOL ERROR: {err}"
        try:
            proc = subprocess.run(
                [sys.executable, "-I", self._runner],
                input=code, capture_output=True, text=True,
                timeout=self.timeout_s,
            )
        except subprocess.TimeoutExpired:
            return (f"TOOL ERROR: execution timed out after "
                    f"{self.timeout_s:g}s (killed)")
        if proc.returncode != 0:
            message = proc.stderr.strip() or f"exit code {proc.returncode}"
            return f"TOOL ERROR: {message}"
        output = proc.stdout.strip()
        if not output:
            output = "(no output)"
        if len(output) > self.output_limit:
            output = output[: self.output_limit] + "\n[output truncated]"
        return output


def _resolve_within(root: Path, rel: str) -> Path:
    """Resolve a relative path and enforce it stays inside `root`."""
    candidate = (root / rel).resolve()
    if not candidate.is_relative_to(root.resolve()):
        raise ToolError(
            f"path {rel!r} escapes the files root {str(root)!r}; only files "
            "inside the root may be read"
        )
    return candidate


class FilesTool(Tool):
    """files — read PATH / list [PATH] under the configured root."""

    name = "files"
    usage = "read|list PATH"
    description = ("read a text file or list a directory, relative to the "
                   "files root")

    _READ_CHAR_CAP = 4000

    def __init__(self, root: str = "."):
        self.root = Path(root).resolve()

    def run(self, args: str) -> str:
        parts = args.strip().split(None, 1)
        if not parts:
            return "TOOL ERROR: files needs a command: 'read PATH' or 'list [PATH]'"
        command = parts[0].lower()
        rest = parts[1].strip() if len(parts) > 1 else ""
        if command == "read":
            if not rest:
                return "TOOL ERROR: files read requires a PATH"
            return self._read(rest)
        if command == "list":
            return self._list(rest or ".")
        return f"TOOL ERROR: unknown files command {command!r}; use read or list"

    def _read(self, rel: str) -> str:
        try:
            path = _resolve_within(self.root, rel)
        except ToolError as exc:
            return f"TOOL ERROR: {exc}"
        if not path.is_file():
            return f"TOOL ERROR: not a file: {rel}"
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            return f"TOOL ERROR: cannot read {rel}: {exc}"
        if len(text) > self._READ_CHAR_CAP:
            text = text[: self._READ_CHAR_CAP] + \
                f"\n[... file truncated at {self._READ_CHAR_CAP} chars]"
        return text

    def _list(self, rel: str) -> str:
        try:
            path = _resolve_within(self.root, rel)
        except ToolError as exc:
            return f"TOOL ERROR: {exc}"
        if not path.is_dir():
            return f"TOOL ERROR: not a directory: {rel or '.'}"
        try:
            entries = sorted(path.iterdir(), key=lambda p: p.name.lower())
        except OSError as exc:
            return f"TOOL ERROR: cannot list {rel or '.'}: {exc}"
        lines = []
        for entry in entries[:30]:
            if entry.is_dir():
                lines.append(f"{entry.name}/")
            else:
                try:
                    size = entry.stat().st_size
                except OSError:
                    size = -1
                lines.append(f"{entry.name} ({size} B)")
        if len(entries) > 30:
            lines.append(f"[... {len(entries) - 30} more entries]")
        return "\n".join(lines) if lines else "(empty directory)"


class SearchTool(Tool):
    """search — free-text search over the Phase-24 lexical index."""

    name = "search"
    usage = "QUERY"
    description = ("find passages in the local corpus matching QUERY; "
                   "returns ranked text snippets with their sources")

    # Cache one (store, embedder) per index dir per process: refitting the
    # TF-IDF embedder over a large corpus is the expensive part and only
    # needs to happen once.
    _CACHE: Dict[str, tuple] = {}

    def __init__(self, index_dir: str, top_k: int = 3):
        self.index_dir = index_dir
        self.top_k = top_k
        self._store: Optional[VectorStore] = None
        self._embedder = None

    def _load(self) -> None:
        key = str(Path(self.index_dir).resolve())
        if key not in self._CACHE:
            if not Path(self.index_dir).is_dir():
                raise ToolError(
                    f"search index not found at {self.index_dir!r}; build it "
                    "first with phase24/build_index.py"
                )
            try:
                store = VectorStore.load(self.index_dir)
            except ConfigError as exc:
                raise ToolError(str(exc)) from exc
            try:
                # lexical re-fits the TF-IDF embedder from the stored chunks,
                # giving the exact query-embedding space the index was built
                # with (see phase24.embeddings.embedder_for_store).
                embedder = embedder_for_store(store, "lexical")
            except ConfigError as exc:
                raise ToolError(str(exc)) from exc
            self._CACHE[key] = (store, embedder)
        self._store, self._embedder = self._CACHE[key]

    def run(self, args: str) -> str:
        query = args.strip()
        if not query:
            return "TOOL ERROR: search needs a query, e.g. 'search rabbit hole'"
        if self._store is None:
            try:
                self._load()
            except ToolError as exc:
                return f"TOOL ERROR: {exc}"
        assert self._store is not None and self._embedder is not None
        try:
            query_vec = self._embedder.embed_text(query)
            hits = self._store.search(query_vec, self.top_k)
        except (ConfigError, ValueError, TypeError) as exc:
            return f"TOOL ERROR: {exc}"
        if not hits:
            return "TOOL ERROR: no matches for query"
        blocks = []
        for i, hit in enumerate(hits, start=1):
            snippet = " ".join(hit.chunk.text.split())
            if len(snippet) > 220:
                snippet = snippet[:220] + "..."
            blocks.append(
                f"{i}. [{hit.chunk.source}] (score {hit.score:.3f})\n{snippet}"
            )
        return "\n\n".join(blocks)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

KNOWN_TOOLS = {"calc", "python", "files", "search"}


def build_tools(cfg: ToolsConfig) -> Dict[str, Tool]:
    """Instantiate exactly the tools the config enables (Rule 6/4)."""
    tools: Dict[str, Tool] = {}
    if "calc" in cfg.enabled:
        tools["calc"] = CalculatorTool()
    if "python" in cfg.enabled:
        tools["python"] = PythonTool(
            timeout_s=cfg.sandbox_timeout_s,
            output_limit=cfg.sandbox_output_limit,
        )
    if "files" in cfg.enabled:
        tools["files"] = FilesTool(root=cfg.files_root)
    if "search" in cfg.enabled:
        tools["search"] = SearchTool(index_dir=cfg.search_index_dir)
    return tools


def describe_tools(tools: Dict[str, Tool]) -> str:
    """One line per tool for the system prompt, e.g. 'calc EXPR'."""
    return ", ".join(
        f"{name} {tool.usage}" for name, tool in sorted(tools.items())
    )