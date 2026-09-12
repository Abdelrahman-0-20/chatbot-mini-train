"""Phase 25 — restricted Python executor (the python tool's jail).

WHY A JAIL AT ALL?
The agent's python tool lets the MODEL run code the model wrote. That code
is untrusted text, so the tool must never give it real power. The sandbox
here is a DEFENCE IN DEPTH stack, each layer independent:

  1. AST allow-list   — the code is parsed and checked BEFORE anything runs.
     Imports, attribute access, dunder names, user functions/classes and
     calls to anything except a small whitelist are rejected outright.
     (Blocking attribute access also kills `os.system(...)` style escapes,
     at the price of also forbidding harmless methods like "x".upper() —
     an acceptable trade for a teaching sandbox, documented loudly.)
  2. Whitelisted builtins — the exec namespace gets ONLY a dozen functions
     (print, sum, range, len, ...). No open, no import, no getattr, no
     __builtins__ tricks. `__builtins__` is REPLACED by the safe dict, so
     even `().__class__.__bases__`-style gadget-chains cannot start.
  3. OS process isolation — the parent tool spawns THIS module in a child
     interpreter (`sys.executable -I`, isolated mode) with a hard timeout.
     An infinite loop is killed by the parent; even a full interpreter
     crash cannot take the agent down with it.

LIMITS (Engineering Rule 4 — never claim more than it is): this is a
*soft* code sandbox for teaching, not a security boundary. A determined
attacker can usually escape Python-level restrictions (e.g. via memory
corruption in the C runtime). Real hostile-code isolation needs an OS
container or a WASM VM. We say exactly that in the README.

This module is intentionally DEPENDENCY-FREE (stdlib only) so it can run
under `python -I` with no site-packages, no project imports, no network.

Protocol:
    echo <code> | python -I sandbox_runner.py
exit 0  -> stdout contains the captured program output (capped)
exit 2  -> runtime failure, message on stderr ("TOOL ERROR: ...")
exit 3  -> AST-allow-list rejection, reason on stderr ("BLOCKED: ...")
"""

from __future__ import annotations

import ast
import builtins as _real_builtins
import contextlib
import io
import sys
from typing import Optional

# ---------------------------------------------------------------------------
# The whitelists (the heart of the jail)
# ---------------------------------------------------------------------------

# Builtins the executed code may NAME and CALL. Everything else (open,
# import, eval, exec, getattr, __import__, ...) is absent from the
# namespace, so a reference to it is caught at compile-check time.
ALLOWED_BY_NAME = frozenset({
    "abs", "all", "any", "bool", "dict", "divmod", "enumerate", "float",
    "int", "len", "list", "max", "min", "pow", "print", "range", "repr",
    "round", "set", "sorted", "str", "sum", "tuple", "zip",
})

# AST node types allowed anywhere in the tree.
ALLOWED_NODE_TYPES = frozenset({
    # statements
    "Module", "Expr", "Assign", "AugAssign", "If", "For", "While",
    "Break", "Continue", "Pass",
    # expressions
    "Call", "Name", "Constant", "BinOp", "UnaryOp", "BoolOp", "Compare",
    "IfExp", "Subscript", "Slice", "Tuple", "List", "Set", "Dict",
    "ListComp", "SetComp", "DictComp", "GeneratorExp", "comprehension",
    # name contexts (leaf nodes hanging off ast.Name)
    "Load", "Store", "Del", "Param",
    # operator / comparison / boolean nodes (leaf nodes of BinOp & co.)
    "Add", "Sub", "Mult", "Div", "FloorDiv", "Mod", "Pow",
    "USub", "UAdd", "Not", "And", "Or",
    "Lt", "Gt", "LtE", "GtE", "Eq", "NotEq", "In", "NotIn", "Is", "IsNot",
})

# ---------------------------------------------------------------------------
# Layer 1 — AST allow-list check
# ---------------------------------------------------------------------------


def analyze_code(code: str) -> Optional[str]:
    """Return an error string if `code` violates the sandbox, else None.

    The message starts with "BLOCKED:" so callers can show it verbatim.
    Checks run in three passes so ordering can never depend on tree walk
    quirks:
      1. structural allow-list (node types) + dunder names;
      2. collect every name the code BINDS (assign/for/comprehension);
      3. name loads and calls must be whitelisted builtins or bound names.
    """
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        return f"BLOCKED: invalid syntax: {exc.msg}"

    friendly = {
        "Import": "import statements are not allowed",
        "ImportFrom": "import statements are not allowed",
        "Attribute": "attribute access (obj.name) is not allowed",
        "Lambda": "lambda / functions are not allowed",
        "FunctionDef": "function definitions are not allowed",
        "ClassDef": "class definitions are not allowed",
        "Starred": "*args are not allowed",
    }
    for node in ast.walk(tree):
        node_type = type(node).__name__
        if node_type not in ALLOWED_NODE_TYPES:
            msg = friendly.get(node_type,
                               f"node {node_type} is not allowed in the sandbox")
            return f"BLOCKED: {msg}"
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            return f"BLOCKED: name {node.id!r} is not allowed in the sandbox"

    bound: set = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Param)):
            bound.add(node.id)

    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id not in ALLOWED_BY_NAME and node.id not in bound:
                return (
                    f"BLOCKED: name {node.id!r} is not in the sandbox "
                    "(only a few builtins and your own variables)"
                )
        # Calls whose callee is NOT a plain name (e.g. foo()[...], anything
        # subscript/attribute-based) — plain-name callees were already
        # validated by the Load check above.
        if isinstance(node, ast.Call) and not isinstance(node.func, ast.Name):
            return (
                "BLOCKED: only whitelisted builtins and your own "
                "variables may be called"
            )
    return None


# ---------------------------------------------------------------------------
# Layer 2 — restricted execution with a capped output sink
# ---------------------------------------------------------------------------


class SandboxError(RuntimeError):
    """Raised when sandboxed code raises or is otherwise rejected at run time."""


class _CappedWriter(io.StringIO):
    """A StringIO that silently drops bytes past `limit` chars.

    This bounds memory even for `while True: print("x") * fast` — the
    process can still churn CPU, which is the parent's timeout job.
    """

    def __init__(self, limit: int) -> None:
        super().__init__()
        self._limit = int(limit)
        self._overflow = False

    def write(self, s: str) -> int:
        if self._overflow:
            return len(s)                       # drop, still look successful
        room = self._limit - self.tell()
        if len(s) > room > 0:
            super().write(s[:room])
            self._overflow = True
            return len(s)
        if room <= 0:
            self._overflow = True
            return len(s)
        return super().write(s)


def safe_builtins() -> dict:
    """The ONLY builtins the executed code can see."""
    return {name: getattr(_real_builtins, name) for name in ALLOWED_BY_NAME}


def execute_sandboxed(code: str, output_limit: int = 2000) -> str:
    """Run `code` in the jail. Returns the captured (capped) program output.

    Raises SandboxError for runtime failures with a "<ExcType>: <msg>"
    message; BLOCKED code should have been rejected by analyze_code() first
    (this function re-checks anyway — belt and suspenders).
    """
    err = analyze_code(code)
    if err is not None:
        raise SandboxError(err)

    writer = _CappedWriter(output_limit)
    namespace = {"__name__": "__main__", "__builtins__": safe_builtins()}
    try:
        with contextlib.redirect_stdout(writer):
            exec(compile(code, "<sandbox>", "exec"), namespace)
    except BaseException as exc:                # noqa: BLE001 - wrap EVERYTHING
        raise SandboxError(f"{type(exc).__name__}: {exc}") from exc

    text = writer.getvalue()
    if writer._overflow:                         # noqa: SLF001 - our own writer
        text += f"\n[output truncated at {output_limit} chars]"
    return text


# ---------------------------------------------------------------------------
# CLI entry point (spawned by the python tool, isolated interpreter)
# ---------------------------------------------------------------------------


def main(argv: Optional[list] = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    code = sys.stdin.read()

    err = analyze_code(code)
    if err is not None:
        print(err, file=sys.stderr)
        return 3

    try:
        output = execute_sandboxed(code)
    except SandboxError as exc:
        print(f"TOOL ERROR: {exc}", file=sys.stderr)
        return 2

    sys.stdout.write(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())