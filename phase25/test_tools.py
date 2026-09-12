"""Phase 25 tests — the tools + the agent loop.

Split roughly into:
  1. config          — the tools: section builds/validates (Rule 6).
  2. calc            — safe arithmetic, including the AST allow-list.
  3. python sandbox  — what runs, what is BLOCKED, the timeout, the cap.
  4. files           — read/list inside the root, traversal rejected.
  5. search          — the tool wired to a real (tiny) Phase-24 index.
  6. agent loop      — the model<->tool loop with a SCRIPTED completer
                       (deterministic; no training needed).
  7. transcripts     — the SFT data generator (deterministic, real outputs).
  8. end-to-end      — a tiny model TRAINED to call tools, then asked a
                       memorised question through the full agent (the point
                       of Phase 25, on a scale that fits a CPU test).

Rule 9 discipline: the end-to-end test only asserts questions that came
OUT of the training transcripts (memorisation), never genuine reasoning.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from mygpt.config import Config, ConfigError
from phase25.agent import (
    Agent,
    AgentResult,
    ModelCompleter,
    ScriptedCompleter,
    parse_answer,
    parse_tool_call,
)
from phase25.tools import (
    CalculatorTool,
    FilesTool,
    PythonTool,
    SearchTool,
    Tool,
    ToolError,
    build_tools,
    describe_tools,
)
from phase25.transcripts import (
    check_examples_fit,
    make_tool_transcripts,
    to_sft_examples,
)

CPU = "cpu"


def make_tools_cfg(**overrides):
    return Config.from_dict({"tools": overrides or {}}).tools


# ---------------------------------------------------------------------------
# 1. config
# ---------------------------------------------------------------------------


class TestToolsConfig:
    def test_defaults_build_all_four_tools(self):
        cfg = make_tools_cfg()
        tools = build_tools(cfg)
        assert set(tools) == {"calc", "python", "files", "search"}
        assert "calc EXPR" in describe_tools(tools)
        assert "search QUERY" in describe_tools(tools)

    def test_enabled_subset(self):
        cfg = make_tools_cfg(enabled=["calc"])
        tools = build_tools(cfg)
        assert set(tools) == {"calc"}

    def test_unknown_tool_name_rejected(self):
        with pytest.raises(ConfigError, match="unknown tool"):
            make_tools_cfg(enabled=["calc", "hack"])

    def test_bad_max_steps_rejected(self):
        with pytest.raises(ConfigError, match="max_steps"):
            make_tools_cfg(max_steps=0)
        with pytest.raises(ConfigError, match="max_steps"):
            make_tools_cfg(max_steps=99)

    def test_bad_timeout_rejected(self):
        with pytest.raises(ConfigError, match="sandbox_timeout_s"):
            make_tools_cfg(sandbox_timeout_s=0)

    def test_roundtrip_via_yaml_dict(self):
        raw = {"tools": {"enabled": ["calc"], "max_steps": 3},
               "description": "t"}
        cfg = Config.from_dict(raw)
        assert cfg.tools.max_steps == 3
        assert cfg.to_dict()["tools"]["enabled"] == ["calc"]
        assert "tools     :" in cfg.summary()

    def test_unknown_root_section_rejected(self):
        with pytest.raises(ConfigError, match="Unknown key"):
            Config.from_dict({"toolz": {}})


# ---------------------------------------------------------------------------
# 2. calc — safe arithmetic
# ---------------------------------------------------------------------------


class TestCalculator:
    def setup_method(self):
        self.tool = CalculatorTool()

    @pytest.mark.parametrize("expr,expected", [
        ("2+3*4", "14"), ("(2+3)*4", "20"), ("2**10", "1024"),
        ("-7+3", "-4"), ("10//3", "3"), ("10%3", "1"),
        ("1.5*2", "3"), ("7/2", "3.5"), ("1/3", "0.333333"),
        ("sqrt(16)", "4"), ("abs(-5)", "5"), ("min(3,1,2)", "1"),
        ("max(4,9)", "9"), ("round(2.6)", "3"), ("len('abc')", "3"),
        ("sum([1,2,3])", "6"), ("pow(2,5)", "32"),
    ])
    def test_arithmetic(self, expr, expected):
        assert self.tool.run(expr) == expected

    @pytest.mark.parametrize("expr,fragment", [
        ("1/0", "division by zero"),
        ("1//0", "by zero"),
        ("%", "bad expression"),
        ("", "needs an expression"),
    ])
    def test_errors_are_strings_not_crashes(self, expr, fragment):
        result = self.tool.run(expr)
        assert isinstance(result, str)
        assert result.startswith("TOOL ERROR:")
        assert fragment in result

    @pytest.mark.parametrize("expr", [
        "__import__('os')", "os", "a.b", "eval('1+1')", "lambda: 1",
        "import os", "x = 5", "print('x')", "[x for x in range(3)]",
    ])
    def test_security_rejections(self, expr):
        result = self.tool.run(expr)
        assert result.startswith("TOOL ERROR:"), f"should reject: {expr}"


# ---------------------------------------------------------------------------
# 3. python — the restricted sandbox
# ---------------------------------------------------------------------------


class TestPythonSandbox:
    def setup_method(self):
        self.tool = PythonTool(timeout_s=2.0, output_limit=500)

    def test_simple_program(self):
        assert self.tool.run("print(sum(range(1,11)))") == "55"

    def test_arithmetic(self):
        assert self.tool.run("print(3 + 4 * 2)") == "11"

    def test_list_comprehension(self):
        assert self.tool.run("print(sum(i*i for i in range(1,6)))") == "55"

    def test_local_variables(self):
        assert self.tool.run("x = 5\nprint(x + 1)") == "6"

    def test_no_print_means_no_output(self):
        assert self.tool.run("sum(range(1,11))") == "(no output)"

    @pytest.mark.parametrize("code,fragment", [
        ("import os", "import"),
        ("from math import sqrt", "import"),
        ("__import__('os')", "not allowed"),
        ("open('/etc/hostname')", "open"),
        ("'abc'.upper()", "attribute access"),
        ("os", "name"),
        ("print(getattr([] , 'pop'))", "getattr"),
        ("x = lambda: 1", "lambda"),
    ])
    def test_blocked_code_is_rejected(self, code, fragment):
        result = self.tool.run(code)
        assert result.startswith("TOOL ERROR:"), f"should block: {code}"
        assert fragment in result, f"message should mention {fragment}: {result}"

    def test_timeout_kills_infinite_loop(self):
        tool = PythonTool(timeout_s=0.5, output_limit=500)
        result = tool.run("while True:\n    pass")
        assert "timed out" in result

    def test_output_cap(self):
        tool = PythonTool(timeout_s=2.0, output_limit=40)
        result = tool.run("print('x' * 500)")
        assert len(result) <= 80
        assert "truncated" in result

    def test_runtime_error_is_a_string(self):
        result = self.tool.run("print(1 / 0)")
        assert result.startswith("TOOL ERROR:")


# ---------------------------------------------------------------------------
# 4. files — rooted read/list with traversal protection
# ---------------------------------------------------------------------------


@pytest.fixture
def files_tool(tmp_path: Path):
    root = tmp_path / "root"
    root.mkdir()
    (root / "note.txt").write_text("hello world", encoding="utf-8")
    (root / "sub").mkdir()
    (root / "sub" / "deep.txt").write_text("deep", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("top secret", encoding="utf-8")
    return FilesTool(root=str(root))


class TestFiles:
    def test_read_inside_root(self, files_tool):
        assert files_tool.run("read note.txt") == "hello world"

    def test_read_subdirectory(self, files_tool):
        assert files_tool.run("read sub/deep.txt") == "deep"

    def test_read_missing_file(self, files_tool):
        assert files_tool.run("read nope.txt").startswith("TOOL ERROR: not a file")

    def test_list(self, files_tool):
        out = files_tool.run("list .")
        assert "note.txt" in out and "sub/" in out

    def test_traversal_rejected(self, files_tool):
        result = files_tool.run("read ../secret.txt")
        assert result.startswith("TOOL ERROR:")
        assert "escapes" in result

    def test_traversal_dotdot_list_rejected(self, files_tool):
        result = files_tool.run("list ../")
        assert result.startswith("TOOL ERROR:")

    def test_unknown_command(self, files_tool):
        result = files_tool.run("delete note.txt")
        assert "unknown files command" in result


# ---------------------------------------------------------------------------
# 5. search — the tool over a real (tiny) Phase-24 index
# ---------------------------------------------------------------------------


def _tiny_index(tmp_path: Path) -> Path:
    """Build a 4-document lexical index with phase24's own machinery."""
    from phase24.retriever import build_index

    docs = [
        "The white rabbit runs down the rabbit hole.",
        "The queen of hearts bakes tarts.",
        "A pack of cards plays in the garden.",
        "The hatter pours tea at the mad tea party.",
    ]
    sources = [f"doc{i}.txt" for i in range(len(docs))]
    store, embedder, _ = build_index(docs, sources, chunk_size=200,
                                     chunk_overlap=0, min_chunk_chars=1,
                                     embed_mode="lexical")
    index_dir = tmp_path / "index"
    store.save(str(index_dir),
               extra_meta={"embed_mode": "lexical", "n_documents": len(docs)})
    return index_dir


class TestSearch:
    def test_relevant_hit_is_first(self, tmp_path: Path):
        SearchTool._CACHE.clear()
        tool = SearchTool(index_dir=str(_tiny_index(tmp_path)))
        result = tool.run("rabbit hole")
        assert result.startswith("1. [doc0.txt]")
        assert "rabbit" in result

    def test_origin_is_reported(self, tmp_path: Path):
        SearchTool._CACHE.clear()
        tool = SearchTool(index_dir=str(_tiny_index(tmp_path)))
        result = tool.run("tea party")
        assert "doc3.txt" in result

    def test_no_query(self, tmp_path: Path):
        SearchTool._CACHE.clear()
        tool = SearchTool(index_dir=str(_tiny_index(tmp_path)))
        assert "needs a query" in tool.run("   ")

    def test_missing_index_reports_clearly(self, tmp_path: Path):
        SearchTool._CACHE.clear()
        tool = SearchTool(index_dir=str(tmp_path / "nowhere"))
        result = tool.run("rabbit")
        assert result.startswith("TOOL ERROR:")
        assert "search index not found" in result


# ---------------------------------------------------------------------------
# 6. the agent loop (scripted model, no training)
# ---------------------------------------------------------------------------


def _agent_cfg(**overrides):
    defaults = dict(max_steps=5, max_new_tokens=64, enabled=["calc"],
                    sandbox_timeout_s=2.0, sandbox_output_limit=500,
                    files_root=".", search_index_dir="rag_index",
                    gen_transcripts=2, transcript_seed=1)
    defaults.update(overrides)
    return Config.from_dict({"tools": defaults}).tools


def _calc_agent(completer, **cfg_overrides):
    cfg = _agent_cfg(**cfg_overrides)
    tools = {"calc": CalculatorTool()}
    return Agent(completer, tools, cfg), tools, cfg


class TestAgentLoop:
    def test_tool_call_and_answer(self):
        calls = {}

        def sequencer(step, prompt):
            calls[step] = prompt
            if step == 1:
                return "TOOL: calc 42+1\n"
            return "ANSWER: the answer is 43.\n"

        agent, _, _ = _calc_agent(ScriptedCompleter(sequencer))
        outcome = agent.run("What is 42 plus 1?")
        assert isinstance(outcome, AgentResult)
        assert outcome.completed
        assert len(outcome.steps) == 1
        step = outcome.steps[0]
        assert (step.tool, step.args) == ("calc", "42+1")
        assert step.ok and step.result == "43"
        assert outcome.final_answer == "the answer is 43."
        # the result was injected into the second prompt
        assert "RESULT: 43" in calls[2]

    def test_plain_text_answer_without_tools(self):
        agent, _, _ = _calc_agent(ScriptedCompleter(
            lambda step, prompt: "just some text, no tools here."))
        outcome = agent.run("hi")
        assert outcome.completed and not outcome.steps
        assert outcome.final_answer == "just some text, no tools here."

    def test_answer_marker_parsed(self):
        agent, _, _ = _calc_agent(ScriptedCompleter(
            lambda step, prompt: "ANSWER: 42\n"))
        outcome = agent.run("what is it?")
        assert outcome.final_answer == "42"

    def test_unknown_tool_is_an_error_result(self):
        def sequencer(step, prompt):
            if step == 1:
                return "TOOL: nope 1+1\n"
            return "ANSWER: done.\n"

        agent, _, _ = _calc_agent(ScriptedCompleter(sequencer))
        outcome = agent.run("q")
        assert len(outcome.steps) == 1
        assert not outcome.steps[0].ok
        assert "unknown tool 'nope'" in outcome.steps[0].result
        assert outcome.final_answer == "done."

    def test_step_limit_hit(self):
        agent, _, _ = _calc_agent(
            ScriptedCompleter(lambda step, prompt: "TOOL: calc 1+1\n"),
            max_steps=3)
        outcome = agent.run("loop forever")
        assert not outcome.completed
        assert len(outcome.steps) == 3
        assert outcome.final_answer.startswith("AGENT ERROR")

    def test_tool_crash_contained(self):
        class Boom(Tool):
            name = "boom"
            usage = "X"

            def run(self, args):
                raise RuntimeError("kaboom")

        cfg = _agent_cfg()
        agent = Agent(ScriptedCompleter(
            lambda step, prompt: "TOOL: boom 1\n" if step == 1 else "ANSWER: ok\n"),
            {"boom": Boom()}, cfg)
        outcome = agent.run("q")
        assert len(outcome.steps) == 1
        assert "TOOL ERROR: RuntimeError: kaboom" in outcome.steps[0].result
        assert outcome.final_answer == "ok"

    def test_parser(self):
        assert parse_tool_call("TOOL: calc 2+2") == ("calc", "2+2")
        assert parse_tool_call("hello\nTOOL: search rabbit hole\nbye") == \
            ("search", "rabbit hole")
        assert parse_tool_call("no tools here") is None
        assert parse_answer("ANSWER: five") == "five"
        assert parse_answer("boring text") == "boring text"

    def test_search_tool_inside_the_loop(self, tmp_path: Path):
        SearchTool._CACHE.clear()
        index = _tiny_index(tmp_path)
        calls = []

        def sequencer(step, prompt):
            calls.append(prompt)
            if step == 1:
                return "TOOL: search rabbit\n"
            return "ANSWER: the answer is in doc0.txt.\n"

        cfg = _agent_cfg(enabled=["search"], search_index_dir=str(index))
        agent = Agent(ScriptedCompleter(sequencer),
                      {"search": SearchTool(index_dir=str(index))}, cfg)
        outcome = agent.run("Where does the rabbit go?")
        assert len(outcome.steps) == 1
        assert outcome.steps[0].tool == "search"
        assert "doc0.txt" in outcome.steps[0].result
        assert outcome.final_answer == "the answer is in doc0.txt."


# ---------------------------------------------------------------------------
# 7. transcripts — the SFT generator
# ---------------------------------------------------------------------------


class TestTranscripts:
    def make_tools(self):
        cfg = make_tools_cfg()
        return build_tools(cfg)

    def test_deterministic(self):
        tools = self.make_tools()
        a = make_tool_transcripts(6, seed=7, tools=tools, kinds=["calc"])
        b = make_tool_transcripts(6, seed=7, tools=tools, kinds=["calc"])
        assert a == b

    def test_results_come_from_the_real_tools(self):
        tools = self.make_tools()
        truths = make_tool_transcripts(6, seed=7, tools=tools,
                                       kinds=["calc", "python"])
        for t in truths:
            result = tools[t["tool"]].run(t["args"])
            expected = result.strip()
            if len(expected) > 40:
                expected = expected[:40] + "..."
            assert t["result"] == expected
            assert t["answer"].startswith("the answer is")

    def test_search_skipped_without_index(self):
        tools = self.make_tools()
        with pytest.raises(Exception):
            make_tool_transcripts(1, seed=1, tools=tools, kinds=["search"],
                                  search_index_dir=None)
        # with a mix, the run still works (search silently skipped)
        truths = make_tool_transcripts(6, seed=2, tools=tools,
                                       kinds=["search", "calc"],
                                       search_index_dir=None)
        assert truths and all(t["tool"] != "search" for t in truths)

    def test_sft_examples_split(self):
        tools = self.make_tools()
        truths = make_tool_transcripts(4, seed=3, tools=tools,
                                       kinds=["calc", "python"])
        examples = to_sft_examples(truths, "SYS.")
        assert len(examples) == 2 * len(truths)
        for i, ex in enumerate(examples):
            assert set(ex) == {"instruction", "input", "output"}
            if i % 2 == 0:
                assert ex["output"].startswith("TOOL: ")
            else:
                assert ex["output"].startswith("ANSWER: ")
                assert "RESULT: " in ex["instruction"]

    def test_fit_check(self):
        from phase23.data import build_vocab_from_examples
        tools = self.make_tools()
        truths = make_tool_transcripts(4, seed=5, tools=tools,
                                       kinds=["calc", "python"])
        examples = to_sft_examples(truths, "SYS.")
        stoi, _ = build_vocab_from_examples(examples)
        longest = check_examples_fit(examples, stoi, seq_len=256, block_size=256)
        assert longest > 0
        with pytest.raises(ConfigError, match="truncated"):
            check_examples_fit(examples, stoi, seq_len=8, block_size=8)

    def test_all_kinds_included_with_index(self, tmp_path: Path):
        SearchTool._CACHE.clear()
        index = _tiny_index(tmp_path)
        cfg = make_tools_cfg(search_index_dir=str(index), enabled=[
            "calc", "python", "files", "search"])
        tools = build_tools(cfg)
        truths = make_tool_transcripts(12, seed=11, tools=tools,
                                       search_index_dir=str(index))
        kinds = {t["tool"] for t in truths}
        assert "calc" in kinds and "python" in kinds
        haystack = " ".join(t["result"] for t in truths)
        assert any("[" in r and "]" in r for r in
                   [t["result"] for t in truths if t["tool"] == "search"])


# ---------------------------------------------------------------------------
# 8. end-to-end: a tiny model really trained to call a tool
# ---------------------------------------------------------------------------

# A small model learns the tool protocol only by MEMORISING examples, so the
# training transcripts come from a tiny pool of (a, b) pairs (each question
# -> call -> answer example repeats several times). 2L/96d/650 iters
# memorises the whole set exactly on a CPU in under a minute.
E2E_CALC_POOL = [(6, 7), (12, 4), (3, 8), (15, 3), (25, 4), (81, 9)]
E2E = dict(gen_transcripts=40, transcript_seed=9, block_size=256, seq_len=256,
           n_layer=2, n_head=2, n_embd=96, max_iters=650, batch=8,
           lr=3.0e-4, warmup=80, min_lr=1e-5)


def test_trained_agent_calls_tools_end_to_end(tmp_path: Path):
    """Train a tiny GPT on tool transcripts, then drive the REAL agent loop.

    The test first finds a calc question the trained model reproduces
    EXACTLY (args and answer) and asserts that whole chain works: the model
    emits "TOOL: calc <args>", the agent executes the REAL calculator, feeds
    the RESULT back, and the model answers "the answer is <n>." If the tiny
    model merely approximates args (it can, Rule 9), the tool result won't
    match the utterance and the question just doesn't qualify — the test
    requires at least one *exact* memorisation to pass, which is the honest
    claim a small model can support.
    """
    from mygpt.repro import set_seed
    from phase12.gpt import GPT, GPTConfig, count_parameters
    from phase23.data import InstructionDataset, build_vocab_from_examples
    from phase23.trainer_sft import SFTTrainer
    from phase25.transcripts import make_system_prompt as sp_fn

    set_seed(42)

    tools = {"calc": CalculatorTool()}
    truths = make_tool_transcripts(E2E["gen_transcripts"], E2E["transcript_seed"],
                                   tools=tools, kinds=["calc"],
                                   calc_pool=E2E_CALC_POOL)
    assert {t["tool"] for t in truths} == {"calc"}
    system = sp_fn(tools)
    examples = to_sft_examples(truths, system)
    stoi, itos = build_vocab_from_examples(examples)
    pad_id = stoi.get(" ", 0)

    train_ds = InstructionDataset(examples, stoi, seq_len=E2E["seq_len"],
                                  block_size=E2E["block_size"],
                                  pad_id=pad_id, pack_seed=7, device=CPU)
    mcfg = GPTConfig(vocab_size=len(stoi), block_size=E2E["block_size"],
                     n_layer=E2E["n_layer"], n_head=E2E["n_head"],
                     n_embd=E2E["n_embd"])
    model = GPT(mcfg)
    print(f"[e2e] {count_parameters(model):,} params, "
          f"{len(train_ds)} windows, {len(truths)} transcripts")

    trainer = SFTTrainer(
        model, train_ds, None,
        device=torch.device(CPU),
        batch_size=E2E["batch"],
        learning_rate=E2E["lr"],
        weight_decay=0.1,
        grad_clip=1.0,
        max_iters=E2E["max_iters"],
        warmup_iters=E2E["warmup"],
        min_lr=E2E["min_lr"],
        eval_interval=10**9, eval_iters=1, log_interval=10**9,
        save_interval=10**9, early_stop_patience=0,
        run_dir=str(tmp_path / "cp"),
        run_name="e2e", dtype="fp32", seed=42,
    )
    trainer.run()

    cfg = make_tools_cfg()
    matched = 0
    for q in truths:                      # probe in generation order
        if q["tool"] != "calc":
            continue
        completer = ModelCompleter(model, stoi, itos, device=CPU,
                                   temperature=1.0, top_k=1, seed=7)
        agent = Agent(completer, tools, cfg, system_prompt=system)
        outcome = agent.run(q["user"])
        exact = (outcome.completed
                 and len(outcome.steps) == 1
                 and outcome.steps[0].tool == q["tool"]
                 and outcome.steps[0].args == q["args"]
                 and outcome.final_answer == q["answer"])
        if exact:
            matched += 1
            # assert the tool chain is REAL: the result the agent fed back
            # matches what the model answered from
            assert outcome.steps[0].result == q["result"]
            assert outcome.steps[0].ok
            if matched >= 3:
                break

    assert matched >= 3, (
        "the tiny model should memorise several pooled calc questions "
        "exactly; none matched — check E2E_* hyper-parameters"
    )