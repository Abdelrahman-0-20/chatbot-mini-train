#!/usr/bin/env python
"""Phase 25 — train tool calling (function-calling SFT).

Turns a pretrained/SFT MYGPT into a model that, inside the Phase-25 agent
loop, can decide to call a tool and then answer from the result. This is
the SAME recipe real API providers use to teach models to call functions:
synthetic transcripts of (request -> tool call -> result -> answer) are
split into masked-response SFT examples (transcripts.to_sft_examples) and
trained with the Phase-23 instruction loop.

Usage (from the project root):
    # smoke test: random-init model, a handful of transcripts, CPU
    python phase25/train_tools.py --config configs/tools_debug.yaml --scratch

    # the real thing: teach your SFT model to call tools
    python phase25/train_tools.py --config configs/tools_small.yaml \
        --base-checkpoint checkpoints/sft/sft-hard49_last.pt \
        --run-name tools-hard49 --device cuda

Wiring:
    corpus vocab (phase2) -> transcripts (REAL tools -> ground-truth results)
      -> SFT examples (phase23 format, response-masked)
      -> SFTTrainer (phase23 loop) -> phase16-format checkpoint
      -> agent demo (phase25 agent loop + phase17 generate)

Deliberately NO external APIs anywhere: the tools are our own (calc,
python sandbox, files, search over the Phase-24 index).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from mygpt.config import Config, ConfigError  # noqa: E402
from mygpt.repro import resolve_device, set_seed  # noqa: E402
from phase2.prepare_data import run_pipeline, train_val_split  # noqa: E402
from phase12.gpt import GPT, GPTConfig, count_parameters  # noqa: E402
from phase16.checkpoint import CheckpointError, load_checkpoint  # noqa: E402
from phase23.data import InstructionDataset, adapt_examples_to_vocab  # noqa: E402
from phase23.trainer_sft import SFTTrainer  # noqa: E402
from phase25.agent import Agent, ModelCompleter, make_system_prompt  # noqa: E402
from phase25.tools import build_tools, describe_tools  # noqa: E402
from phase25.transcripts import (  # noqa: E402
    check_examples_fit,
    make_tool_transcripts,
    to_sft_examples,
)

DEFAULT_TRANSCRIPT_DIR = ROOT / "data" / "tools"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Fine-tune MYGPT to call tools (Phase 25).")
    p.add_argument("--config", default=str(ROOT / "configs" / "tools_debug.yaml"))
    p.add_argument("--gen-transcripts", type=int, default=None,
                   help="override tools.gen_transcripts")
    p.add_argument("--base-checkpoint", default=None,
                   help="phase-16 checkpoint to fine-tune from")
    p.add_argument("--scratch", action="store_true",
                   help="train from a random init (no base checkpoint)")
    p.add_argument("--iters", type=int, default=None)
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--device", default=None, help="auto | cuda | cpu")
    p.add_argument("--dtype", default=None, help="fp32 | fp16 | bf16")
    p.add_argument("--run-name", default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--demo-question", default=None,
                   help="ask the trained agent this (default: a sample from "
                        "the training transcripts)")
    return p.parse_args()


def load_pretrained_for_tools(cfg: Config, vocab_size: int, device,
                              scratch: bool):
    """Same as phase23, but the base may be an SFT *or* a pretrained
    checkpoint: tool training is just another SFT stage.
    """
    if scratch:
        mcfg = GPTConfig(
            vocab_size=vocab_size,
            block_size=cfg.model.block_size,
            n_layer=cfg.model.n_layer,
            n_head=cfg.model.n_head,
            n_embd=cfg.model.n_embd,
            dropout=cfg.model.dropout,
            mlp_expansion=cfg.model.mlp_expansion,
            activation=cfg.model.activation,
            norm_first=cfg.model.norm_first,
            norm_eps=cfg.model.norm_eps,
            tie_weights=cfg.model.tie_weights,
        )
        model = GPT(mcfg).to(device)
        print(f"[tools] random init: {mcfg.summary()}")
        return model, None

    base = cfg.tools.base_checkpoint
    if not base:
        raise ConfigError(
            "no base checkpoint: pass --base-checkpoint (or --scratch for a "
            "random-init demo)"
        )
    try:
        payload = load_checkpoint(base)
    except CheckpointError as exc:
        raise ConfigError(f"cannot load base checkpoint: {exc}") from exc
    arch = payload.get("config", {}).get("arch")
    if arch is None:
        raise ConfigError(
            f"base checkpoint {base} has no architecture; retrain it with "
            "the current phase14/train.py first"
        )
    if arch.get("vocab_size") != vocab_size:
        raise ConfigError(
            f"base checkpoint vocab {arch.get('vocab_size')} != corpus vocab "
            f"{vocab_size}. Retrain on THIS corpus first."
        )
    model = GPT(GPTConfig(**arch)).to(device)
    model.load_state_dict(payload["model_state"])   # weights only (loud on mismatch)
    print(f"[tools] base '{base}' (iter {payload.get('iteration')}) -> "
          f"{arch['n_layer']}L {arch['n_embd']}d, {count_parameters(model):,} params")
    return model, str(base)


def main() -> int:
    args = parse_args()
    cfg = Config.from_yaml(args.config)
    if args.gen_transcripts is not None:
        cfg.tools.gen_transcripts = args.gen_transcripts
    if args.base_checkpoint is not None:
        cfg.tools.base_checkpoint = args.base_checkpoint
    if args.seed is not None:
        cfg.training.seed = args.seed

    set_seed(cfg.training.seed)
    device = torch.device(resolve_device(args.device or cfg.training.device))

    # ---- vocab: SAME corpus as pretraining (weights transfer)
    try:
        result = run_pipeline(config=cfg)
    except ConfigError as exc:
        print(f"[data] {exc}\n>>> run  python phase2/run.py --sample")
        return 2
    stoi, itos = result.stoi, result.itos
    print(f"[tools] corpus vocab: {len(stoi)} chars")

    # ---- tools (the real, sandboxed capabilities)
    tools = build_tools(cfg.tools)
    print(f"[tools] enabled: {describe_tools(tools)}")

    # ---- transcripts: real tools compute the ground-truth results
    truths = make_tool_transcripts(
        cfg.tools.gen_transcripts,
        cfg.tools.transcript_seed,
        tools=tools,
        kinds=cfg.tools.enabled,
        search_index_dir=cfg.tools.search_index_dir,
    )
    DEFAULT_TRANSCRIPT_DIR.mkdir(parents=True, exist_ok=True)
    truth_path = DEFAULT_TRANSCRIPT_DIR / "tool_transcripts.jsonl"
    with open(truth_path, "w", encoding="utf-8") as fh:
        for t in truths:
            fh.write(json.dumps(t, ensure_ascii=False) + "\n")
    print(f"[tools] transcripts: {len(truths)} (seed {cfg.tools.transcript_seed})"
          f" -> {truth_path}")

    # ---- SFT examples (phase-23 schema) with counted vocabulary drops
    system_prompt = make_system_prompt(tools)
    examples = to_sft_examples(truths, system_prompt)
    kept, report = adapt_examples_to_vocab(
        examples, stoi, drop=cfg.sft.drop_unknown_chars
    )
    print(f"[tools] sft examples: {report['total']} total, {report['kept']} "
          f"usable, {report['dropped']} dropped "
          f"(by field {report['dropped_by']})")
    if not kept:
        print(">>> no examples survived vocabulary filtering")
        return 2
    longest = check_examples_fit(kept, stoi, cfg.data.seq_len,
                                 cfg.model.block_size)
    print(f"[tools] system prompt ({len(system_prompt)} chars) | longest "
          f"example {longest} tokens (seq_len {cfg.data.seq_len})")

    train_ex, val_ex = train_val_split(kept, cfg.sft.val_fraction,
                                       cfg.training.seed)
    train_ds = InstructionDataset(
        train_ex, stoi, seq_len=cfg.data.seq_len,
        block_size=cfg.model.block_size, pack_seed=cfg.training.seed,
        device=str(device),
    )
    val_ds = InstructionDataset(
        val_ex, stoi, seq_len=cfg.data.seq_len,
        block_size=cfg.model.block_size, pack_seed=cfg.training.seed,
        device=str(device),
    ) if val_ex else None
    print(f"[tools] train {len(train_ex)} examples -> {len(train_ds)} windows | "
          f"val {len(val_ex)} examples -> {len(val_ds) if val_ds else 0} windows")

    # ---- model + trainer (the SAME loop as Phase 23)
    model, base_path = load_pretrained_for_tools(
        cfg, len(stoi), device, args.scratch)

    trainer = SFTTrainer(
        model, train_ds, val_ds,
        device=device,
        batch_size=args.batch or cfg.training.batch_size,
        learning_rate=args.lr or cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
        grad_clip=cfg.training.grad_clip,
        max_iters=args.iters or cfg.training.max_iters,
        warmup_iters=cfg.training.warmup_iters,
        min_lr=cfg.training.min_lr,
        eval_interval=cfg.training.eval_interval,
        eval_iters=cfg.training.eval_iters,
        log_interval=cfg.training.log_interval,
        save_interval=cfg.training.save_interval,
        early_stop_patience=cfg.training.early_stop_patience,
        run_dir=args.out_dir or cfg.training.out_dir,
        run_name=args.run_name or "tools",
        dtype=args.dtype or cfg.training.dtype,
        seed=cfg.training.seed,
    )
    trainer.extra_meta = {
        "kind": "tools",
        "base_checkpoint": base_path,
        "n_transcripts": len(truths),
        "n_examples": report["kept"],
        "enabled_tools": list(cfg.tools.enabled),
        "n_train_windows": len(train_ds),
    }
    print(f"schedule: {trainer.schedule.describe()}")
    print("-" * 72)

    loss0, acc0 = trainer.evaluate()
    print(f"[tools] before: val loss {loss0:.4f}, response acc {acc0:.3f}")
    trainer.run()
    loss1, acc1 = trainer.evaluate()
    print(f"[tools] after : val loss {loss1:.4f}, response acc {acc1:.3f}")

    # ---- demo: run the REAL agent loop with the trained model
    print("-" * 72)
    print("agent demo (greedy, tool calls executed for real):")
    demo_question = args.demo_question
    if demo_question is None:
        sample = truths[0]
        demo_question = sample["user"]
        print(f"  (demo question taken from transcript 0: {demo_question!r})")
    completer = ModelCompleter(
        model, stoi, itos, device=str(device), temperature=1.0, top_k=1,
        seed=cfg.training.seed)
    agent = Agent(completer, tools, cfg.tools, system_prompt=system_prompt)
    outcome = agent.run(demo_question)
    for step in outcome.steps:
        print(f"  TOOL: {step.tool} {step.args} -> {step.result[:60]}")
    print(f"  ANSWER: {outcome.final_answer[:120]}")
    print(f"\nbest val loss: {trainer.best_val if trainer.best_val < 1e30 else 'n/a'}"
          f"  | logs: {trainer.metrics.path}")
    print("chat with the tool model:  python phase25/agent_cli.py "
          "--checkpoint <saved tools checkpoint> --config configs/tools_small.yaml")
    return 0


if __name__ == "__main__":
    sys.exit(main())