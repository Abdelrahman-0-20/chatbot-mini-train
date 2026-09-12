#!/usr/bin/env python
"""Phase 23 — Supervised Instruction Tuning: fine-tune a pretrained MYGPT
on {instruction, input, output} data.

Usage (from the project root):
    # smoke test: random-init model, synthetic instructions, CPU
    python phase23/train_sft.py --config configs/sft_debug.yaml --scratch

    # the real thing: fine-tune your pretrained checkpoint on synthetic data
    python phase23/train_sft.py --config configs/sft_small.yaml

    # or fine-tune on your OWN instruction file (JSONL)
    python phase23/train_sft.py --config configs/sft_small.yaml \
        --data data/instructions/my_instructions.jsonl

Wiring:
    corpus vocab (phase2, SAME corpus as pretraining)
      -> pretrained weights (phase16 checkpoint) / random init (--scratch)
      -> instruction dataset (phase23: packed, response-masked)
      -> SFTTrainer (phase23 loop on the phase14/15/16 machinery)
      -> phase16-format checkpoint tagged "kind": "sft"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from mygpt.config import Config, ConfigError  # noqa: E402
from mygpt.repro import resolve_device, set_seed  # noqa: E402
from phase2.prepare_data import run_pipeline, train_val_split  # noqa: E402
from phase12.gpt import GPT, GPTConfig, count_parameters  # noqa: E402
from phase16.checkpoint import CheckpointError, load_checkpoint  # noqa: E402
from phase17.generation import generate  # noqa: E402
from phase23.data import (  # noqa: E402
    InstructionDataset,
    adapt_examples_to_vocab,
    format_prompt,
    load_jsonl,
    make_synthetic_instructions,
    save_jsonl,
)
from phase23.trainer_sft import SFTTrainer  # noqa: E402

DEFAULT_INSTRUCTION_DIR = ROOT / "data" / "instructions"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fine-tune MYGPT with SFT (Phase 23).")
    p.add_argument("--config", default=str(ROOT / "configs" / "sft_tiny.yaml"))
    p.add_argument("--data", default=None, help="instruction JSONL "
                   "(overrides sft.data_file)")
    p.add_argument("--gen-synthetic", type=int, default=None,
                   help="generate N synthetic instructions (overrides "
                        "sft.gen_synthetic)")
    p.add_argument("--base-checkpoint", default=None,
                   help="pretrained phase-16 checkpoint to fine-tune from")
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
    return p.parse_args()


def build_instruction_data(cfg: Config):
    """Returns (examples, source_description): from data_file or synthetic."""
    sft = cfg.sft
    if sft.data_file is not None:
        examples = load_jsonl(sft.data_file)
        return examples, f"file {sft.data_file}"
    examples = make_synthetic_instructions(sft.gen_synthetic, sft.synthetic_seed)
    # persist the generated set so the run is visible and reproducible
    out = DEFAULT_INSTRUCTION_DIR / f"sft_synthetic_{sft.gen_synthetic}.jsonl"
    save_jsonl(examples, str(out))
    return examples, f"synthetic ({sft.gen_synthetic} examples -> {out})"


def load_pretrained(cfg: Config, vocab_size: int, device, scratch: bool):
    """Reconstruct the arch: from the base checkpoint, or from the config."""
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
        print(f"[sft] random init: {mcfg.summary()}")
        return model, None

    base = cfg.sft.base_checkpoint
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
            f"{vocab_size}: the pretrained model was built on a different "
            "corpus. Retrain on THIS corpus, then fine-tune."
        )
    model = GPT(GPTConfig(**arch)).to(device)
    model.load_state_dict(payload["model_state"])   # weights only (Rule 4: loud on shape mismatch)
    print(f"[sft] base '{base}' (iter {payload.get('iteration')}) -> {arch['n_layer']}L "
          f"{arch['n_embd']}d, {count_parameters(model):,} params")
    return model, str(base)


def main() -> int:
    args = parse_args()
    cfg = Config.from_yaml(args.config)
    if args.data is not None:
        cfg.sft.data_file = args.data
        cfg.sft.gen_synthetic = 0
    if args.gen_synthetic is not None:
        if args.data is not None:
            print(">>> --data and --gen-synthetic are mutually exclusive")
            return 2
        cfg.sft.data_file = None
        cfg.sft.gen_synthetic = args.gen_synthetic
    if args.base_checkpoint is not None:
        cfg.sft.base_checkpoint = args.base_checkpoint
    if args.seed is not None:
        cfg.training.seed = args.seed

    set_seed(cfg.training.seed)
    device = torch.device(resolve_device(args.device or cfg.training.device))

    # ---- vocab: the SAME corpus as pretraining (weights transfer requires it)
    try:
        result = run_pipeline(config=cfg)
    except ConfigError as exc:
        print(f"[data] {exc}\n>>> run  python phase2/run.py --sample")
        return 2
    stoi, itos = result.stoi, result.itos
    print(f"[sft] corpus vocab: {len(stoi)} chars (data_path={cfg.data.data_path})")

    # ---- instruction data
    examples, source = build_instruction_data(cfg)
    kept, report = adapt_examples_to_vocab(
        examples, stoi, drop=cfg.sft.drop_unknown_chars
    )
    print(f"[sft] instructions: {report['total']} loaded from {source}, "
          f"{report['kept']} usable, {report['dropped']} dropped "
          f"(by field {report['dropped_by']})")
    if report["sample_unknown_chars"]:
        print(f"      unknown chars seen: {report['sample_unknown_chars']}")
    if not kept:
        print(">>> no usable instructions (all dropped); nothing to train on")
        return 2

    # ---- split at the EXAMPLE level (SFT validates on instructions)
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
    print(f"[sft] train {len(train_ex)} examples -> {len(train_ds)} windows | "
          f"val {len(val_ex)} examples -> {len(val_ds) if val_ds else 0} windows | "
          f"seq_len {cfg.data.seq_len} (block {cfg.model.block_size})")

    # ---- model: base weights (or scratch)
    model, base_path = load_pretrained(cfg, len(stoi), device, args.scratch)

    # ---- trainer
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
        run_name=args.run_name or "sft",
        dtype=args.dtype or cfg.training.dtype,
        seed=cfg.training.seed,
    )
    trainer.extra_meta = {
        "kind": "sft",
        "base_checkpoint": base_path,
        "n_examples": report["kept"],
        "n_train_windows": len(train_ds),
        "n_val_windows": len(val_ds) if val_ds else 0,
        "data_source": source,
    }
    print(f"schedule: {trainer.schedule.describe()}")
    print("-" * 72)

    loss0, acc0 = trainer.evaluate()
    print(f"[sft] before: val loss {loss0:.4f}, response acc {acc0:.3f}")
    trainer.run()
    loss1, acc1 = trainer.evaluate()
    print(f"[sft] after : val loss {loss1:.4f}, response acc {acc1:.3f}")

    # ---- sample replies so the behaviour is VISIBLE (Rule: no magic)
    model.eval()
    print("-" * 72)
    print("sample replies (greedy):")
    sample_prompts = [format_prompt(p, "") for p in cfg.sft.eval_prompts]
    for ex in val_ex[:3]:
        sample_prompts.append(
            format_prompt(ex["instruction"], ex.get("input", ""))
        )
    for text in sample_prompts:
        if not text:
            continue
        ids = [stoi[c] for c in text if c in stoi]
        if not ids:
            continue
        prompt_ids = torch.tensor(ids, dtype=torch.long).unsqueeze(0).to(device)
        with torch.no_grad():
            out, _ = generate(model, prompt_ids, max_new_tokens=60,
                              temperature=1.0, top_k=1)
        reply = "".join(itos[i] for i in out[0].tolist())[len(text):]
        print(f"  IN:  {text.splitlines()[0][:60]}")
        print(f"  OUT: {reply.strip()[:80]}")
    print(f"\nbest val loss: {trainer.best_val if trainer.best_val < 1e30 else 'n/a'}"
          f"  | logs: {trainer.metrics.path}")
    print("now chat with the SFT model:  python phase23/generate_sft.py "
          "--checkpoint <saved sft checkpoint>")
    return 0


if __name__ == "__main__":
    sys.exit(main())