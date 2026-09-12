#!/usr/bin/env python
"""Phase 18 — evaluate MYGPT checkpoints (validated format, Phase 16+).

Usage:
    python phase18/evaluate.py --checkpoint checkpoints/gptb17_last.pt
    python phase18/evaluate.py --checkpoint ... --config configs/debug.yaml

Reports: validation CE, perplexity, random baseline, improvement factor,
throughput, GPU memory — with the honest-limitation note (Rule 9).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from mygpt.config import Config  # noqa: E402
from mygpt.repro import resolve_device, set_seed  # noqa: E402
from phase2.prepare_data import run_pipeline  # noqa: E402
from phase12.gpt import GPT  # noqa: E402
from phase14.trainer import gpu_memory_mb  # noqa: E402
from phase16.checkpoint import load_checkpoint  # noqa: E402
from phase18.metrics import evaluate_perplexity, measure_throughput, report  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate MYGPT.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--config", default=str(ROOT / "configs" / "tiny.yaml"))
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--eval-batches", type=int, default=50)
    p.add_argument("--val-split", type=float, default=None,
                   help="override data.val_split (e.g. 0.5 for tiny corpora)")
    p.add_argument("--device", default="auto")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    set_seed(0)
    device = torch.device(resolve_device(args.device))
    cfg = Config.from_yaml(args.config)
    if args.val_split is not None:
        cfg.data.val_split = args.val_split

    result = run_pipeline(config=cfg)
    stoi = result.stoi
    if result.val_dataset is None or len(result.val_dataset) == 0:
        print(">>> no validation data (raise data.val_split) — evaluation "
              "needs a held-out split (Rule: never score on train).")
        return 2

    ckpt = load_checkpoint(args.checkpoint)
    arch = ckpt.get("config", {}).get("arch")
    if arch is None:
        print(">>> checkpoint has no architecture; retrain with the current "
              "phase14/train.py (arch is stored there since Phase 17).")
        return 2
    from phase12.gpt import GPTConfig
    mcfg = GPTConfig(**arch)
    if mcfg.vocab_size != len(stoi):
        print(f">>> checkpoint vocab {mcfg.vocab_size} != pipeline vocab "
              f"{len(stoi)} — train and evaluate on the SAME corpus.")
        return 2

    model = GPT(mcfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    print(f"evaluating {mcfg.summary()} on device {device}")

    ce, ppl = evaluate_perplexity(
        model, result.val_dataset, batch_size=args.batch, device=device,
        eval_batches=args.eval_batches)
    tps, n_tok = measure_throughput(model, result.val_dataset,
                                    batch_size=args.batch, device=device)
    mem = gpu_memory_mb(device)

    # wall-time for the throughput line is implied by measure_throughput;
    # convert back for the report signature:
    elapsed_s = n_tok / tps
    print()
    print(report(ce=ce, ppl=ppl, vocab_size=len(stoi), n_tokens=n_tok,
                 elapsed_s=elapsed_s, device=device, gpu_mem_mb=mem))
    return 0


if __name__ == "__main__":
    sys.exit(main())