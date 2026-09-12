# Phase 23 — Supervised Instruction Tuning (SFT)

Teaches the pretrained model to **answer**, not just to continue text.

## 0. The storyline (why SFT exists)

| Stage | What it does | Data | Where in MYGPT |
|-------|--------------|------|----------------|
| **Pretraining** | learn *language*: grammar, facts, style — next-token prediction on raw books | raw text | Phases 2-16 |
| **SFT (this phase)** | learn *behaviour*: given an instruction, produce a useful answer — supervised imitation of (instruction → answer) pairs | `{instruction, input, output}` | `phase23/` |
| **Alignment** | make the behaviour match human *preferences* (helpful / harmless / honest) | human preference judgments | not yet |
| **RLHF** | alignment via reinforcement learning: train a reward model on preference comparisons, then optimise the policy against it with RL (PPO) | preference pairs → reward model | phase 25+, out of scope here |
| **DPO** | alignment *without* RL: turns the same preference pairs into a plain classification loss on the policy itself | preference pairs | phase 25+, out of scope here |

So: **pretraining** makes the model *able* to talk; **SFT** makes it *willing to
answer in a format*; **alignment** makes it *safe/helpful per human taste*.
SFT alone is NOT alignment — a model that follows instructions can still
hallucinate or be harmful. This phase deliberately stops after SFT.

## 1. The core idea: a masked loss

Pretraining trains on every token. If SFT did the same, the model would keep
doing what it already does — continue text (including continuing *prompts*).
SFT therefore computes cross-entropy **only over the answer (response)
tokens**; prompt tokens carry zero gradient:

```
INSTRUCTION: What is 6 times 7?      <- x  (model sees this)
OUTPUT: the answer is 42.            <- y  (only this is trained)
```

`phase23/data.masked_cross_entropy` implements exactly that. The dataset
returns `(x, y, mask)`; the trainer averages the CE over `mask == 1`
positions. Padding (window tails) and prompts are both masked out.

## 2. What's where

```
phase23/
  data.py         format, synthetic generator, JSONL I/O, vocab adaptation,
                  packed InstructionDataset (x, y, mask), masked CE, response acc
  trainer_sft.py  SFTTrainer: reuses Phases 14-16 machinery, masked objective,
                  fresh optimizer (weights transfer only), "kind": "sft" checkpoints
  train_sft.py    CLI: fine-tune a pretrained checkpoint (or --scratch)
  generate_sft.py CLI: one-shot / interactive instruction inference
  test_sft.py     25 tests (loss descends, response acc > 0.9, greedy
                  generation reproduces answers + format, checkpoint round-trip)
configs/sft_{debug,tiny,small}.yaml
data/instructions/   generated synthetic sets are written here (visible, reproducible)
```

## 3. Run (from the project root)

Smoke test — random init, synthetic instructions, CPU:
```bash
python phase23/train_sft.py --config configs/sft_debug.yaml --scratch
```

Fine-tune your pretrained checkpoint:
```bash
python phase23/train_sft.py --config configs/sft_small.yaml ^
    --base-checkpoint checkpoints/hard49/hard49_last.pt ^
    --run-name sft-hard49 --device cuda
```

Your own instruction file (JSONL rows: `{"instruction", "input", "output"}`):
```bash
python phase23/train_sft.py --config configs/sft_small.yaml ^
    --data data/instructions/my_instructions.jsonl ^
    --base-checkpoint checkpoints/hard49/hard49_last.pt
```

Ask the fine-tuned model:
```bash
python phase23/generate_sft.py --checkpoint checkpoints/sft/sft-hard49_last.pt ^
    --instruction "What is 6 times 7?"
python phase23/generate_sft.py --checkpoint checkpoints/sft/sft-hard49_last.pt --interactive
```

Tests:
```bash
python -m pytest phase23 -q
```

## 4. Notes and honest limits

- **SFT is low-LR, few-steps fine-tuning**: use `learning_rate` roughly
  10-30× below pretraining (`2e-5` for the 25M hard model, `2e-4` for tiny).
- **Vocab must match the base checkpoint**: the SFT run re-derives the char
  vocabulary from the *same* corpus as pretraining; a mismatch fails loudly
  (Rule 4) — retrain the base on this corpus first.
- **Only weights transfer**: a fresh AdamW is built. The pretraining
  optimizer state describes a different objective and is worthless for SFT.
- **`seq_len` must fit the longest example**: windows pack `seq_len + 1`
  tokens; an example longer than that has its RESPONSE TAIL cut off (the
  prompt is kept). If answers look truncated during training ("the an..." and
  nothing more), raise `data.seq_len` above the longest prompt+answer length
  (the debug synthetic set needs ~96; 128/256 in tiny/small are safe).
- **Synthetic data is a demo, not intelligence**: arithmetic/spelling/trivia
  only show the model can *follow the format* (and memorise its task set).
  A small model will NOT reason about anything outside its training data —
  same honest disclaimer as every other phase (Rule 9).
- **No RLHF, no alignment in this phase** — see the table above; both are
  later-phase work on their own datasets.

Next: **Phase 24 — RAG** (retrieve external knowledge at answer time).