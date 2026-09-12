# Phase 19 — Chatbot Mode

MYGPT stops *completing* text and starts **talking to you**. The secret:
chat is prompt-engineering + history management on top of the language
model — nothing more. MODEL stays separate from the chat APPLICATION
(project rule).

## 1. The idea

```
<SYSTEM>You are MyGPT.
<USER>Hello
<ASSISTANT>Hello! How can I help?        ← the model CONTINUES from here;
                                            that continuation is the reply
```

The **formatter** (`prompt_format.py`) renders history into one prompt, the
**sampler** (Phase 17) generates the assistant continuation, and the
**conversation** (`conversation.py`) manages the rolling history.

## 2. Marker adaptation (a real char-level lesson)

The brief's angle-bracket tokens (`<SYSTEM>`) live in the Phase 4 BPE
tokenizer — but Phases 14–18 train on the **character** pipeline, whose
vocab is just corpus characters, and `data/raw` usually has no `<` or `>`.
`default_markers(stoi)` picks what actually fits:

| vocab has | markers used |
|---|---|
| `<` and `>` | `"<SYSTEM>\n"` (tag style, brief-faithful) |
| `:` only | `"SYSTEM:\n"` (label style) |
| neither | `"SYSTEM\n"` |
This keeps the Rule-4 promise: never feed chars the tokenizer can't encode.

## 3. Context-window management (`conversation.py`)

A model sees only `block_size` tokens, but conversations grow forever.
Every turn: keep the **system** prompt, **drop the oldest** non-system
turns, **trim from the left** — all with a token-count callback so the
BPE tokenizer (Phase 4) can swap in without changing the code.

## 4. The chat CLI

```bash
python phase19/chat.py --checkpoint checkpoints/gptb18_last.pt \
    --system "You are a tiny Alice chatbot." --temperature 0.8 --top-p 0.9
```
- type freely, `exit`/`quit`/`Ctrl+C` to leave
- uses your Phase 17 sampling dials + Phase 16 checkpoint loading
- verified here end-to-end (piped 2-turn session ran cleanly)

*(Demo output honesty: on 689 chars the replies are memorized/recombined
corpus text. That IS the model — smaller data, less sense. The UI phase
(20) and real data fix the impression, not the architecture.)*

## 5. Tests (13)

- ✅ formatter renders the brief's example exactly, order-preserving
- ✅ Conversation enforces system-first regardless of add order
- ✅ markers adapt to the vocabulary (3 vocab profiles)
- ✅ history renders; unknown role/empty message/missing markers rejected
- ✅ **truncation**: system survives, oldest dropped, newest kept, limit respected, `clear()` works

## 6. Before Phase 20

1. Why is the system prompt *never* truncated?
2. Which marker style does your corpus use, and why?
3. What sets the "personality" of the chatbot?

Next: **Phase 20 — the Streamlit chat UI** (a clean local web interface to
MYGPT: new/clear conversation, temperature / top-k / top-p sliders, token
stats — all against YOUR locally loaded weights, no external APIs).