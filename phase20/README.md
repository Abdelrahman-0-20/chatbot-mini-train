# Phase 20 — the Streamlit Chat UI

The final chat deliverable: a clean, local-only web interface for MYGPT.

## 1. Layout (opinionated but minimal)

- **Sidebar** — model selection (any checkpoint in `checkpoints/`, newest
  last), data config, and the generation dials: temperature, top-p, top-k,
  max tokens, plus **New conversation**.
- **Main** — a chat transcript (`st.chat_message`), an input box, and a
  **typewriter reply** (token-by-token streaming via `st.write_stream`).
- **Stats line** — prompt tokens, reply length, tokens/sec — recorded from
  the live stream.

Nothing colorful, nothing animated on purpose — a professional local tool.

## 2. Architecture discipline

| file | role |
|---|---|
| `engine.py` | streamlit-FREE core: `load_mygpt` (phase 16 checkpoint + corpus vocab), prompt building (phase 19), `stream_generate` (phase 17), `trim_at_markers` |
| `streamlit_app.py` | the UI only: wires `st.*` around the engine |
| `test_engine.py` | 11 tests that run WITHOUT streamlit installed |

Exactly ONE external UI library (Streamlit), **zero external model APIs**:
the app loads your local checkpoint and your local corpus pipeline.

## 3. Verified

- 11 engine tests pass; full project suite **381 passed**.
- The app boots headlessly (`--server.headless=true`) and its health
  endpoint answers `ok`.
- Context management reuses Phase 19's rule: keep the system prompt, drop
  oldest turns until `prompt + max_new ≤ block_size`.

## 4. Run (Windows)

```bash
.venv\Scripts\python.exe -m pip install streamlit
.venv\Scripts\python.exe -m streamlit run phase20\streamlit_app.py
# open the Local URL streamlit prints (usually http://localhost:8501)
```

Select your trained checkpoint (e.g. `checkpoints\cook\cook-books_last.pt`
after the hard run), say hi, and watch MYGPT stream back.

## 5. Honest note

The UI is as capable as the model inside it: with the 43-book corpus +
the hard config you'll get English-shaped replies; with the tiny demo you
get `dof bof bof`. The interface is done — the intelligence budget is
data + training + (next) the BPE tokenizer.

## 6. Tests (11)

- ✅ token counting & encoding skip unknown chars
- ✅ prompt formatting (system first), reply trim at role markers
- ✅ streaming: one token per step, max-token cap, block-size crop,
  tokens/sec measurement
- ✅ loader errors: missing arch / missing file → clear EngineError

Next on the roadmap: **Phase 21 — profiling & performance engineering**
(measure the forward pass, generation speed, memory — then optimize only
what the numbers say to).