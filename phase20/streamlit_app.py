"""Phase 20 — the Streamlit chat UI (local only).

Run:  streamlit run phase20/streamlit_app.py     (then open the URL it prints)

Clean, professional, no extra colors/animation. Speaks ONLY to the locally
loaded MYGPT checkpoint — no external model APIs.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from phase20.engine import (  # noqa: E402
    EngineError,
    count_tokens,
    encode_prompt,
    format_messages,
    load_mygpt,
    stream_generate,
    trim_at_markers,
)

st.set_page_config(page_title="MYGPT", page_icon="📖", layout="centered")

CHECKPOINT_DIR = ROOT / "checkpoints"
CONFIG_DIR = ROOT / "configs"
SYSTEM_PROMPT = "You are MYGPT, a chatbot trained on classic books."


def available_checkpoints() -> list:
    if not CHECKPOINT_DIR.exists():
        return []
    return sorted(str(p) for p in CHECKPOINT_DIR.rglob("*.pt") if p.is_file())


def available_configs() -> list:
    if not CONFIG_DIR.exists():
        return []
    return sorted(str(p) for p in CONFIG_DIR.glob("*.yaml") if p.is_file())


@st.cache_resource(show_spinner="Loading MYGPT…")
def get_engine(checkpoint: str, config: str) -> dict:
    return load_mygpt(checkpoint, config)


def streaming_block(model, ids, itos, max_new, temperature, top_k, top_p):
    """Yield tokens one at a time AND record tokens/sec for the caption."""
    parts: list = []
    t0 = time.time()
    for tok in stream_generate(model, ids, itos, max_new_tokens=max_new,
                               temperature=temperature, top_k=top_k, top_p=top_p):
        parts.append(tok)
        yield tok
    elapsed = max(time.time() - t0, 1e-9)
    st.session_state["_speed"] = len(parts) / elapsed


# 
# Sidebar — model + generation controls
# 

st.sidebar.title("MYGPT")
st.sidebar.caption("Local GPT · no external APIs")

ckpts = available_checkpoints()
if not ckpts:
    st.error("No checkpoints found. Train first:\n"
             "`python phase14/train.py --config configs/tiny.yaml`")
    st.stop()

checkpoint = st.sidebar.selectbox("Model (checkpoint)", ckpts,
                                  index=max(0, len(ckpts) - 1))
cfgs = available_configs() or [str(CONFIG_DIR / "tiny.yaml")]
config = st.sidebar.selectbox("Data config", cfgs, index=0)

temperature = st.sidebar.slider("Temperature", 0.2, 1.5, 0.8, 0.05,
                                help="lower = safer, higher = wilder")
top_p = st.sidebar.slider("Top-p (nucleus)", 0.0, 1.0, 0.9, 0.05,
                          help="0 = off")
top_k = st.sidebar.slider("Top-k", 0, 100, 0, 1, help="0 = off")
max_new = st.sidebar.slider("Max new tokens", 10, 400, 120, 10)

if st.sidebar.button("New conversation", use_container_width=True):
    st.session_state["messages"] = []
    st.session_state["_speed"] = 0.0
    st.rerun()

st.sidebar.divider()
st.sidebar.caption("MYGPT · Phase 20")

# 
# Load (once per checkpoint/config)
# 

try:
    bundle = get_engine(checkpoint, config)
except EngineError as exc:
    st.error(f"{exc}")
    st.stop()

model, stoi, itos, markers, block_size, device = (
    bundle["model"], bundle["stoi"], bundle["itos"], bundle["markers"],
    bundle["block_size"], bundle["device"],
)

if "messages" not in st.session_state:
    st.session_state["messages"] = []
if "_speed" not in st.session_state:
    st.session_state["_speed"] = 0.0

# 
# Chat transcript
# 

st.title("MYGPT")
st.caption(f"{Path(checkpoint).name} · ctx {block_size} · "
           f"temperature {temperature} · top-p {top_p or 'off'} · "
           f"top-k {top_k or 'off'}")

for role, text in st.session_state["messages"]:
    with st.chat_message(role):
        st.markdown(text)

# 
# Input + generation
# 

if prompt := st.chat_input("Talk to MYGPT…"):
    st.session_state["messages"].append(("user", prompt))
    with st.chat_message("user"):
        st.markdown(prompt)

    # build the full prompt (system + transcript), truncate to context:
    # keep room for max_new tokens by dropping oldest turns first.
    msgs = list(st.session_state["messages"])
    budget = block_size - max_new
    text = format_messages(msgs, SYSTEM_PROMPT, markers)
    while count_tokens(text, stoi) > budget and len(msgs) > 1:
        msgs.pop(0)
        text = format_messages(msgs, SYSTEM_PROMPT, markers)

    ids = encode_prompt(text, stoi, device)
    n_prompt = ids.size(1)

    with st.chat_message("assistant"):
        reply = st.write_stream(streaming_block(
            model, ids, itos, max_new, temperature, top_k or None, top_p or None))

    reply = trim_at_markers(reply, markers).strip()
    if not reply:
        reply = "(silence — try a higher temperature or more tokens)"

    st.session_state["messages"].append(("assistant", reply))
    st.caption(f"prompt {n_prompt} tokens · reply {len(reply)} chars · "
               f"{st.session_state['_speed']:.0f} tok/s")