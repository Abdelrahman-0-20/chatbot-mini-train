# Phase 20 — Chat UI (MYGPT).
#
# A clean, local-only web interface: new/clear conversation, model
# selection, temperature / top-k / top-p / max-tokens, token stats and
# generation speed.
#
#   engine.py       streamlit-FREE core: loading, prompting, streaming
#   streamlit_app.py  the UI (Streamlit as the ONLY UI layer)
#
# The UI talks ONLY to the locally loaded MYGPT checkpoint (phase 16
# format) and the Phase 2 pipeline — no OpenAI, no Ollama, no API.