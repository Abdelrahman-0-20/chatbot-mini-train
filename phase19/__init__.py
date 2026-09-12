# Phase 19 — Chatbot mode (MYGPT).
#
# This phase turns MYGPT from a text-completer into something you TALK to.
#
#   - prompt_format.py  : conversation -> prompt string with roles
#     (SYSTEM / USER / ASSISTANT), with markers chosen to FIT the vocab
#   - conversation.py   : rolling history + context-window management
#     (keep the system prompt, drop the OLDEST turns, trim to fit)
#   - chat.py           : the CLI you type into
#   - test_chat.py
#
# The generated assistant continuation is exactly what Phase 17's sampler
# produces — chat is prompt engineering + history management on top of a
# language model, nothing more. That separation (model vs application) is
# one of the project's core rules.