# Phase 4 — Your own BPE tokenizer (MYGPT).
#
# Chapter folder. Phase 4 replaces the character-level encoding of Phase 2/3
# with a real sub-word tokenizer built from scratch: Byte-Pair Encoding.
#
#  * vocabulary (base chars + special tokens + learned merges)
#  * merge rules (learned greedily from pair frequencies)
#  * token IDs, encode(), decode()
#  * unknown tokens (<UNK>), special tokens (<BOS> <EOS> <PAD> <UNK>
#    <USER> <ASSISTANT> <SYSTEM>)
#  * serialisation to vocab.json / merges.txt / tokenizer.json
#
# Round-trip property guaranteed and tested: decode(encode(text)) == text
# for any text whose characters are all in the training vocabulary.
#
# NOTE on the variant used here: this is a *stream-level* (character) BPE —
# merges may span spaces, which makes decode() exact and simple. GPT-2 uses
# a byte-level, word-bounded BPE; the difference is explained in the README.