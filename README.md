# MYGPT

## 1. Purpose

MYGPT is an educational-and-engineering project that walks, stage by stage,
from a tiny character-level language model into a complete local GPT-style
system:

```
                 MYGPT
                    |
        +-----------+-----------+
        |                       |
    TRAINING                  CHAT
        |                       |
   My dataset              My tokenizer
        |                       |
   My tokenizer             My weights
        |                       |
   My architecture        My inference
        |                       |
   My checkpoints          Local chatbot
        |                       |
        +-----------+-----------+
                    |
                NO LLM API
                    |
             RUNS LOCALLY
```
