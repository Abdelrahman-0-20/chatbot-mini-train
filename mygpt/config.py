"""Configuration system for MYGPT.

Design goals (Engineering Rule 6 — configuration driven):
  * every architectural and training hyper-parameter lives in a YAML file;
  * nothing is hard-coded in the model or training code;
  * unknown keys are rejected loudly (Rule 4 — no silent failures);
  * invalid values are validated with clear error messages;
  * a config can be serialised back to a dict/YAML so experiments are
    reproducible and can be embedded in checkpoints (Rule 5).

Layering: raw dict from YAML -> per-section dataclasses -> `Config` root.
Defaults are defined once in the dataclasses; the YAML only overrides them.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ConfigError(ValueError):
    """Raised for any invalid or malformed configuration."""


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ConfigError(message)


def _require_positive_int(value: int, name: str) -> None:
    _require(isinstance(value, int) and not isinstance(value, bool) and value > 0,
             f"'{name}' must be a positive integer, got {value!r}")


def _require_nonneg_int(value: int, name: str) -> None:
    _require(isinstance(value, int) and not isinstance(value, bool) and value >= 0,
             f"'{name}' must be a non-negative integer, got {value!r}")


def _require_float_range(value: float, name: str, lo: float, hi: float) -> None:
    _require(isinstance(value, (int, float)) and not isinstance(value, bool),
             f"'{name}' must be a number, got {value!r}")
    _require(lo <= float(value) <= hi,
             f"'{name}' must be in [{lo}, {hi}], got {value!r}")


def _reject_unknown(section: str, data: Dict[str, Any], known: set) -> None:
    unknown = set(data) - known
    if unknown:
        raise ConfigError(
            f"Unknown key(s) in config section '{section}': "
            f"{sorted(unknown)}. Known keys: {sorted(known)}"
        )


# ---------------------------------------------------------------------------
# Dataclass section builders
# ---------------------------------------------------------------------------


@dataclass
class ModelConfig:
    """Transformer/GPT architecture hyper-parameters.

    B = batch size, T = sequence length (block_size), C = embedding dim.
    """

    # Vocabulary size in token IDs. For a char-level tokenizer this is the
    # number of distinct characters + special tokens. The tokenizer trainer
    # may overwrite this in later phases.
    vocab_size: int = 256

    # Context window: the maximum number of tokens the model attends to.
    # This is the T dimension upper bound. Training sequences are clipped
    # to this length.
    block_size: int = 128

    # Number of Transformer blocks (layers).
    n_layer: int = 4

    # Number of attention heads (must divide n_embd evenly).
    n_head: int = 4

    # Embedding dimension C (also the hidden width of every block).
    n_embd: int = 128

    # Dropout probability applied to embeddings, attention and the MLP.
    dropout: float = 0.0

    # MLP expansion ratio: hidden MLP width = n_embd * expansion_ratio.
    # GPT-2 uses 4.0 (rounded up to a multiple of 256 on some impls).
    mlp_expansion: float = 4.0

    # Activation for the MLP: "gelu" | "relu". GELU is the Transformer
    # default; ReLU is available for research comparisons (Phase 8).
    activation: str = "gelu"

    # Layer-norm placement: "pre" (Pre-LN, GPT-2 style, stable) or
    # "post" (original Transformer) — for research comparisons.
    norm_first: str = "pre"

    # epsilon for LayerNorm numerical stability.
    norm_eps: float = 1e-5

    # Weight tying: share the token-embedding matrix with the LM head.
    # GPT-2 uses it; it reduces parameters and can help small data.
    tie_weights: bool = True

    def __post_init__(self) -> None:
        _require_positive_int(self.vocab_size, "model.vocab_size")
        _require_positive_int(self.block_size, "model.block_size")
        _require_positive_int(self.n_layer, "model.n_layer")
        _require_positive_int(self.n_head, "model.n_head")
        _require_positive_int(self.n_embd, "model.n_embd")
        _require_float_range(self.dropout, "model.dropout", 0.0, 1.0)
        _require_float_range(self.mlp_expansion, "model.mlp_expansion", 1.0, 64.0)
        if self.activation not in {"gelu", "relu"}:
            raise ConfigError(
                f"model.activation must be 'gelu' or 'relu', got {self.activation!r}"
            )
        if self.norm_first not in {"pre", "post"}:
            raise ConfigError(
                f"model.norm_first must be 'pre' or 'post', got {self.norm_first!r}"
            )
        _require_float_range(self.norm_eps, "model.norm_eps", 1e-8, 1e-2)
        if self.n_embd % self.n_head != 0:
            raise ConfigError(
                f"model.n_embd ({self.n_embd}) must be divisible by "
                f"model.n_head ({self.n_head}) so every head has an integer "
                f"dimension (head_dim = n_embd // n_head)."
            )


@dataclass
class DataConfig:
    """Data pipeline settings (Phase 2 fleshes this out)."""

    # Path to the raw corpus (file or directory of .txt files).
    data_path: str = "data/raw"

    # Long texts are concatenated into a stream and cut into `seq_len`
    # chunks; this is the training sequence length (<= model.block_size).
    seq_len: int = 128

    # Fraction of documents/stream held out for validation.
    val_split: float = 0.1

    # Drop duplicate documents before training.
    dedupe: bool = True

    # Lowercase / strip? We default to *no* silent normalisation;
    # preprocessing is explicit and reproducible (Phase 2).
    lowercase: bool = False

    def __post_init__(self) -> None:
        _require_positive_int(self.seq_len, "data.seq_len")
        _require_float_range(self.val_split, "data.val_split", 0.0, 0.99)
        if self.seq_len > 0 and not self.data_path:
            raise ConfigError("data.data_path must not be empty")


@dataclass
class TokenizerConfig:
    """Tokenizer settings (Phase 4 fleshes this out)."""

    # "char" (character-level, Phase 3) or "bpe" (Byte-Pair Encoding, Phase 4).
    type: str = "char"

    # Target BPE vocabulary size (ignored for char tokenizers).
    vocab_size: Optional[int] = None

    # Minimum count for a merge to be accepted during BPE training.
    min_frequency: int = 2

    # Optional fixed special tokens. Phase 4 requires these seven.
    special_tokens: List[str] = field(default_factory=lambda: [
        "<BOS>", "<EOS>", "<PAD>", "<UNK>",
        "<USER>", "<ASSISTANT>", "<SYSTEM>",
    ])

    def __post_init__(self) -> None:
        if self.type not in {"char", "bpe"}:
            raise ConfigError(
                f"tokenizer.type must be 'char' or 'bpe', got {self.type!r}"
            )
        if self.type == "bpe":
            _require_positive_int(self.vocab_size, "tokenizer.vocab_size")
        _require_nonneg_int(self.min_frequency, "tokenizer.min_frequency")
        if len(set(self.special_tokens)) != len(self.special_tokens):
            raise ConfigError("tokenizer.special_tokens must be unique")


@dataclass
class TrainingConfig:
    """Optimiser, loop and checkpoint settings."""

    # Device: "auto" | "cuda" | "cpu" (auto is recommended).
    device: str = "auto"

    # Training dtype: "fp32" | "bf16" | "fp16".
    # RTX 3070 (Ampere) supports bf16 natively and fp16 with autocast.
    # fp16 needs GradScaler; bf16 does not (Phase 15).
    dtype: str = "fp32"

    # Number of independent samples per optimisation step.
    batch_size: int = 32

    # Micro-batches are accumulated this many times before a parameter
    # update: effective_batch = batch_size * gradient_accumulation_steps.
    gradient_accumulation_steps: int = 1

    # AdamW hyper-parameters (GPT-2 defaults).
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0          # global grad-norm clip ceiling

    # Schedule: linear warmup then cosine decay to min_lr
    # (GPT-3 style; Phase 14).
    warmup_iters: int = 200
    max_iters: int = 5000
    min_lr: float = 1e-5

    # Evaluation cadence.
    eval_interval: int = 500        # iterations between evaluations
    eval_iters: int = 200           # batches averaged per evaluation

    # Logging / checkpoint cadence.
    log_interval: int = 10          # iterations between console logs
    save_interval: int = 1000       # iterations between checkpoints

    # Where checkpoints, logs and metrics land.
    out_dir: str = "checkpoints"
    run_name: Optional[str] = None  # auto-generated if None (Phase 14)

    # Early stopping (optional; 0 disables).
    early_stop_patience: int = 0

    # Reproducibility: master seed for data/model/optimisation.
    seed: int = 1337

    # DataLoader workers (0 = load in the main process).
    num_workers: int = 0

    def __post_init__(self) -> None:
        if self.device not in {"auto", "cuda", "cpu", "mps"}:
            raise ConfigError(
                f"training.device must be 'auto', 'cuda', 'mps' or 'cpu', "
                f"got {self.device!r}"
            )
        if self.dtype not in {"fp32", "fp16", "bf16"}:
            raise ConfigError(
                f"training.dtype must be 'fp32', 'fp16' or 'bf16', "
                f"got {self.dtype!r}"
            )
        _require_positive_int(self.batch_size, "training.batch_size")
        _require_positive_int(self.gradient_accumulation_steps,
                              "training.gradient_accumulation_steps")
        _require_float_range(self.learning_rate, "training.learning_rate", 1e-7, 1.0)
        _require_float_range(self.weight_decay, "training.weight_decay", 0.0, 1.0)
        _require_float_range(self.beta1, "training.beta1", 0.0, 1.0)
        _require_float_range(self.beta2, "training.beta2", 0.0, 1.0)
        _require_float_range(self.grad_clip, "training.grad_clip", 0.0, 1e6)
        _require_positive_int(self.warmup_iters, "training.warmup_iters")
        _require_positive_int(self.max_iters, "training.max_iters")
        _require_float_range(self.min_lr, "training.min_lr", 0.0, self.learning_rate)
        _require_positive_int(self.eval_interval, "training.eval_interval")
        _require_positive_int(self.eval_iters, "training.eval_iters")
        _require_positive_int(self.log_interval, "training.log_interval")
        _require_positive_int(self.save_interval, "training.save_interval")
        _require_nonneg_int(self.early_stop_patience, "training.early_stop_patience")
        _require_positive_int(self.seed, "training.seed")
        _require_nonneg_int(self.num_workers, "training.num_workers")
        if self.warmup_iters > self.max_iters:
            raise ConfigError(
                f"training.warmup_iters ({self.warmup_iters}) cannot exceed "
                f"training.max_iters ({self.max_iters})"
            )


@dataclass
class SftConfig:
    """Phase 23 — supervised instruction-tuning (SFT) settings.

    SFT reuses the other sections on purpose: the SAME corpus gives the SAME
    character vocabulary as pretraining (``data``), the same architecture
    (``model``), and the same optimiser/schedule machinery (``training``).
    This section only adds what is SFT-specific.
    """

    # Instruction data: a JSONL of {"instruction", "input", "output"} rows.
    # When None, `gen_synthetic` examples are generated deterministically.
    data_file: Optional[str] = None

    # Number of synthetic examples to generate when data_file is None.
    gen_synthetic: int = 300

    # Seed for the synthetic-instruction generator (reproducible, Rule 5).
    synthetic_seed: int = 2024

    # Pretrained phase-16 checkpoint to fine-tune from (None = random init).
    # SFT only transfers the WEIGHTS — a fresh optimizer is built, because
    # the pretraining optimizer state describes a different objective.
    base_checkpoint: Optional[str] = None

    # Share of examples held out for SFT validation (not the corpus
    # val_split — SFT validates on *instructions*, not on book text).
    val_fraction: float = 0.1

    # Extra instructions to sample replies for after training.
    eval_prompts: List[str] = field(default_factory=list)

    # True: count-and-drop examples whose text has chars outside the corpus
    # vocabulary. False: refuse to train loudly (Rule 4 — no silent data
    # loss when the user asked for none).
    drop_unknown_chars: bool = True

    def __post_init__(self) -> None:
        _require_nonneg_int(self.gen_synthetic, "sft.gen_synthetic")
        _require_nonneg_int(self.synthetic_seed, "sft.synthetic_seed")
        _require_float_range(self.val_fraction, "sft.val_fraction", 0.0, 0.95)
        for name, value in (("data_file", self.data_file),
                            ("base_checkpoint", self.base_checkpoint)):
            if value is not None and not isinstance(value, str):
                raise ConfigError(
                    f"sft.{name} must be a path string or null, got {value!r}"
                )
        if self.data_file is None and self.gen_synthetic == 0:
            raise ConfigError(
                "sft needs data: set sft.data_file to a JSONL file or "
                "sft.gen_synthetic > 0"
            )
        if not isinstance(self.drop_unknown_chars, bool):
            raise ConfigError("sft.drop_unknown_chars must be a bool")
        if not all(isinstance(p, str) for p in self.eval_prompts):
            raise ConfigError("sft.eval_prompts must be a list of strings")


@dataclass
class RagConfig:
    """Phase 24 — Retrieval-Augmented Generation (RAG) settings.

    RAG never replaces the model: it retrieves relevant passages from a
    local index and INJECTS them into the prompt as context, then the model
    generates every answer token as usual (Phase 17 sampler).
    """

    # Maximum characters per chunk (longer passages are split further).
    chunk_size: int = 512

    # Overlapping characters between consecutive chunks (recovers sentences
    # cut by a hard boundary; must be < chunk_size).
    chunk_overlap: int = 64

    # Drop chunks shorter than this many characters (blank/noise).
    min_chunk_chars: int = 30

    # How many chunks the retriever returns per query.
    top_k: int = 3

    # Embedding method for the index:
    #   "lexical" — hand-written word TF-IDF vectors (fast, no model needed,
    #               deterministic; good exact-keyword matching).
    #   "model"   — mean-pooled hidden states of OUR OWN GPT/checkpoint
    #               (semantic matching; needs the checkpoint at index time).
    embed_mode: str = "lexical"

    # Directory where build_index.py writes the index (chunks.json,
    # vectors.npy, meta.json).
    index_dir: str = "rag_index"

    def __post_init__(self) -> None:
        _require_positive_int(self.chunk_size, "rag.chunk_size")
        _require_positive_int(self.chunk_overlap, "rag.chunk_overlap")
        _require_positive_int(self.min_chunk_chars, "rag.min_chunk_chars")
        _require_positive_int(self.top_k, "rag.top_k")
        if self.chunk_overlap >= self.chunk_size:
            raise ConfigError(
                f"rag.chunk_overlap ({self.chunk_overlap}) must be smaller "
                f"than rag.chunk_size ({self.chunk_size})"
            )
        if self.embed_mode not in {"lexical", "model"}:
            raise ConfigError(
                f"rag.embed_mode must be 'lexical' or 'model', "
                f"got {self.embed_mode!r}"
            )
        if not isinstance(self.index_dir, str) or not self.index_dir.strip():
            raise ConfigError("rag.index_dir must be a non-empty path string")


@dataclass
class ToolsConfig:
    """Phase 25 — tool use / agent settings.

    The agent system is strictly SEPARATE from the model: the model only
    decides text (tool calls or answers); every tool runs in the application
    layer, sandboxed, and the loop wires the two together.

    Tools available to the agent (each name must exist in the tool registry):
      calc   — safe arithmetic evaluator (hand-written AST, no eval()).
      python — restricted Python executor (AST allow-list + subprocess jail).
      files  — read/list files under a configured root (path-traversal safe).
      search — local text search over the Phase-24 lexical index.
    """

    # Subset of the known tool names above; only these are registered.
    enabled: List[str] = field(default_factory=lambda: ["calc", "python", "files", "search"])

    # Seconds a single python-tool execution may run before it is killed.
    sandbox_timeout_s: float = 3.0

    # Maximum characters of tool output fed back to the model (context cap).
    sandbox_output_limit: int = 2000

    # Root directory the files tool may browse; path traversal outside it is
    # rejected. Relative paths resolve against the launch directory.
    files_root: str = "."

    # Directory of the Phase-24 index the search tool queries (chunks.json +
    # vectors.npz). If missing, the search tool reports a clear error.
    search_index_dir: str = "rag_index"

    # Maximum number of tool-call steps per agent turn (loop guard).
    max_steps: int = 6

    # Maximum tokens the model may generate per agent step.
    max_new_tokens: int = 60

    # --- tool-calling SFT (phase25/train_tools.py) -------------------------
    # How many synthetic tool-use transcripts to generate for training.
    gen_transcripts: int = 200

    # Seed for the transcript generator (deterministic set — Rule 5).
    transcript_seed: int = 2026

    # Phase-16 checkpoint to fine-tune for tool calling (SFT or pretrained).
    # None + --scratch = random init demo.
    base_checkpoint: Optional[str] = None

    def __post_init__(self) -> None:
        known = {"calc", "python", "files", "search"}
        if not isinstance(self.enabled, list) or not self.enabled:
            raise ConfigError("tools.enabled must be a non-empty list of tool names")
        for name in self.enabled:
            if name not in known:
                raise ConfigError(
                    f"tools.enabled: unknown tool {name!r}. Known tools: "
                    f"{sorted(known)}"
                )
        _require(float(self.sandbox_timeout_s) > 0,
                 "tools.sandbox_timeout_s must be a positive number")
        _require_positive_int(self.sandbox_output_limit, "tools.sandbox_output_limit")
        if not isinstance(self.files_root, str) or not self.files_root.strip():
            raise ConfigError("tools.files_root must be a non-empty path string")
        if not isinstance(self.search_index_dir, str) or not self.search_index_dir.strip():
            raise ConfigError("tools.search_index_dir must be a non-empty path string")
        _require(isinstance(self.max_steps, int) and not isinstance(self.max_steps, bool)
                 and 1 <= self.max_steps <= 20,
                 f"tools.max_steps must be an integer in [1, 20], "
                 f"got {self.max_steps!r}")
        _require_positive_int(self.max_new_tokens, "tools.max_new_tokens")
        _require_positive_int(self.gen_transcripts, "tools.gen_transcripts")
        _require_positive_int(self.transcript_seed, "tools.transcript_seed")
        if self.base_checkpoint is not None and not self.base_checkpoint.strip():
            raise ConfigError("tools.base_checkpoint must be a non-empty path")


@dataclass
class Config:
    """Root configuration: one section per concern (Rule 7)."""

    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    sft: SftConfig = field(default_factory=SftConfig)
    rag: RagConfig = field(default_factory=RagConfig)
    tools: ToolsConfig = field(default_factory=ToolsConfig)

    # Human-readable description of this experiment (optional).
    description: str = ""

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "Config":
        """Build a Config from a (possibly partial) raw dict.

        Unknown keys anywhere are rejected (no silent misconfiguration).
        """
        if not isinstance(raw, dict):
            raise ConfigError(f"Config root must be a mapping, got {type(raw).__name__}")
        _reject_unknown("root", raw, {"model", "data", "tokenizer", "training",
                                       "sft", "rag", "tools", "description"})
        return cls(
            model=_build_section(ModelConfig, raw.get("model"), "model"),
            data=_build_section(DataConfig, raw.get("data"), "data"),
            tokenizer=_build_section(TokenizerConfig, raw.get("tokenizer"), "tokenizer"),
            training=_build_section(TrainingConfig, raw.get("training"), "training"),
            sft=_build_section(SftConfig, raw.get("sft"), "sft"),
            rag=_build_section(RagConfig, raw.get("rag"), "rag"),
            tools=_build_section(ToolsConfig, raw.get("tools"), "tools"),
            description=str(raw.get("description", "")),
        )

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "Config":
        """Load and validate a YAML config file."""
        path = Path(path)
        if not path.is_file():
            raise ConfigError(f"Config file not found: {path}")
        try:
            with open(path, "r", encoding="utf-8") as fh:
                raw = yaml.safe_load(fh)
        except yaml.YAMLError as exc:
            raise ConfigError(f"Malformed YAML in {path}: {exc}") from exc
        if raw is None:
            raw = {}
        return cls.from_dict(dict(raw))

    # ------------------------------------------------------------------
    # Serialisation (for logs, checkpoints, experiment records)
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """Plain-dict view of this config (JSON/YAML-safe)."""
        out = asdict(self)
        out["description"] = self.description
        return out

    def to_yaml(self) -> str:
        """YAML string of the full (explicit) configuration."""
        return yaml.safe_dump(self.to_dict(), sort_keys=False, default_flow_style=False)

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    def effective_batch_size(self) -> int:
        """Samples per optimisation step (out of the accumulation loop)."""
        return self.training.batch_size * self.training.gradient_accumulation_steps

    def tokens_per_iter(self) -> int:
        """Tokens consumed per optimisation step (for throughput logging)."""
        return self.effective_batch_size() * self.data.seq_len

    def summary(self) -> str:
        """Compact human-readable summary, one line per section."""
        lines = [
            f"MYGPT experiment: {self.description or '(no description)'}",
            f"  model     : vocab={self.model.vocab_size} ctx={self.model.block_size} "
            f"layers={self.model.n_layer} heads={self.model.n_head} "
            f"embd={self.model.n_embd} dropout={self.model.dropout}",
            f"  tokenizer : type={self.tokenizer.type} "
            f"target_vocab={self.tokenizer.vocab_size or 'n/a'}",
            f"  data      : path={self.data.data_path} val_split={self.data.val_split} "
            f"seq_len={self.data.seq_len}",
            f"  training  : device={self.training.device} dtype={self.training.dtype} "
            f"batch={self.training.batch_size} accum={self.training.gradient_accumulation_steps} "
            f"eff_batch={self.effective_batch_size()} lr={self.training.learning_rate} "
            f"iters={self.training.max_iters} seed={self.training.seed}",
            f"  sft       : data={self.sft.data_file or f'synthetic x{self.sft.gen_synthetic}'} "
            f"base={self.sft.base_checkpoint or 'scratch'} "
            f"val={self.sft.val_fraction}",
            f"  rag       : mode={self.rag.embed_mode} chunk={self.rag.chunk_size} "
            f"overlap={self.rag.chunk_overlap} top_k={self.rag.top_k} "
            f"index={self.rag.index_dir}",
            f"  tools     : enabled={','.join(self.tools.enabled)} "
            f"steps={self.tools.max_steps} sandbox={self.tools.sandbox_timeout_s}s "
            f"root={self.tools.files_root}",
        ]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _build_section(cls: Any, raw: Any, name: str) -> Any:
    """Instantiate a dataclass section from a raw dict (defaults merged)."""
    if raw is None:
        return cls()
    if not isinstance(raw, dict):
        raise ConfigError(
            f"Config section '{name}' must be a mapping, got {type(raw).__name__}"
        )
    field_names = set(cls.__dataclass_fields__)  # type: ignore[attr-defined]
    _reject_unknown(name, raw, field_names)
    return cls(**raw)


def merge_overrides(config: Config, overrides: Dict[str, Any]) -> Config:
    """Apply dotted-path CLI overrides like {'training.learning_rate': 1e-4}.

    Returns a *new* Config; the input is left untouched.
    """
    merged = config.to_dict()
    for dotted, value in overrides.items():
        parts = dotted.split(".")
        if len(parts) != 2 or parts[0] not in {"model", "data", "tokenizer",
                                                "training", "sft", "rag", "tools"}:
            raise ConfigError(
                f"Override '{dotted}' must be SECTION.KEY with SECTION in "
                f"{{model, data, tokenizer, training, sft, rag, tools}}"
            )
        section, key = parts
        if key not in merged[section]:
            raise ConfigError(f"Unknown override key: '{dotted}'")
        merged[section][key] = value
    return Config.from_dict(merged)


# ---------------------------------------------------------------------------
# Module helpers
# ---------------------------------------------------------------------------


def default_config() -> Config:
    """A freshly-defaulted Config (useful for tests and quick scripts)."""
    return Config()


def is_dataclass_instance(obj: Any) -> bool:
    """True if obj is a dataclass *instance* (not the class)."""
    return is_dataclass(obj) and not isinstance(obj, type)