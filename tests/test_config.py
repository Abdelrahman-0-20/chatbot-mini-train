"""Tests for the configuration system (mygpt/config.py)."""

from __future__ import annotations

import pytest

from mygpt.config import (
    Config,
    ConfigError,
    default_config,
    merge_overrides,
)


class TestConfigConstructorValidation:
    def test_default_context_is_valid(self):
        cfg = default_config()
        assert cfg.model.n_layer == 4
        assert cfg.model.n_embd == 128
        assert cfg.training.device == "auto"

    def test_head_dim_divisibility_is_enforced(self):
        with pytest.raises(ConfigError, match="divisible"):
            Config.from_dict({"model": {"n_embd": 128, "n_head": 3}})

    def test_unknown_root_key_rejected(self):
        with pytest.raises(ConfigError, match="Unknown key"):
            Config.from_dict({"bogus": 1})

    def test_unknown_section_key_rejected(self):
        with pytest.raises(ConfigError, match="Unknown key"):
            Config.from_dict({"model": {"n_layers": 4}})  # typo: n_layers

    def test_bad_dtype_rejected(self):
        with pytest.raises(ConfigError, match="dtype"):
            Config.from_dict({"training": {"dtype": "fp64"}})

    def test_negative_batch_rejected(self):
        with pytest.raises(ConfigError, match="positive integer"):
            Config.from_dict({"training": {"batch_size": -3}})

    def test_bad_device_rejected(self):
        with pytest.raises(ConfigError, match="device"):
            Config.from_dict({"training": {"device": "gpu"}})

    def test_warmup_beyond_max_iters_rejected(self):
        with pytest.raises(ConfigError, match="warmup_iters"):
            Config.from_dict(
                {"training": {"warmup_iters": 100, "max_iters": 50}}
            )

    def test_malformed_yaml_raises(self, tmp_path):
        p = tmp_path / "bad.yaml"
        p.write_text("model: [unclosed", encoding="utf-8")
        with pytest.raises(ConfigError, match="Malformed YAML"):
            Config.from_yaml(p)

    def test_missing_file_raises(self):
        with pytest.raises(ConfigError, match="not found"):
            Config.from_yaml("/does/not/exist.yaml")


class TestConfigLoading:
    def test_from_yaml_applies_overrides(self, sample_config_yaml):
        cfg = Config.from_yaml(sample_config_yaml)
        assert cfg.model.block_size == 64
        assert cfg.model.vocab_size == 256
        assert cfg.training.max_iters == 10

    def test_from_yaml_fills_defaults(self, sample_config_yaml):
        cfg = Config.from_yaml(sample_config_yaml)
        # tokenizer section absent from file -> defaults
        assert cfg.tokenizer.type == "char"
        assert cfg.training.seed == 1337
        assert cfg.training.weight_decay == 0.1

    def test_from_yaml_non_mapping_section_rejected(self, tmp_path):
        p = tmp_path / "scalar.yaml"
        p.write_text("model: 42\n", encoding="utf-8")
        with pytest.raises(ConfigError, match="mapping"):
            Config.from_yaml(p)


class TestConfigRoundTrip:
    def test_to_dict_is_plain_json_safe(self, sample_config_yaml):
        cfg = Config.from_yaml(sample_config_yaml)
        d = cfg.to_dict()
        assert d["model"]["n_layer"] == 2
        assert d["training"]["seed"] == cfg.training.seed

    def test_from_dict_round_trip_equality(self, sample_config_yaml):
        cfg = Config.from_yaml(sample_config_yaml)
        cfg2 = Config.from_dict(cfg.to_dict())
        assert cfg2.to_dict() == cfg.to_dict()

    def test_summary_contains_key_numbers(self, sample_config_yaml):
        s = Config.from_yaml(sample_config_yaml).summary()
        assert "layers=2" in s
        assert "heads=2" in s
        assert "embd=64" in s
        assert "seed=1337" in s


class TestDerivedValues:
    def test_effective_batch(self):
        cfg = Config.from_dict(
            {"training": {"batch_size": 8, "gradient_accumulation_steps": 4}}
        )
        assert cfg.effective_batch_size() == 32
        assert cfg.tokens_per_iter() == 32 * 128  # default seq_len

    def test_merge_overrides_dotted_path(self):
        cfg = default_config()
        cfg2 = merge_overrides(cfg, {"training.learning_rate": 1e-4})
        assert cfg2.training.learning_rate == 1e-4
        # original untouched
        assert cfg.training.learning_rate == 3e-4

    def test_merge_overrides_rejects_unknown(self):
        with pytest.raises(ConfigError, match="Unknown override"):
            merge_overrides(default_config(), {"training.nonsense": 1})

    def test_merge_overrides_rejects_bad_section(self):
        with pytest.raises(ConfigError, match="SECTION.KEY"):
            merge_overrides(default_config(), {"oops.lr": 1})


class TestConfigEdgeCases:
    def test_empty_dict_gives_defaults(self):
        assert Config.from_dict({}) == default_config()

    def test_none_yaml_content_gives_defaults(self, tmp_path):
        p = tmp_path / "none.yaml"
        p.write_text("", encoding="utf-8")  # safe_load -> None
        cfg = Config.from_yaml(p)
        assert cfg.model.n_layer == 4

    def test_head_dim_integer_requirement(self):
        # n_embd // n_head must be exact; 130 % 4 != 0
        with pytest.raises(ConfigError):
            Config.from_dict({"model": {"n_embd": 130, "n_head": 4}})

    def test_repr_and_equality_with_dataclasses(self):
        a = default_config()
        b = Config.from_dict({})
        assert a == b