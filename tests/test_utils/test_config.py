"""Tests for configuration loading and merging."""

from __future__ import annotations

import pytest
import yaml
from pathlib import Path

from src.utils.config import load_config, merge_cli_overrides, _cast_value, _deep_merge


@pytest.fixture
def tmp_yaml(tmp_path: Path) -> Path:
    """Create a temporary YAML config file."""
    config = {
        "model": {
            "name_or_path": "meta-llama/Llama-4-Scout-8B",
            "peft_method": "qlora",
        },
        "training": {
            "learning_rate": 2e-4,
            "num_train_epochs": 3,
            "per_device_train_batch_size": 4,
        },
        "output_dir": "./output",
    }
    config_path = tmp_path / "test_config.yaml"
    with open(config_path, "w") as f:
        yaml.dump(config, f)
    return config_path


@pytest.fixture
def base_yaml(tmp_path: Path) -> Path:
    """Create a base config for inheritance testing."""
    base = {"model": {"name_or_path": "base-model", "torch_dtype": "bfloat16"}, "training": {"learning_rate": 1e-5}}
    base_path = tmp_path / "base.yaml"
    with open(base_path, "w") as f:
        yaml.dump(base, f)
    return base_path


class TestLoadConfig:
    def test_load_valid_config(self, tmp_yaml: Path) -> None:
        config = load_config(tmp_yaml)
        assert config["model"]["name_or_path"] == "meta-llama/Llama-4-Scout-8B"
        assert config["training"]["learning_rate"] == 2e-4

    def test_load_missing_file(self) -> None:
        with pytest.raises(FileNotFoundError):
            load_config("/nonexistent/path.yaml")

    def test_load_empty_file(self, tmp_path: Path) -> None:
        empty = tmp_path / "empty.yaml"
        empty.write_text("")
        config = load_config(empty)
        assert config == {}

    def test_config_inheritance(self, tmp_path: Path, base_yaml: Path) -> None:
        child = {
            "base_config": "base.yaml",
            "model": {"peft_method": "lora"},
            "training": {"learning_rate": 2e-4},
        }
        child_path = tmp_path / "child.yaml"
        with open(child_path, "w") as f:
            yaml.dump(child, f)

        config = load_config(child_path)
        assert config["model"]["name_or_path"] == "base-model"
        assert config["model"]["torch_dtype"] == "bfloat16"
        assert config["model"]["peft_method"] == "lora"
        assert config["training"]["learning_rate"] == 2e-4


class TestMergeCliOverrides:
    def test_simple_override(self) -> None:
        config = {"training": {"learning_rate": 1e-5}}
        result = merge_cli_overrides(config, ["training.learning_rate=2e-4"])
        assert result["training"]["learning_rate"] == 2e-4

    def test_nested_key_creation(self) -> None:
        config = {}
        result = merge_cli_overrides(config, ["model.name=test"])
        assert result["model"]["name"] == "test"

    def test_multiple_overrides(self) -> None:
        config = {"a": 1, "b": 2}
        result = merge_cli_overrides(config, ["a=10", "b=20"])
        assert result["a"] == 10
        assert result["b"] == 20

    def test_invalid_format(self) -> None:
        with pytest.raises(ValueError, match="Invalid override format"):
            merge_cli_overrides({}, ["no_equals_sign"])

    def test_original_not_modified(self) -> None:
        config = {"key": "original"}
        merge_cli_overrides(config, ["key=modified"])
        assert config["key"] == "original"


class TestCastValue:
    def test_bool_true(self) -> None:
        assert _cast_value("true") is True
        assert _cast_value("True") is True
        assert _cast_value("yes") is True

    def test_bool_false(self) -> None:
        assert _cast_value("false") is False
        assert _cast_value("False") is False

    def test_none(self) -> None:
        assert _cast_value("none") is None
        assert _cast_value("null") is None

    def test_int(self) -> None:
        assert _cast_value("42") == 42
        assert _cast_value("0") == 0

    def test_float(self) -> None:
        assert _cast_value("3.14") == 3.14
        assert _cast_value("2e-4") == 2e-4

    def test_string(self) -> None:
        assert _cast_value("hello") == "hello"


class TestDeepMerge:
    def test_basic_merge(self) -> None:
        base = {"a": 1, "b": 2}
        override = {"b": 3, "c": 4}
        result = _deep_merge(base, override)
        assert result == {"a": 1, "b": 3, "c": 4}

    def test_nested_merge(self) -> None:
        base = {"outer": {"a": 1, "b": 2}}
        override = {"outer": {"b": 3, "c": 4}}
        result = _deep_merge(base, override)
        assert result == {"outer": {"a": 1, "b": 3, "c": 4}}
