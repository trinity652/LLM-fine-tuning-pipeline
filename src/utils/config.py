"""Configuration loading and merging utilities."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If the config file does not exist.
        yaml.YAMLError: If the YAML is malformed.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path) as f:
        config = yaml.safe_load(f)

    if config is None:
        return {}

    # Handle config inheritance via `base_config` key
    if "base_config" in config:
        base_path = config_path.parent / config.pop("base_config")
        base_config = load_config(base_path)
        config = _deep_merge(base_config, config)

    return config


def merge_cli_overrides(config: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Merge CLI key=value overrides into a config dictionary.

    Supports dotted keys for nested access (e.g., ``training.learning_rate=2e-5``).
    Values are automatically cast to int, float, or bool when possible.

    Args:
        config: Base configuration dictionary.
        overrides: List of ``key=value`` strings.

    Returns:
        Updated configuration dictionary.
    """
    config = copy.deepcopy(config)

    for override in overrides:
        if "=" not in override:
            raise ValueError(f"Invalid override format (expected key=value): {override}")

        key, value = override.split("=", 1)
        value = _cast_value(value)

        keys = key.split(".")
        target = config
        for k in keys[:-1]:
            target = target.setdefault(k, {})
        target[keys[-1]] = value

    return config


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge override dict into base dict."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _cast_value(value: str) -> Any:
    """Cast a string value to the most appropriate Python type."""
    if value.lower() in ("true", "yes"):
        return True
    if value.lower() in ("false", "no"):
        return False
    if value.lower() in ("none", "null"):
        return None
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        pass
    return value
