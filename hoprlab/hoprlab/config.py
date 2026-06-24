from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised when a HoprLab config is missing required fields."""


REQUIRED_SECTIONS = ("project", "model", "training", "hardware")


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.exists():
        raise ConfigError(f"Config file not found: {config_path}")

    try:
        data = yaml.safe_load(config_path.read_text()) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {config_path}: {exc}") from exc

    validate_config(data)
    return data


def validate_config(config: dict[str, Any]) -> None:
    missing = [section for section in REQUIRED_SECTIONS if section not in config]
    if missing:
        raise ConfigError(f"Missing required config section(s): {', '.join(missing)}")

    model = config["model"]
    training = config["training"]
    hardware = config["hardware"]

    required_model = ("type", "layers", "hidden_size", "context_length", "vocab_size")
    required_training = ("batch_size", "epochs", "learning_rate", "precision", "optimizer", "dataset_tokens")
    required_hardware = ("gpu_memory_gb", "target_tflops")

    _require_keys("model", model, required_model)
    _require_keys("training", training, required_training)
    _require_keys("hardware", hardware, required_hardware)

    if model["type"] != "transformer":
        raise ConfigError("Only model.type='transformer' is supported in the MVP")


def _require_keys(section: str, values: dict[str, Any], keys: tuple[str, ...]) -> None:
    missing = [key for key in keys if key not in values]
    if missing:
        raise ConfigError(f"Missing required {section} field(s): {', '.join(missing)}")
