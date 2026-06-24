from pathlib import Path

import pytest

from hoprlab.config import ConfigError, load_config, validate_config


def test_yaml_loads_correctly() -> None:
    config = load_config(Path(__file__).resolve().parents[1] / "configs" / "example_transformer.yaml")

    assert config["project"]["name"] == "tiny-transformer-test"
    assert config["model"]["type"] == "transformer"
    assert config["training"]["batch_size"] == 16


def test_missing_config_section_throws_config_error() -> None:
    with pytest.raises(ConfigError, match="Missing required config section"):
        validate_config({"project": {}, "model": {}, "training": {}})
