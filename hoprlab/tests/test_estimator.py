from pathlib import Path

import pytest

from hoprlab.config import load_config
from hoprlab.estimator import estimate, estimate_transformer_parameters


def test_parameter_and_vram_estimates_are_positive() -> None:
    config = load_config(Path(__file__).resolve().parents[1] / "configs" / "example_transformer.yaml")
    result = estimate(config)

    assert result.parameter_count > 0
    assert result.estimated_vram_gb > 0
    assert result.tokens_per_step == 16 * 512


def test_parameter_formula_matches_expected_transformer_count() -> None:
    model = {
        "hidden_size": 10,
        "layers": 2,
        "vocab_size": 100,
    }

    expected = 100 * 10 + 2 * ((4 * 10 * 10) + (8 * 10 * 10)) + 2 * 10 * 4

    assert estimate_transformer_parameters(model) == expected


def test_bad_precision_throws_error() -> None:
    config = load_config(Path(__file__).resolve().parents[1] / "configs" / "example_transformer.yaml")
    config["training"]["precision"] = "int4"

    with pytest.raises(ValueError, match="Unsupported precision"):
        estimate(config)
