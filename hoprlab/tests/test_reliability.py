from pathlib import Path

from hoprlab.config import load_config
from hoprlab.estimator import estimate
from hoprlab.reliability import config_warning_check, deterministic_estimate_check, score_reliability


def test_bad_config_generates_warnings() -> None:
    config = load_config(Path(__file__).resolve().parents[1] / "configs" / "example_transformer.yaml")
    config["training"]["learning_rate"] = 0.01
    config["training"]["dataset_tokens"] = 1_000
    result = estimate(config)

    warnings = config_warning_check(config, result)

    assert len(warnings) >= 2


def test_reliability_score_between_zero_and_one_hundred() -> None:
    config = load_config(Path(__file__).resolve().parents[1] / "configs" / "example_transformer.yaml")
    result = estimate(config)

    score = score_reliability(config, result)

    assert 0 <= score <= 100


def test_deterministic_check_passes() -> None:
    config = load_config(Path(__file__).resolve().parents[1] / "configs" / "example_transformer.yaml")

    assert deterministic_estimate_check(config)


def test_huge_model_triggers_vram_warning() -> None:
    config = load_config(Path(__file__).resolve().parents[1] / "configs" / "example_transformer.yaml")
    config["model"]["layers"] = 96
    config["model"]["hidden_size"] = 8192
    config["training"]["batch_size"] = 64
    config["hardware"]["gpu_memory_gb"] = 8
    result = estimate(config)

    warnings = config_warning_check(config, result)

    assert "Estimated VRAM exceeds available GPU memory." in warnings


def test_tiny_dataset_triggers_undertraining_warning() -> None:
    config = load_config(Path(__file__).resolve().parents[1] / "configs" / "example_transformer.yaml")
    config["training"]["dataset_tokens"] = 1_000
    result = estimate(config)

    warnings = config_warning_check(config, result)

    assert "Likely undertraining risk from very low token budget." in warnings
