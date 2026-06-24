from __future__ import annotations

from typing import Any

from hoprlab.estimator import EstimateResult, estimate


def deterministic_estimate_check(config: dict[str, Any], runs: int = 5) -> bool:
    estimates = [estimate(config).to_dict() for _ in range(runs)]
    return all(item == estimates[0] for item in estimates[1:])


def memory_sanity_check(result: EstimateResult) -> bool:
    return all(
        value > 0
        for value in (
            result.parameter_count,
            result.weights_memory_gb,
            result.gradients_memory_gb,
            result.optimizer_memory_gb,
            result.estimated_vram_gb,
        )
    )


def speed_sanity_check(result: EstimateResult | None = None) -> bool:
    if result is None:
        return True
    return result.estimated_training_seconds > 0 and result.tokens_per_step > 0


def config_warning_check(config: dict[str, Any], result: EstimateResult) -> list[str]:
    model = config["model"]
    training = config["training"]
    warnings: list[str] = []

    if result.estimated_vram_gb > result.gpu_memory_gb:
        warnings.append("Estimated VRAM exceeds available GPU memory.")
    elif result.estimated_vram_gb > result.gpu_memory_gb * 0.9:
        warnings.append("Estimated VRAM is above 90% of available GPU memory.")

    if float(training["learning_rate"]) > 0.001:
        warnings.append("Learning rate is risky for many transformer training runs.")

    if int(training["dataset_tokens"]) < result.parameter_count * 10:
        warnings.append("Dataset may be too small for the parameter count.")

    tokens_per_step = int(training["batch_size"]) * int(model["context_length"])
    if tokens_per_step > 1_000_000:
        warnings.append("Batch size times context length is extremely large.")

    if int(model["context_length"]) >= 4096 and result.estimated_vram_gb > result.gpu_memory_gb * 0.75:
        warnings.append("Context length is large for the available memory.")

    if result.total_training_tokens < result.parameter_count * 20:
        warnings.append("Training tokens may be too low for stable learning.")

    if int(training["epochs"]) > 5 and int(training["dataset_tokens"]) < result.parameter_count * 25:
        warnings.append("Likely overfitting risk from repeated passes over a small dataset.")

    if result.total_training_tokens < result.parameter_count * 5:
        warnings.append("Likely undertraining risk from very low token budget.")

    return warnings


def score_reliability(config: dict[str, Any], result: EstimateResult) -> int:
    score = 100
    training = config["training"]
    model = config["model"]

    if result.estimated_vram_gb > result.gpu_memory_gb:
        score -= 20
    elif result.estimated_vram_gb > result.gpu_memory_gb * 0.9:
        score -= 10

    if float(training["learning_rate"]) > 0.001:
        score -= 10
    if int(training["dataset_tokens"]) < result.parameter_count * 10:
        score -= 10
    if int(training["batch_size"]) * int(model["context_length"]) > 1_000_000:
        score -= 10
    if not deterministic_estimate_check(config):
        score -= 10

    if not config.get("_native_benchmarks_available", False):
        score -= 5

    return max(0, min(100, score))
