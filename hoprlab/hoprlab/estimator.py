from __future__ import annotations

from dataclasses import asdict, dataclass
from math import ceil
from typing import Any


@dataclass(frozen=True)
class EstimateResult:
    project_name: str
    parameter_count: int
    weights_memory_gb: float
    gradients_memory_gb: float
    optimizer_memory_gb: float
    activation_memory_gb: float
    estimated_vram_gb: float
    gpu_memory_gb: float
    tokens_per_step: int
    total_training_tokens: int
    estimated_steps: int
    estimated_training_seconds: float
    estimated_training_hours: float
    precision: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def estimate(config: dict[str, Any]) -> EstimateResult:
    model = config["model"]
    training = config["training"]
    hardware = config["hardware"]

    parameter_count = model.get("parameters") or estimate_transformer_parameters(model)
    precision = str(training["precision"]).lower()
    bytes_per_value = bytes_for_precision(precision)

    weights_bytes = parameter_count * bytes_per_value
    gradients_bytes = parameter_count * bytes_per_value
    optimizer_bytes = estimate_optimizer_bytes(parameter_count, str(training["optimizer"]).lower())
    activation_bytes = (
        int(training["batch_size"])
        * int(model["context_length"])
        * int(model["hidden_size"])
        * int(model["layers"])
        * bytes_per_value
    )

    safety_multiplier = 1.2
    estimated_vram_bytes = (
        weights_bytes + gradients_bytes + optimizer_bytes + activation_bytes
    ) * safety_multiplier

    tokens_per_step = int(training["batch_size"]) * int(model["context_length"])
    total_training_tokens = int(training["dataset_tokens"]) * int(training["epochs"])
    estimated_steps = ceil(total_training_tokens / tokens_per_step)
    target_tflops = float(hardware["target_tflops"])
    utilization = float(config.get("estimation", {}).get("utilization", 0.35))
    total_flops = 6 * parameter_count * total_training_tokens
    estimated_seconds = total_flops / (target_tflops * 1e12 * utilization)

    project_name = str(config.get("project", {}).get("name", "unnamed-project"))
    return EstimateResult(
        project_name=project_name,
        parameter_count=int(parameter_count),
        weights_memory_gb=bytes_to_gb(weights_bytes),
        gradients_memory_gb=bytes_to_gb(gradients_bytes),
        optimizer_memory_gb=bytes_to_gb(optimizer_bytes),
        activation_memory_gb=bytes_to_gb(activation_bytes),
        estimated_vram_gb=bytes_to_gb(estimated_vram_bytes),
        gpu_memory_gb=float(hardware["gpu_memory_gb"]),
        tokens_per_step=tokens_per_step,
        total_training_tokens=total_training_tokens,
        estimated_steps=estimated_steps,
        estimated_training_seconds=estimated_seconds,
        estimated_training_hours=estimated_seconds / 3600,
        precision=precision,
    )


def estimate_transformer_parameters(model: dict[str, Any]) -> int:
    hidden_size = int(model["hidden_size"])
    layers = int(model["layers"])
    vocab_size = int(model["vocab_size"])

    embedding_params = vocab_size * hidden_size
    attention_params_per_layer = 4 * hidden_size * hidden_size
    mlp_params_per_layer = 8 * hidden_size * hidden_size
    light_norm_terms = layers * hidden_size * 4

    return int(embedding_params + layers * (attention_params_per_layer + mlp_params_per_layer) + light_norm_terms)


def bytes_for_precision(precision: str) -> int:
    if precision in {"fp16", "bf16"}:
        return 2
    if precision == "fp32":
        return 4
    raise ValueError(f"Unsupported precision '{precision}'. Use fp16, bf16, or fp32.")


def estimate_optimizer_bytes(parameter_count: int, optimizer: str) -> int:
    if optimizer == "adamw":
        return parameter_count * 8
    if optimizer in {"sgd", "none"}:
        return parameter_count * 4
    return parameter_count * 8


def bytes_to_gb(value: float) -> float:
    return value / (1024**3)
