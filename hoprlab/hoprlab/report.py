from __future__ import annotations

from collections.abc import Sequence

from hoprlab.estimator import EstimateResult


def format_estimate_report(result: EstimateResult) -> str:
    fits = "YES" if result.estimated_vram_gb <= result.gpu_memory_gb else "NO"
    return "\n".join(
        [
            "HoprLab Estimate",
            "----------------",
            f"Project: {result.project_name}",
            f"Parameters: {result.parameter_count:,}",
            f"Precision: {result.precision}",
            "",
            "Memory",
            f"  Weights:     {result.weights_memory_gb:.3f} GB",
            f"  Gradients:   {result.gradients_memory_gb:.3f} GB",
            f"  Optimizer:   {result.optimizer_memory_gb:.3f} GB",
            f"  Activations: {result.activation_memory_gb:.3f} GB",
            f"  VRAM total:  {result.estimated_vram_gb:.3f} GB / {result.gpu_memory_gb:.1f} GB",
            f"  Fits GPU:    {fits}",
            "",
            "Training",
            f"  Tokens/step:       {result.tokens_per_step:,}",
            f"  Training tokens:   {result.total_training_tokens:,}",
            f"  Estimated steps:   {result.estimated_steps:,}",
            f"  Estimated runtime: {result.estimated_training_hours:.2f} hours",
        ]
    )


def format_warning_report(warnings: Sequence[str]) -> str:
    lines = ["HoprLab Simulation", "------------------"]
    if not warnings:
        lines.append("No major warnings found.")
        return "\n".join(lines)

    lines.append(f"Warnings: {len(warnings)}")
    for warning in warnings:
        lines.append(f"  - {warning}")
    return "\n".join(lines)


def format_benchmark_report(results: Sequence[dict[str, object]]) -> str:
    lines = ["HoprLab Benchmark", "-----------------"]
    for result in results:
        if result.get("available") is False:
            lines.append(f"{result['backend']}: unavailable ({result.get('reason', 'not built')})")
            continue
        lines.append(
            "{backend}: {matrix_size}x{matrix_size}, {elapsed_ms:.2f} ms, "
            "{gflops:.3f} GFLOPS, {memory_touched_mb:.2f} MB touched".format(**result)
        )
    return "\n".join(lines)
