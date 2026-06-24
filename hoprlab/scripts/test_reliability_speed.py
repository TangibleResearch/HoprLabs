from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from hoprlab.benchmark import c_benchmark, python_matmul_benchmark, rust_benchmark
from hoprlab.config import load_config
from hoprlab.estimator import estimate
from hoprlab.reliability import config_warning_check, memory_sanity_check, score_reliability


def main() -> None:
    config = load_config(PROJECT_ROOT / "configs" / "example_transformer.yaml")
    estimates = [estimate(config).to_dict() for _ in range(10)]
    deterministic = all(item == estimates[0] for item in estimates[1:])
    result = estimate(config)
    warnings = config_warning_check(config, result)

    python_result = python_matmul_benchmark(256)
    rust_result = rust_benchmark(256)
    c_result = c_benchmark(256)
    benchmarks = [python_result, rust_result, c_result]
    available = [item for item in benchmarks if item.get("available")]
    fastest = max(available, key=lambda item: float(item["gflops"])) if available else None

    config["_native_benchmarks_available"] = any(
        item.get("available") and item.get("backend") in {"rust", "c"} for item in benchmarks
    )
    score = score_reliability(config, result)
    verdict = "reliable enough for MVP" if score >= 75 and deterministic and memory_sanity_check(result) else "needs work"

    print("HoprLab Reliability + Speed Test")
    print("--------------------------------")
    print(f"Deterministic estimates: {'PASS' if deterministic else 'FAIL'}")
    print(f"Memory sanity: {'PASS' if memory_sanity_check(result) else 'FAIL'}")
    print(f"Config warnings: {len(warnings)}")
    print(
        "Python benchmark: {matrix_size}x{matrix_size}, {elapsed_ms:.2f} ms, {gflops:.3f} GFLOPS".format(
            **python_result
        )
    )
    print(format_native_line("Rust benchmark", rust_result))
    print(format_native_line("C benchmark", c_result))
    print(f"Fastest backend: {fastest['backend'] if fastest else 'unavailable'}")
    print(f"Reliability score: {score}/100")
    print(f"Verdict: {verdict}")


def format_native_line(label: str, result: dict) -> str:
    if not result.get("available"):
        return f"{label}: unavailable"
    return "{label}: {matrix_size}x{matrix_size}, {elapsed_ms:.2f} ms, {gflops:.3f} GFLOPS".format(
        label=label,
        **result,
    )


if __name__ == "__main__":
    main()
