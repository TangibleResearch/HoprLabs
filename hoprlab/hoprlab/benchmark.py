from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run_benchmarks(matrix_size: int = 256) -> list[dict[str, Any]]:
    return [
        python_matmul_benchmark(matrix_size),
        rust_benchmark(matrix_size),
        c_benchmark(matrix_size),
    ]


def python_matmul_benchmark(matrix_size: int = 256) -> dict[str, Any]:
    n = matrix_size
    a = [[float((i + j) % 13) for j in range(n)] for i in range(n)]
    b = [[float((i * j + 1) % 17) for j in range(n)] for i in range(n)]
    c = [[0.0 for _ in range(n)] for _ in range(n)]

    start = time.perf_counter()
    for i in range(n):
        for k in range(n):
            aik = a[i][k]
            row_b = b[k]
            row_c = c[i]
            for j in range(n):
                row_c[j] += aik * row_b[j]
    elapsed_ms = (time.perf_counter() - start) * 1000

    return benchmark_payload("python", n, elapsed_ms)


def rust_benchmark(matrix_size: int = 256) -> dict[str, Any]:
    rust_dir = PROJECT_ROOT / "native" / "rust"
    if not (rust_dir / "Cargo.toml").exists():
        return unavailable("rust", "native/rust/Cargo.toml not found")

    try:
        completed = subprocess.run(
            ["cargo", "run", "--release", "--quiet", "--", str(matrix_size)],
            cwd=rust_dir,
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (FileNotFoundError, subprocess.SubprocessError) as exc:
        return unavailable("rust", str(exc))

    return parse_native_json("rust", completed.stdout)


def c_benchmark(matrix_size: int = 256) -> dict[str, Any]:
    executable = PROJECT_ROOT / "native" / "c" / "matmul"
    if sys.platform == "win32":
        executable = executable.with_suffix(".exe")
    if not executable.exists():
        return unavailable("c", "native/c/matmul is not compiled")

    try:
        completed = subprocess.run(
            [str(executable), str(matrix_size)],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except subprocess.SubprocessError as exc:
        return unavailable("c", str(exc))

    return parse_native_json("c", completed.stdout)


def parse_native_json(backend: str, stdout: str) -> dict[str, Any]:
    try:
        payload = json.loads(stdout.strip().splitlines()[-1])
    except (json.JSONDecodeError, IndexError) as exc:
        return unavailable(backend, f"invalid JSON output: {exc}")

    payload.setdefault("backend", backend)
    payload.setdefault("memory_touched_mb", memory_touched_mb(int(payload["matrix_size"])))
    payload["available"] = True
    return payload


def benchmark_payload(backend: str, matrix_size: int, elapsed_ms: float) -> dict[str, Any]:
    operations = 2 * matrix_size**3
    gflops = operations / ((elapsed_ms / 1000) * 1e9) if elapsed_ms > 0 else 0.0
    return {
        "backend": backend,
        "matrix_size": matrix_size,
        "elapsed_ms": elapsed_ms,
        "gflops": gflops,
        "memory_touched_mb": memory_touched_mb(matrix_size),
        "available": True,
    }


def memory_touched_mb(matrix_size: int) -> float:
    return (3 * matrix_size * matrix_size * 4) / (1024**2)


def unavailable(backend: str, reason: str) -> dict[str, Any]:
    return {"backend": backend, "available": False, "reason": reason}
