from __future__ import annotations

import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys

import typer

from hoprlab.benchmark import run_benchmarks
from hoprlab.config import ConfigError, load_config
from hoprlab.estimator import estimate
from hoprlab.reliability import (
    config_warning_check,
    deterministic_estimate_check,
    memory_sanity_check,
    score_reliability,
    speed_sanity_check,
)
from hoprlab.report import format_benchmark_report, format_estimate_report, format_warning_report


app = typer.Typer(help="Simulate the math before you train the model.")


@app.command(name="estimate")
def estimate_cmd(
    config_path: Path = typer.Argument(..., help="Path to a HoprLab YAML config."),
    json_output: bool = typer.Option(False, "--json", help="Print machine-readable JSON."),
) -> None:
    """Estimate memory, speed, and token budget for a training config."""
    config = _load(config_path)
    result = estimate(config)
    typer.echo(_json(result.to_dict()) if json_output else format_estimate_report(result))


@app.command(name="simulate")
def simulate_cmd(
    config_path: Path = typer.Argument(..., help="Path to a HoprLab YAML config."),
    json_output: bool = typer.Option(False, "--json", help="Print machine-readable JSON."),
) -> None:
    """Run config risk checks and print warnings."""
    config = _load(config_path)
    result = estimate(config)
    warnings = config_warning_check(config, result)
    payload = {"project_name": result.project_name, "warnings": warnings, "warning_count": len(warnings)}
    typer.echo(_json(payload) if json_output else format_warning_report(warnings))


@app.command()
def benchmark(
    matrix_size: int = typer.Option(256, "--matrix-size", "-n", help="Square matrix size."),
    json_output: bool = typer.Option(False, "--json", help="Print machine-readable JSON."),
) -> None:
    """Run Python benchmark and optional Rust/C benchmarks."""
    results = run_benchmarks(matrix_size)
    typer.echo(_json({"benchmarks": results}) if json_output else format_benchmark_report(results))


@app.command(name="test-reliability")
def test_reliability_cmd(
    config_path: Path = typer.Argument(..., help="Path to a HoprLab YAML config."),
    json_output: bool = typer.Option(False, "--json", help="Print machine-readable JSON."),
) -> None:
    """Run deterministic, sanity, speed, and scoring checks."""
    config = _load(config_path)
    result = estimate(config)
    deterministic = deterministic_estimate_check(config)
    memory_ok = memory_sanity_check(result)
    speed_ok = speed_sanity_check(result)
    warnings = config_warning_check(config, result)
    score = score_reliability(config, result)

    if json_output:
        typer.echo(
            _json(
                {
                    "deterministic_estimates": deterministic,
                    "memory_sanity": memory_ok,
                    "speed_sanity": speed_ok,
                    "config_warning_count": len(warnings),
                    "warnings": warnings,
                    "reliability_score": score,
                }
            )
        )
        return

    typer.echo("HoprLab Reliability")
    typer.echo("-------------------")
    typer.echo(f"Deterministic estimates: {'PASS' if deterministic else 'FAIL'}")
    typer.echo(f"Memory sanity: {'PASS' if memory_ok else 'FAIL'}")
    typer.echo(f"Speed sanity: {'PASS' if speed_ok else 'FAIL'}")
    typer.echo(f"Config warnings: {len(warnings)}")
    typer.echo(f"Reliability score: {score}/100")


@app.command()
def doctor(json_output: bool = typer.Option(False, "--json", help="Print machine-readable JSON.")) -> None:
    """Check local HoprLab tooling and optional research-stack runtimes."""
    checks = [
        runtime_check("python", sys.executable, ["--version"]),
        runtime_check("cargo", shutil.which("cargo"), ["--version"]),
        runtime_check("cc", shutil.which("cc"), ["--version"]),
        runtime_check("octave", shutil.which("octave"), ["--version"]),
        runtime_check("R", shutil.which("R"), ["--version"]),
        runtime_check("julia", shutil.which("julia"), ["--version"]),
        runtime_check("ghc", shutil.which("ghc"), ["--version"]),
    ]
    payload = {
        "platform": platform.platform(),
        "checks": checks,
        "ok": all(check["available"] for check in checks),
    }

    if json_output:
        typer.echo(_json(payload))
        return

    typer.echo("HoprLab Doctor")
    typer.echo("--------------")
    typer.echo(f"Platform: {payload['platform']}")
    for check in checks:
        status = "available" if check["available"] else "missing"
        version = f" ({check['version']})" if check.get("version") else ""
        typer.echo(f"{check['name']}: {status}{version}")
    typer.echo(f"Overall: {'OK' if payload['ok'] else 'NEEDS ATTENTION'}")


def _load(config_path: Path) -> dict:
    try:
        return load_config(config_path)
    except ConfigError as exc:
        raise typer.BadParameter(str(exc)) from exc


def runtime_check(name: str, executable: str | None, args: list[str]) -> dict[str, object]:
    if executable is None:
        return {"name": name, "available": False, "version": None}
    try:
        completed = subprocess.run(
            [executable, *args],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {"name": name, "available": False, "version": None, "error": str(exc)}

    output = (completed.stdout or completed.stderr).strip().splitlines()
    return {
        "name": name,
        "available": completed.returncode == 0,
        "version": output[0] if output else None,
    }


def _json(payload: object) -> str:
    return json.dumps(payload, indent=2, sort_keys=True)


if __name__ == "__main__":
    app()
