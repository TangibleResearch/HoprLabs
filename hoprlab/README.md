# HoprLab

HoprLab is a CLI and research toolkit for testing complex AI math before expensive model training. It helps answer a simple question before the training bill arrives:

> Simulate the math before you train the model.

The MVP estimates model size, activation memory, optimizer memory, approximate VRAM usage, rough training time, token budgets, config risk warnings, benchmark speed, and reliability.

## What Hopr J Means

Hopr J is the broader research stack behind HoprLab:

- Haskell for type-safe experiment definitions later.
- Octave for math prototypes later.
- Python for AI glue, experiments, CLI orchestration, YAML parsing, and reports.
- R for statistical analysis later.
- Julia for fast numerical math later.

This MVP uses Python for the working toolkit, Rust for fast native estimation and benchmarks, and C for low-level matrix multiplication kernels.

## Why Rust And C

Python keeps the CLI and research workflow easy to inspect. Rust gives a path toward safer high-performance estimation modules. C gives a tiny, direct benchmark kernel for matrix multiplication and memory-touch measurements. Native components are optional: HoprLab falls back gracefully when Rust or C are not compiled.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Run Examples

```bash
hoprlab estimate configs/example_transformer.yaml
hoprlab simulate configs/example_transformer.yaml
hoprlab benchmark
hoprlab test-reliability configs/example_transformer.yaml
hoprlab doctor
python scripts/test_reliability_speed.py
```

You can also run without installing the entry point:

```bash
python -m hoprlab.cli estimate configs/example_transformer.yaml
```

Most commands support machine-readable output:

```bash
hoprlab estimate configs/example_transformer.yaml --json
hoprlab simulate configs/example_transformer.yaml --json
hoprlab benchmark --json
hoprlab test-reliability configs/example_transformer.yaml --json
hoprlab doctor --json
```

## Native Benchmarks

Rust:

```bash
cd native/rust
cargo run --release
```

C:

```bash
cd native/c
make
./matmul 512
```

Both native tools print JSON like:

```json
{
  "backend": "c",
  "matrix_size": 512,
  "elapsed_ms": 123.4,
  "gflops": 2.1
}
```

## Run Tests

```bash
pytest
```

## Current Limitations

HoprLab does not train models yet. The formulas are intentionally simple and should be treated as planning estimates, not hardware-accurate profilers. Native benchmarks are naive kernels, not optimized BLAS replacements. The current model support is focused on transformer-style configs.

The useful MVP questions are:

- Can this model fit in memory?
- Is this training run likely to waste time?
- How risky is this config?
- Which backend is fastest on this machine?
- Are the estimates deterministic and reliable?
