from pathlib import Path

from hoprlab import benchmark


def test_native_benchmark_fallbacks_do_not_crash_when_missing(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(benchmark, "PROJECT_ROOT", tmp_path)

    rust = benchmark.rust_benchmark(16)
    c = benchmark.c_benchmark(16)

    assert rust["available"] is False
    assert c["available"] is False
    assert rust["backend"] == "rust"
    assert c["backend"] == "c"
