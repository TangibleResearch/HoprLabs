PYTHON ?= python3
VENV := hoprlab/.venv
PIP := $(VENV)/bin/pip
PYTEST := $(VENV)/bin/python -m pytest
HOPRLAB := $(VENV)/bin/hoprlab

.PHONY: setup test build benchmark reliability doctor clean

setup:
	$(PYTHON) -m venv $(VENV)
	$(PIP) install -e "hoprlab[dev]"

test:
	cd hoprlab && .venv/bin/python -m pytest

build:
	$(MAKE) -C hoprlab/native/c
	cd hoprlab/native/rust && cargo build --release

benchmark:
	cd hoprlab && .venv/bin/hoprlab benchmark --matrix-size 128

reliability:
	cd hoprlab && .venv/bin/python scripts/test_reliability_speed.py

doctor:
	cd hoprlab && .venv/bin/hoprlab doctor

clean:
	$(MAKE) -C hoprlab/native/c clean
	rm -rf hoprlab/native/rust/target .pytest_cache hoprlab/.pytest_cache
