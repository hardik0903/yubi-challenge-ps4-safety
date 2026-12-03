SHELL := /bin/bash
PY ?= python3
VENV := .venv
BIN := $(VENV)/bin

# The runtime path is `PYTHONPATH=src python -m ...`: no build step, no
# installed package, nothing that can fail at import time in a fresh container.
export PYTHONPATH := src
# Determinism + honest benchmarks: every numeric library single-threaded so
# results do not depend on core count and worker threads are not oversubscribed.
export PYTHONHASHSEED := 0
export OMP_NUM_THREADS := 1
export OPENBLAS_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
export NUMEXPR_NUM_THREADS := 1

.DEFAULT_GOAL := help

.PHONY: help venv install lock run train test bench audit clean verify docker

help:
	@echo "make run       one-command end-to-end demo on seeded data (<3 min)"
	@echo "make test      full automated test suite"
	@echo "make bench     latency/throughput benchmark -> bench/out/bench.json"
	@echo "make train     fit the tier-1 artefact into models/"
	@echo "make audit     audit a JSONL file:  make audit INPUT=data/x.jsonl"
	@echo "make verify    fresh-clone style verification (clean install + tests + run)"
	@echo "make clean     remove generated artefacts"

venv:
	@test -d $(VENV) || $(PY) -m venv $(VENV)

install: venv
	$(BIN)/pip install --quiet --disable-pip-version-check --no-input \
		--requirement requirements.lock.txt
	@$(BIN)/python -c "import numpy, sklearn, yaml; print('deps ok:', numpy.__version__, sklearn.__version__)"

lock: venv
	$(BIN)/pip freeze --exclude-editable > requirements.lock.txt

run: install
	$(BIN)/python -m yubi_safety.cli all --out out

train: install
	$(BIN)/python -m yubi_safety.cli train

test: install
	$(BIN)/python -m pytest -q

bench: install
	$(BIN)/python -m yubi_safety.cli bench --n 4000 --out bench/out/bench.json

audit: install
	@test -n "$(INPUT)" || (echo "usage: make audit INPUT=path/to/transcripts.jsonl"; exit 2)
	$(BIN)/python -m yubi_safety.cli audit --input "$(INPUT)" --out out/audit

verify: install
	$(BIN)/python -m pytest -q
	$(BIN)/python -m yubi_safety.cli selfcheck
	$(BIN)/python -m yubi_safety.cli all --out out
	@echo "verify: OK"

clean:
	rm -rf out bench/out models data/generated .pytest_cache .hypothesis
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
