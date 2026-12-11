.PHONY: install install-vlm lint type test test-slow eval curve up down logs docker-build calib clean

PY ?= python3.11

install:
	$(PY) -m pip install -e ".[dev]"

install-vlm:
	$(PY) -m pip install -e ".[vlm]"

lint:
	ruff check src tests

type:
	mypy src/kyc_di

test:
	$(PY) -m pytest -m "not slow"

test-slow:
	$(PY) -m pytest

# Golden-set evaluation: results JSONL vs gold JSONL.
eval:
	$(PY) -m kyc_di.eval --results data/out/results.jsonl --gold data/golden/gold.jsonl

# Plot risk-coverage curve and pick tau_accept per field tier.
curve:
	$(PY) -m kyc_di.confidence --scores data/out/scores.jsonl --plot data/out/risk_coverage.png

# Fit isotonic calibration on golden set (writes versioned artifact).
calib:
	$(PY) -m kyc_di.confidence --fit data/golden/scores_labeled.jsonl --out data/artifacts/calibration.json

up:
	docker compose up --build -d

down:
	docker compose down

logs:
	docker compose logs -f api

docker-build:
	docker build -t kyc-di:dev .

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache dist build src/*.egg-info
	find . -type d -name __pycache__ -exec rm -rf {} +
