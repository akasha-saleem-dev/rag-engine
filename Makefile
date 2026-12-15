.PHONY: install dev test lint fmt cov bench serve docker clean

install:
	pip install -e .

dev:
	pip install -e ".[api,dev]"

test:
	pytest -q

cov:
	pytest --cov=src/ragengine --cov-report=term-missing --cov-report=html

lint:
	ruff check src tests

fmt:
	ruff check --fix src tests && ruff format src tests

bench:
	python scripts/benchmark.py

serve:
	uvicorn ragengine.api:app --reload --port 8000

docker:
	docker compose up --build

clean:
	rm -rf .pytest_cache .ruff_cache htmlcov .coverage build dist *.egg-info
	find . -type d -name __pycache__ -exec rm -rf {} +
