.PHONY: dev test test-cov lint format format-check type-check scrub-corpus ci docker-build docker-up docker-down clean

dev:
	uv run uvicorn app.main:app --reload --host 0.0.0.0 --port 8888

test:
	uv run pytest -x -v --tb=short -m "not live"

test-cov:
	uv run pytest --cov=app --cov-report=term-missing --cov-fail-under=80

lint:
	uv run ruff check .

format:
	uv run ruff format .
	uv run ruff check --fix .

format-check:
	uv run ruff format --check .

type-check:
	uv run mypy app/
	uv run pyright

scrub-corpus:
	uv run python scripts/scrub_corpus.py

ci: lint format-check type-check scrub-corpus test

docker-build:
	docker compose build

docker-up:
	docker compose up -d

docker-down:
	docker compose down

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type d -name .pytest_cache -exec rm -rf {} +
	find . -type d -name .mypy_cache -exec rm -rf {} +
	find . -type d -name .ruff_cache -exec rm -rf {} +
	rm -rf htmlcov .coverage
