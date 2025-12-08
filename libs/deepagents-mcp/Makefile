.PHONY: test lint format clean install dev

# Default Python version
PYTHON ?= python

test:
	uv run pytest tests/ -v --cov=deepagents_mcp --cov-report=term-missing

lint:
	uv run ruff check deepagents_mcp tests
	uv run ruff format --check deepagents_mcp tests

format:
	uv run ruff format deepagents_mcp tests
	uv run ruff check --fix deepagents_mcp tests

clean:
	rm -rf build dist *.egg-info .pytest_cache .ruff_cache .mypy_cache __pycache__
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

install:
	uv sync

dev:
	uv sync --group dev --group test --group lint

server-http:
	uv run deepagents-mcp-server http

server-stdio:
	uv run deepagents-mcp-server stdio

