.PHONY: install test lint format tables figures example

install:
	pip install -e ".[dev]"

test:
	python -m pytest --cov --cov-report=term-missing

lint:
	python -m ruff check .
	python -m ruff format --check .
	python -m mypy

format:
	python -m ruff check --fix .
	python -m ruff format .

tables:
	python scripts/build_report_tables.py

figures:
	python scripts/make_paper_figures.py

example:
	python examples/quickstart.py
