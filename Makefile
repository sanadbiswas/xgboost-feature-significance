.PHONY: install test lint tables example

install:
	pip install -e ".[dev]"

test:
	pytest -q

lint:
	ruff check src tests scripts examples

tables:
	python scripts/build_report_tables.py

example:
	python examples/quickstart.py
