.PHONY: install test lint tables figures example

install:
	pip install -e ".[dev]"

test:
	pytest -q

lint:
	ruff check src tests scripts examples

tables:
	python scripts/build_report_tables.py

figures:
	python scripts/make_paper_figures.py

example:
	python examples/quickstart.py
