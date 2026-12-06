.PHONY: install install-dev lint test bench docker-build clean

PYTHON ?= python

install:
	$(PYTHON) -m pip install -e .

install-dev:
	$(PYTHON) -m pip install -e ".[dev]"

lint:
	ruff check .

test:
	pytest -q

bench:
	$(PYTHON) -m eval.run_bench

docker-build:
	docker build -t pdf-cheap-router .

clean:
	rm -rf build dist *.egg-info src/*.egg-info .pytest_cache .ruff_cache .pdf_router_cache
	find . -type d -name "__pycache__" -exec rm -rf {} +
