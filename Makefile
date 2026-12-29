PYTHON ?= python3
RUNTIME ?= .venv-local-gpu/bin/python
.PHONY: verify test docs image

verify:
	$(PYTHON) scripts/release/v5_artifacts.py verify

test:
	$(RUNTIME) -m unittest discover -s tests

docs:
	$(RUNTIME) scripts/release/figures.py
	$(RUNTIME) scripts/release/check_docs.py

image: verify
	docker build -t trafficvision-v5 .
