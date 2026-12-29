export PYTHONPATH := $(CURDIR)/src:$(PYTHONPATH)
PYTHON ?= python3
RUNTIME ?= $(PYTHON)
.PHONY: verify test docs image

verify:
	$(PYTHON) tools/publishing/v5_artifacts.py verify

test:
	$(RUNTIME) -m unittest discover -s tests

docs:
	$(RUNTIME) tools/documentation/figures.py
	$(RUNTIME) tools/documentation/check_docs.py

image: verify
	docker build -t trafficvision-v5 .
