# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright (C) 2026 Shibaji Chakraborty
#
# `make` lists the targets. Another interpreter: make PY=/path/to/python
ENV   ?= skymamba
CONDA ?= conda
PY    ?= $(shell $(CONDA) run -n $(ENV) which python 2>/dev/null || echo python)
JOBS  ?= 8
# One thread per test worker: the tests run side by side, and threads of the linear algebra library only get in their way
export OMP_NUM_THREADS ?= 1
export OPENBLAS_NUM_THREADS ?= 1
export MKL_NUM_THREADS ?= 1
SRC    = src tests examples scripts docs

.DEFAULT_GOAL := help
.PHONY: help env dev test slow cov lint fmt types spdx release-check docs figures build qa clean publish-on publish-off publish-status publish-tag

help: ## Show this list
	@awk 'BEGIN {FS = ":.*##"} /^[a-z-]+:.*##/ {printf "  %-14s %s\n", $$1, $$2}' $(MAKEFILE_LIST)
env: ## Create the conda environment
	$(CONDA) create -y -n $(ENV) python=3.12
dev: ## Editable install with the development tools
	$(PY) -m pip install -e ".[models,msis,plots,plots3d,dev,docs]"
test: ## Run the fast tests
	$(PY) -m pytest -q -n $(JOBS) -m "not slow"
slow: ## Run the slow tests
	$(PY) -m pytest -q -n $(JOBS) -m "slow" || [ $$? -eq 5 ]  # 5: there are none
cov: ## Fast tests with the coverage floors
	$(PY) -m pytest -q -n $(JOBS) -m "not slow" --cov=skymamba --cov-report=xml
	$(PY) scripts/check_coverage_floors.py
lint: ## Lint and formatting
	$(PY) -m ruff check $(SRC)
	$(PY) -m ruff format --check $(SRC)
fmt: ## Fix lint and formatting
	$(PY) -m ruff check --fix $(SRC)
	$(PY) -m ruff format $(SRC)
types: ## Type check
	$(PY) -m mypy
spdx: ## Licence headers
	$(PY) scripts/check_spdx.py
release-check: ## Version, changelog and citation agree (TAG=vX.Y.Z compares a tag)
	$(PY) scripts/check_release.py $(if $(TAG),--tag $(TAG),)
docs: ## Build the documentation from scratch; warnings are errors
	PYTHONWARNINGS=ignore $(PY) -m sphinx -q -E -W --keep-going -b dirhtml docs docs/_build/dirhtml
figures: ## Run the examples and store their figures and printed text for the documentation
	$(PY) scripts/make_figures.py
build: ## Build the distributions and check what is inside
	rm -rf dist build
	$(PY) -m build -q
	$(PY) -m twine check dist/*
	$(PY) scripts/check_dist.py
qa: lint types spdx release-check cov docs ## Everything that should pass before a commit
clean: ## Remove build output and caches
	rm -rf build dist .coverage coverage.xml .pytest_cache .ruff_cache .mypy_cache docs/_build

# Switch of the release workflow, see docs/dev/release.md. These change the settings of the repository on GitHub.
REPO   ?= shibaji7/skymamba
VARAPI  = repos/$(REPO)/actions/variables
setvar  = gh api -X PATCH $(VARAPI)/$(1) -f value=$(2) >/dev/null 2>&1 || gh api -X POST $(VARAPI) -f name=$(1) -f value=$(2) >/dev/null

publish-on: ## Let a pushed tag be published
	$(call setvar,PUBLISH_ENABLED,true)
publish-off: ## Only check and build a pushed tag
	$(call setvar,PUBLISH_ENABLED,false)
publish-status: ## Show whether publishing is on
	@gh api $(VARAPI) --jq '[.variables[]|select(.name=="PUBLISH_ENABLED")|.value][0] // "not set: nothing is published"'
publish-tag: ## Publish a tag that was held back: make publish-tag TAG=vX.Y.Z
	@test -n "$(TAG)" || { echo "usage: make publish-tag TAG=vX.Y.Z"; exit 1; }
	gh workflow run release.yml --ref $(TAG) -R $(REPO)
