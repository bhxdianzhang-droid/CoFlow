.PHONY: install test load-samples render-figures verify docker-build

PYTHON ?= python3

install:
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install --no-deps -e .

test:
	PYTHONPATH=. $(PYTHON) -m unittest discover -s tests -p "test_*.py" -v

load-samples:
	PYTHONPATH=. $(PYTHON) scripts/load_datasets.py --domain all --source hf --limit 20 --out-dir data/samples --filename-suffix _sample --write-manifest

render-figures:
	PYTHONPATH=. $(PYTHON) scripts/render_figures.py --results-dir results --assets-dir assets

verify:
	$(PYTHON) -m compileall -q coflow baselines scripts tests
	bash -n scripts/deploy_linux.sh
	PYTHONPATH=. $(PYTHON) -m unittest discover -s tests -p "test_*.py" -v

docker-build:
	docker build -t coflow:latest .
