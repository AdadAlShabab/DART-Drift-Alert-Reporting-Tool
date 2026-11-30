PY ?= python
CONFIG ?= configs/demo.yaml
OUT ?= reports

.PHONY: help install demo test report baseline list-baselines docker-demo clean

help:
	@echo "DART - Drift Alert Reporting Tool"
	@echo "  make install        install the package in editable mode"
	@echo "  make demo           synthetic data -> baseline -> full report (< 5 min)"
	@echo "  make test           run the test suite (unittest, no extra deps)"
	@echo "  make report         run a drift report for CONFIG=$(CONFIG)"
	@echo "  make baseline       rebuild the demo baseline artifact"
	@echo "  make list-baselines list stored baseline versions"
	@echo "  make docker-demo    build the image and run the demo inside it"
	@echo "  make clean          remove generated data, baselines and reports"

install:
	$(PY) -m pip install -e . --quiet

demo: install
	$(PY) -m drift_alert demo --config $(CONFIG) --out $(OUT)

test: install
	$(PY) -m unittest discover -s tests -t . -v

report: install
	$(PY) -m drift_alert report --config $(CONFIG) --out $(OUT)

baseline: install
	$(PY) -m drift_alert baseline create --config $(CONFIG)

list-baselines: install
	$(PY) -m drift_alert baseline list --config $(CONFIG)

docker-demo:
	docker build -t dart .
	docker run --rm -v "$(PWD)/reports:/app/reports" dart

clean:
	rm -rf data baselines reports build dist *.egg-info
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +
