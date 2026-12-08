PYTHON ?= python

.PHONY: setup clean-data train experiments reproduce test lint api dashboard docker-up

setup:
	$(PYTHON) -m pip install -e ".[dev]"

clean-data:
	$(PYTHON) -m src.pipeline.cli clean --data-config configs/data.yaml

train:
	$(PYTHON) -m src.pipeline.cli train --data-config configs/data.yaml --model-config configs/model.yaml --exp-config configs/exp.yaml

experiments:
	$(PYTHON) -m src.pipeline.cli experiment --code core --output outputs/experiment_results.json

reproduce: clean-data train experiments
	@echo "Full pipeline reproduction complete. Artifacts saved under outputs/."

test:
	$(PYTHON) -m pytest tests/ -v

lint:
	$(PYTHON) -m ruff check src api app tests

api:
	uvicorn api.main:app --reload --port 8000

dashboard:
	streamlit run app/streamlit_app.py --server.port 8501

docker-up:
	docker compose up --build
