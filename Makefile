# Shortcuts. Each target is a single documented command (see README).
.PHONY: install data run quick test api demo

install:
	pip install -r requirements.txt

data:
	python scripts/download_data.py

run:            ## full pipeline: tables, figures, serving model
	python -m src.pipeline

quick:          ## fast smoke test of the whole pipeline (~1 min)
	python -m src.pipeline --quick

test:
	pytest -q

api:
	uvicorn app.main:app --reload

demo:           ## call the model without starting a server
	python scripts/demo_request.py --offline
