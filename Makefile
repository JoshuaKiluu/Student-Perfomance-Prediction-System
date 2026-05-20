.PHONY: install eda train evaluate test api app screenshots all docker-up docker-train

install:
	pip install -r requirements.txt

eda:
	python scripts/run_eda.py

train:
	python scripts/train.py

evaluate:
	python scripts/evaluate.py

test:
	pytest

api:
	uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

app:
	streamlit run app/main.py

screenshots:
	python scripts/generate_screenshots.py

all: eda train test screenshots

docker-up:
	docker compose up --build

docker-train:
	docker compose --profile train run --rm train
