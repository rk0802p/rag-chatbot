PYTHON ?= python
VENV ?= .venv
PIP := $(VENV)/bin/pip
PY := $(VENV)/bin/python
RUFF := $(VENV)/bin/ruff

.PHONY: install lint test eval-quick run docker-build docker-up docker-down

install:
	$(PYTHON) -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple -r requirements.lock

lint:
	$(RUFF) check .

test:
	$(PY) -m pytest -q

eval-quick:
	$(PY) -m pytest -q tests/test_regressions.py tests/test_phase5_ui.py

run:
	$(VENV)/bin/streamlit run frontend.py

docker-build:
	docker build -t rag-chatbot:local .

docker-up:
	docker compose up --build -d

docker-down:
	docker compose down
