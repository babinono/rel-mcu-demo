.PHONY: setup test demo

VENV := .venv
PY := $(VENV)/bin/python
PIP := $(VENV)/bin/pip
# Prefer the newest Python >=3.10 available; requirements say 3.10+ and some
# type hints here rely on PEP 604 (`X | Y`) syntax being valid at parse time.
PYTHON_BIN := $(shell command -v python3.13 || command -v python3.12 || command -v python3.11 || command -v python3.10 || command -v python3)

setup:
	$(PYTHON_BIN) -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	@$(PY) -c "import sys; assert sys.version_info >= (3, 10), f'Python 3.10+ required, got {sys.version}'" \
		|| (echo "ERROR: $(PYTHON_BIN) is older than 3.10 -- install Python 3.10+ and re-run make setup" && exit 1)

test:
	$(PY) -m pytest tests/ -v

demo:
	$(VENV)/bin/streamlit run app.py
