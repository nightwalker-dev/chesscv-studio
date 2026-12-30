PYTHON ?= .venv/bin/python
HOST ?= 127.0.0.1
PORT ?= 8000

.PHONY: run test install calibrate collect train clean

install:
	$(PYTHON) -m pip install -e ".[dev]"

run:
	$(PYTHON) -m chesscv --host $(HOST) --port $(PORT)

test:
	$(PYTHON) -m pytest -v

collect:
	$(PYTHON) scripts/collect_data.py --source 0 --out datasets/my_board

train:
	$(PYTHON) scripts/train.py --data datasets/my_board --out models/piece_cnn.pt

clean:
	rm -rf __pycache__ .pytest_cache build dist *.egg-info
