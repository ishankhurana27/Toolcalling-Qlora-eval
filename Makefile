# Thin wrapper: every target is `python -m tle <command>`. On Windows without make, run those directly.
PY ?= python
MODEL ?= api
ARGS ?=

.PHONY: data decontam train merge eval latency analyze report reproduce test lint check

data:
	$(PY) -m tle data $(ARGS)

decontam:
	$(PY) -m tle decontam

train:
	$(PY) -m tle train $(ARGS)

merge:
	$(PY) -m tle merge $(TRAIN_RUN)

eval:
	$(PY) -m tle eval --model $(MODEL) $(ARGS)

latency:
	$(PY) -m tle latency --model $(MODEL) $(ARGS)

analyze:
	$(PY) -m tle analyze

report:
	$(PY) -m tle report

reproduce:
	$(PY) -m tle reproduce

check:
	$(PY) -m tle check-bfcl

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check src tests
