.PHONY: check compile test

compile:
	.venv/bin/python -m compileall -q src

test:
	PYTHONPATH=src .venv/bin/python -m pytest -q

check: compile test
