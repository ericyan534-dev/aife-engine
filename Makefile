# `make sample` runs every stage on the bundled data in a few minutes; outputs land in out/sample/.
PY ?= python
AIFE = $(PY) -m aife --config configs/sample.toml
S = out/sample
WDC = data/sample

.PHONY: sample check test lint figures clean

sample:
	$(AIFE) corpus --input 2023=$(WDC)/wdc-2023-12-jobposting.nq.gz --input 2024=$(WDC)/wdc-2024-12-jobposting.nq.gz --out $(S)/postings.csv
	$(AIFE) canonicalize --postings $(S)/postings.csv --out $(S)/crosswalk.csv
	$(AIFE) extract --postings $(S)/postings.csv --crosswalk $(S)/crosswalk.csv --linked $(S)/linked.csv --out $(S)/longest.csv
	$(AIFE) teacher --postings $(S)/longest.csv --out $(S)/teacher.csv
	$(AIFE) gold-draw --set calibration --postings $(S)/longest.csv --out $(S)/gold-calibration.csv
	$(AIFE) gold-draw --set evaluation --postings $(S)/longest.csv --exclude $(S)/gold-calibration.csv --out $(S)/gold-evaluation.csv
	$(AIFE) simulate-coders --gold $(S)/gold-calibration.csv --teacher $(S)/teacher.csv --out $(S)/coded-calibration.csv
	$(AIFE) simulate-coders --gold $(S)/gold-evaluation.csv --teacher $(S)/teacher.csv --out $(S)/coded-evaluation.csv
	$(AIFE) gold-agree --coded $(S)/coded-calibration.csv --out $(S)/consensus-calibration.csv
	$(AIFE) gold-agree --coded $(S)/coded-evaluation.csv --out $(S)/consensus-evaluation.csv
	$(AIFE) calibrate --teacher $(S)/teacher.csv --consensus $(S)/consensus-calibration.csv --out $(S)/isotonic.json
	$(AIFE) student-train --postings $(S)/longest.csv --teacher $(S)/teacher.csv --out $(S)/student-raw
	$(AIFE) student-train --postings $(S)/longest.csv --teacher $(S)/teacher.csv --calibration $(S)/isotonic.json --out $(S)/student
	$(AIFE) student-score --postings $(S)/longest.csv --model $(S)/student-raw --out $(S)/scores-raw-longest.csv --embeddings $(S)/embeddings-raw-longest.npy
	$(AIFE) student-score --postings $(S)/longest.csv --model $(S)/student --out $(S)/scores-longest.csv --embeddings $(S)/embeddings-longest.npy
	$(AIFE) student-score --postings $(S)/linked.csv --model $(S)/student --out $(S)/scores.csv --embeddings $(S)/embeddings.npy
	$(AIFE) evaluate --gold $(S)/consensus-evaluation.csv --postings $(S)/longest.csv --teacher $(S)/teacher.csv --student $(S)/scores-raw-longest.csv --full $(S)/scores-longest.csv --out $(S)/evaluation.csv
	$(AIFE) panel --postings $(S)/linked.csv --scores $(S)/scores.csv --out $(S)/panel.csv
	$(AIFE) validate-estimators --out $(S)/validation
	$(AIFE) validate-forecast --causal $(S)/validation/causal.json --out $(S)/validation/forecast
	$(AIFE) theory --out $(S)/theory

figures:
	$(PY) scripts/pipeline_figure.py docs/pipeline.svg
	$(PY) -m aife theory --out docs/figures

check: lint test

lint:
	ruff format --check src tests scripts
	ruff check src tests scripts
	mypy src

test:
	pytest

clean:
	rm -rf out
