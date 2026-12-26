PYTHON := $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; else echo python; fi)
PYTEST := $(shell if [ -x .venv/bin/pytest ]; then echo .venv/bin/pytest; else echo pytest; fi)

.PHONY: data train eval test app

data:
	$(PYTHON) src/data_prep.py --out_dir data/processed

train:
	$(PYTHON) src/verifier.py --train --data_dir data/processed --model_out models/meta_classifier.joblib --val_report_out reports/val_model_selection.json --run_lofo

eval:
	$(PYTHON) src/evaluate.py --data_dir data/processed --model_path models/meta_classifier.joblib --out_dir reports

test:
	$(PYTEST) -v

app:
	$(PYTHON) app/app.py
