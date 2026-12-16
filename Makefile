PY := .venv/bin/python -I
HF := https://huggingface.co/datasets

.PHONY: setup data run eval test

setup:
	python3.11 -m venv .venv
	.venv/bin/pip install -q -r requirements.txt
	ollama pull qwen2.5:3b
	ollama pull nomic-embed-text

# Download Banking77 and CLINC150 (about 1 MB), build the agent map, test and dev sets.
data:
	mkdir -p data/raw/banking77 data/raw/clinc_oos
	for s in train test; do curl -sfL -o data/raw/banking77/$$s.parquet $(HF)/PolyAI/banking77/resolve/main/data/$$s-00000-of-00001.parquet; done
	curl -sfL -o data/raw/banking77/README.md $(HF)/PolyAI/banking77/resolve/main/README.md
	for s in train validation test; do curl -sfL -o data/raw/clinc_oos/$$s.parquet $(HF)/clinc/clinc_oos/resolve/main/plus/$$s-00000-of-00001.parquet; done
	curl -sfL -o data/raw/clinc_oos/README.md $(HF)/clinc/clinc_oos/resolve/main/README.md
	$(PY) src/data.py

# Fit and tune routers on train/dev, then route the test set. The LLM passes take hours on a laptop CPU
# and are resumable: rerun the same target after an interruption.
run:
	$(PY) src/build.py
	$(PY) src/run.py fast
	$(PY) src/run.py llm
	$(PY) src/run.py llm-dev

eval:
	$(PY) src/cascade.py
	$(PY) src/evaluate.py
	$(PY) src/charts.py

test:
	.venv/bin/pytest -q
