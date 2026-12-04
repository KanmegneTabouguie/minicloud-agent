.PHONY: lint fmt test test-cov run cli eval

lint:
	ruff check app tests eval

fmt:
	ruff format app tests eval
	ruff check --fix app tests eval

test:            ## L1 unit + L3 contract (no cluster, deps stubbed)
	pytest -q

test-cov:
	pytest --cov=app --cov-report=term-missing

run:             ## serve locally on :8080 (needs OPENAI_BASE_URL + OPENAI_API_KEY)
	uvicorn app.main:app --host 0.0.0.0 --port 8080 --reload

cli:             ## one-shot demo: make cli Q="what is the SCR?"
	python -m app.cli "$(Q)"

eval:            ## RAGAS answer-quality eval against eval/golden.yaml (needs a live LLM)
	pip install -r eval/requirements.txt && python eval/run_eval.py
