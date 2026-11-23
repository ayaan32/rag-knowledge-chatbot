.PHONY: install test ingest serve eval eval-offline

install:      ; uv sync
test:         ; RAGBOT_PROVIDER=fake uv run pytest -q
ingest:       ; uv run ragbot ingest data/kb
serve:        ; uv run uvicorn ragbot.api:app --reload --port 8000
eval:         ; uv run python -m eval.evaluate_retrieval && uv run python -m eval.evaluate_answers
eval-offline: ; uv run python -m eval.evaluate_retrieval --provider fake && uv run python -m eval.evaluate_answers --provider fake
