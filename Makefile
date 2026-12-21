.PHONY: test lint check

test:
	uv run pytest --cov=agent_federated_learning --cov-report=term-missing --cov-fail-under=85

lint:
	ruff check .

check: lint test
