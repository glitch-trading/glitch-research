verify:
    uv run --locked ruff format --check quant
    uv run --locked ruff check quant
    uv run --locked mypy quant
    uv run --locked pytest
    uv build --out-dir dist
