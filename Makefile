NATIVE := uv --no-config run setup_native.py
CPU := uv run --frozen --group cpu

.PHONY: help check format setup-training setup-all test

help:
	@echo 'make check           Check lint, formatting, types and import boundaries'
	@echo 'make format          Apply safe Ruff fixes and format Python files'
	@echo 'make setup-training  Install single-GPU training dependencies'
	@echo 'make setup-all       Install training, distributed and serving dependencies'
	@echo 'make test            Run fused training tests on one Hopper GPU'

check:
	$(CPU) ruff check .
	$(CPU) ruff format --check .
	$(CPU) ty check
	$(CPU) lint-imports

format:
	$(CPU) ruff check --fix-only .
	$(CPU) ruff format .

setup-training:
	$(NATIVE) install --profile training

setup-all:
	$(NATIVE) install --profile all

test:
	$(NATIVE) test
