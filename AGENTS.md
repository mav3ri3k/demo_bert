# Repository Guidelines

## Project Structure & Module Organization
- Root files: `main.py` is the current entry point and `pyproject.toml` defines the package metadata.
- The project uses `uv` as the package manager
- To add new module use `uv add new_module`
- To run a script use `uv run script.py`

## Coding Style & Naming Conventions
- Follow PEP 8 with 4-space indents and maximum 100-character lines; include type hints for all public callables.
- Module and function names use `snake_case`; classes use `PascalCase`; constants are `UPPER_SNAKE`.

