# Contributing to LLM Fine-Tuning Pipeline

Thank you for your interest in contributing! This guide will help you get started.

## Getting Started

1. Fork the repository
2. Clone your fork:
   ```bash
   git clone https://github.com/YOUR_USERNAME/LLM-fine-tuning-pipeline.git
   cd LLM-fine-tuning-pipeline
   ```
3. Set up the development environment:
   ```bash
   uv venv && uv pip install -e ".[dev]"
   ```
4. Create a feature branch:
   ```bash
   git checkout -b feature/your-feature-name
   ```

## Development Workflow

### Code Style

- We use **Ruff** for linting and formatting
- **Type hints** are required on all functions
- **Google-style docstrings** for all public functions and classes
- Run before committing:
  ```bash
  ruff check src/ scripts/ tests/
  ruff format src/ scripts/ tests/
  ```

### Testing

- Write tests for all new functionality
- Tests go in `tests/` mirroring the `src/` structure
- Run tests with: `pytest tests/ -v`
- Ensure existing tests pass before submitting

### Commit Messages

Use [Conventional Commits](https://www.conventionalcommits.org/):

- `feat:` — New feature
- `fix:` — Bug fix
- `docs:` — Documentation only
- `test:` — Adding or fixing tests
- `refactor:` — Code change that neither fixes a bug nor adds a feature
- `chore:` — Build process or auxiliary tool changes

### Pull Requests

1. Update documentation if needed
2. Add tests for new features
3. Ensure CI passes
4. Write a clear PR description explaining the change

## Adding Model Support

To add support for a new model:

1. Add the model's LoRA target modules to `src/training/model_setup.py`
2. Create a default training recipe in `configs/recipes/`
3. Update the supported models table in `README.md`
4. Add tests

## Reporting Issues

Use the issue templates provided:
- **Bug Report** — For bugs and unexpected behavior
- **Feature Request** — For new features
- **Model Request** — To request new model support

## Code of Conduct

Be respectful and constructive. We're all here to build great open-source tools together.
