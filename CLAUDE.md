# LLM Fine-Tuning Pipeline

## Project Overview
A modular, config-driven LLM fine-tuning pipeline supporting LoRA, QLoRA,
full fine-tuning, and preference alignment (DPO/ORPO). Designed for
production use with reproducible YAML recipes.

## Tech Stack
- Python 3.11+, PyTorch 2.5+, Transformers, TRL, PEFT, Accelerate
- DeepSpeed ZeRO for distributed training
- Unsloth for kernel-level optimization
- vLLM for inference
- YAML-based config system

## Code Conventions
- Type hints on all functions
- Google-style docstrings
- Ruff for linting, Black for formatting
- Tests in tests/ mirroring src/ structure
- All training configs are YAML recipes in configs/recipes/

## Architecture
- `src/data/` — Dataset loading, formatting (Alpaca/ShareGPT/ChatML), validation
- `src/training/` — Training pipeline, SFT/DPO trainers, callbacks, checkpointing
- `src/evaluation/` — LM Evaluation Harness wrappers, custom metrics
- `src/export/` — Model merging, GGUF quantization, HuggingFace Hub upload
- `src/utils/` — Logging, config parsing, GPU utilities
- `scripts/` — CLI entrypoints (run_sft.py, run_dpo.py, run_eval.py, etc.)
- `configs/recipes/` — YAML training recipes per model

## Commands
- `python scripts/run_sft.py --config configs/recipes/<recipe>.yaml` — Run SFT training
- `python scripts/run_eval.py --config configs/eval_configs/<config>.yaml` — Run evaluation
- `python scripts/run_export.py --config configs/recipes/<recipe>.yaml` — Export/quantize model
- `ruff check src/ scripts/ tests/` — Lint
- `pytest tests/ -v` — Run tests
