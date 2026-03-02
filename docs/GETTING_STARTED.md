# Getting Started

This guide walks you through setting up and running your first fine-tuning job.

## Prerequisites

- Python 3.11 or later
- NVIDIA GPU with at least 16GB VRAM (for QLoRA) or 80GB (for full fine-tuning)
- CUDA 12.1 or later
- [uv](https://github.com/astral-sh/uv) package manager (recommended)

## Installation

### Option 1: Using uv (recommended)

```bash
git clone https://github.com/trinity652/LLM-fine-tuning-pipeline.git
cd LLM-fine-tuning-pipeline
uv venv && uv pip install -e ".[dev]"
```

### Option 2: Using pip

```bash
git clone https://github.com/trinity652/LLM-fine-tuning-pipeline.git
cd LLM-fine-tuning-pipeline
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### Option 3: Using Docker

```bash
docker compose build training
```

## Your First Fine-Tuning Job

### 1. Choose a recipe

Browse available recipes in `configs/recipes/`:

- `llama4-8b-qlora.yaml` — QLoRA on Llama 4 8B (single 24GB GPU)
- `qwen3-8b-lora.yaml` — LoRA on Qwen 3.1 8B (single 40GB GPU)
- `mistral-7b-full-ft.yaml` — Full fine-tuning on Mistral 7B (multi-GPU with DeepSpeed)

### 2. Run training

```bash
python scripts/run_sft.py --config configs/recipes/llama4-8b-qlora.yaml
```

### 3. Monitor training

Training logs are printed to the console and saved to the output directory. Enable W&B tracking by setting `tracking.wandb.enabled: true` in your recipe.

### 4. Evaluate the model

```bash
python scripts/run_eval.py --model-path ./output/llama4-8b-qlora --tasks hellaswag,arc_easy
```

### 5. Export for deployment

```bash
# Merge LoRA adapters into base model
python scripts/run_export.py --model-path ./output/llama4-8b-qlora --merge

# Quantize to GGUF for Ollama/llama.cpp
python scripts/run_export.py --model-path ./export_output/merged --quantize q4_k_m
```

## Next Steps

- Read the [Configuration Guide](CONFIGURATION.md) for all available options
- Check out [Recipes](RECIPES.md) for detailed recipe walkthroughs
- See the project README for the full CLI reference
