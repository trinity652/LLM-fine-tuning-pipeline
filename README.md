# LLM Fine-Tuning Pipeline

[![CI](https://github.com/trinity652/LLM-fine-tuning-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/trinity652/LLM-fine-tuning-pipeline/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-green.svg)](https://opensource.org/licenses/Apache-2.0)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)

A modular, config-driven LLM fine-tuning pipeline supporting LoRA, QLoRA, full fine-tuning, and preference alignment (DPO/ORPO). Built for reproducibility and production use.

## Features

- **Multiple fine-tuning methods** — Full fine-tuning, LoRA, QLoRA with automatic configuration
- **Broad model support** — Llama 4, Qwen 3.1, Mistral, DeepSeek-V3.2, Gemma 3, and more
- **Data flexibility** — HuggingFace datasets, local JSON/JSONL/CSV with Alpaca, ShareGPT, and ChatML formatters
- **Training optimizations** — Flash Attention 2, gradient checkpointing, mixed precision (bf16/fp16)
- **Distributed training** — DeepSpeed ZeRO Stage 2/3 via Accelerate
- **Experiment tracking** — Weights & Biases, MLflow, TensorBoard integration
- **Evaluation** — LM Evaluation Harness integration with standard benchmarks
- **Export pipeline** — LoRA merging, GGUF quantization, HuggingFace Hub upload
- **Config-driven** — YAML recipes for fully reproducible training runs
- **Production-ready** — Docker support, CI/CD, comprehensive testing

## Architecture

```mermaid
graph TD
    A[YAML Recipe] --> B[TrainingPipeline]
    B --> C[DatasetLoader]
    B --> D[Model Setup]
    B --> E[Trainer Factory]

    C --> C1[HuggingFace Hub]
    C --> C2[Local JSON/JSONL/CSV]
    C --> C3[Formatters: Alpaca/ShareGPT/ChatML]

    D --> D1[Full Fine-Tuning]
    D --> D2[LoRA / QLoRA via PEFT]
    D --> D3[Quantization: 4-bit NF4]

    E --> E1[SFT Trainer]
    E --> E2[DPO Trainer]

    E1 --> F[Trained Model]
    E2 --> F

    F --> G[Evaluation: lm-eval-harness]
    F --> H[Export]

    H --> H1[Merge LoRA Adapters]
    H --> H2[GGUF Quantization]
    H --> H3[HuggingFace Hub Upload]
```

## Quickstart

### Installation

```bash
# Clone the repository
git clone https://github.com/trinity652/LLM-fine-tuning-pipeline.git
cd LLM-fine-tuning-pipeline

# Install with uv (recommended)
uv venv && uv pip install -e ".[dev]"

# Or with pip
pip install -e ".[dev]"
```

### Fine-tune a model in 3 steps

```bash
# 1. Choose a recipe
cat configs/recipes/llama4-8b-qlora.yaml

# 2. Run training
python scripts/run_sft.py --config configs/recipes/llama4-8b-qlora.yaml

# 3. Test inference
python scripts/run_inference.py --model-path ./output/llama4-8b-qlora --prompt "Hello!"
```

### With Docker

```bash
# Training
docker compose up training

# Inference
docker compose up inference
```

## Supported Models

| Model | Full FT | LoRA | QLoRA | Tested |
|-------|---------|------|-------|--------|
| Llama 4 8B | Yes | Yes | Yes | Yes |
| Qwen 3.1 8B | Yes | Yes | Yes | Yes |
| Mistral 7B v0.3 | Yes | Yes | Yes | Yes |
| DeepSeek-V3.2 | Yes | Yes | Yes | - |
| Gemma 3 | Yes | Yes | Yes | - |
| Phi-3.5 | Yes | Yes | Yes | - |

## Configuration

Training is fully driven by YAML recipes. See [`configs/recipes/`](configs/recipes/) for examples.

```yaml
# configs/recipes/llama4-8b-qlora.yaml
model:
  name_or_path: meta-llama/Llama-4-Scout-8B
  peft_method: qlora
  lora:
    r: 16
    lora_alpha: 32

dataset:
  path: yahma/alpaca-cleaned
  format: alpaca

training:
  num_train_epochs: 3
  learning_rate: 2.0e-4
  per_device_train_batch_size: 4
```

Override any config value from the CLI:

```bash
python scripts/run_sft.py \
  --config configs/recipes/llama4-8b-qlora.yaml \
  -o training.learning_rate=1e-5 \
  -o training.num_train_epochs=5
```

## CLI Reference

| Script | Description |
|--------|-------------|
| `scripts/run_sft.py` | Supervised fine-tuning |
| `scripts/run_dpo.py` | DPO preference alignment |
| `scripts/run_eval.py` | Model evaluation with lm-eval-harness |
| `scripts/run_export.py` | Merge LoRA, quantize GGUF, upload to Hub |
| `scripts/run_inference.py` | Quick inference testing (HF or vLLM) |

## Project Structure

```
├── configs/
│   ├── accelerate_configs/    # DeepSpeed ZeRO-2/3, multi-GPU configs
│   ├── recipes/               # Per-model YAML training recipes
│   └── eval_configs/          # Evaluation benchmark configs
├── src/
│   ├── data/                  # Dataset loading, formatting, validation
│   ├── training/              # Training pipeline, callbacks, model setup
│   ├── evaluation/            # Eval harness wrapper
│   ├── export/                # Model merging, quantization, Hub upload
│   └── utils/                 # Logging, config parsing, GPU utils
├── scripts/                   # CLI entrypoints
├── tests/                     # Unit and integration tests
├── docker/                    # Dockerfiles for training and inference
└── docs/                      # Documentation
```

## Development

```bash
# Install dev dependencies
uv pip install -e ".[dev]"

# Run tests
pytest tests/ -v

# Lint
ruff check src/ scripts/ tests/

# Type check
mypy src/
```

## Contributing

Contributions are welcome! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## License

This project is licensed under the Apache License 2.0 — see the [LICENSE](LICENSE) file for details.
