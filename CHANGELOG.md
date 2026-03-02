# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-03-02

### Added
- Initial release of LLM Fine-Tuning Pipeline
- SFT (Supervised Fine-Tuning) training with TRL
- DPO (Direct Preference Optimization) training
- LoRA and QLoRA fine-tuning via PEFT
- Full fine-tuning with DeepSpeed ZeRO-2/3
- Dataset loading from HuggingFace Hub, JSON, JSONL, CSV
- Alpaca, ShareGPT, and ChatML format converters
- Dataset validation with duplicate detection and field checks
- Dynamic padding data collator
- LM Evaluation Harness integration
- Model export: LoRA merging, GGUF quantization, Hub upload
- YAML-based training recipes for Llama 4, Qwen 3.1, Mistral
- CLI entrypoints for training, evaluation, export, and inference
- Docker support for training and inference
- GitHub Actions CI/CD pipeline
- Comprehensive test suite
