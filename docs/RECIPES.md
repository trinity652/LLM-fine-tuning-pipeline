# Training Recipes

This guide walks through each included recipe and when to use it.

## Llama 4 8B QLoRA (`llama4-8b-qlora.yaml`)

**Use when:** You have a single consumer GPU (24GB+) and want to fine-tune Llama 4.

- **Method:** QLoRA (4-bit quantized LoRA)
- **VRAM:** ~18 GB
- **Dataset:** Alpaca-cleaned (instruction following)
- **Key settings:** rank=16, alpha=32, batch_size=4, gradient_accumulation=4

```bash
python scripts/run_sft.py --config configs/recipes/llama4-8b-qlora.yaml
```

## Qwen 3.1 8B LoRA (`qwen3-8b-lora.yaml`)

**Use when:** You have a 40GB+ GPU and want higher quality than QLoRA.

- **Method:** LoRA (16-bit)
- **VRAM:** ~30 GB
- **Dataset:** OpenOrca (50k samples)
- **Key settings:** rank=32, alpha=64, packing=true, Flash Attention 2

```bash
python scripts/run_sft.py --config configs/recipes/qwen3-8b-lora.yaml
```

## Mistral 7B Full Fine-Tuning (`mistral-7b-full-ft.yaml`)

**Use when:** You have a multi-GPU setup and want maximum quality.

- **Method:** Full fine-tuning with DeepSpeed ZeRO-3
- **VRAM:** 4x A100 80GB recommended
- **Dataset:** UltraChat 200k
- **Key settings:** lr=2e-5, ZeRO-3, packing=true

```bash
# Multi-GPU with accelerate
accelerate launch --config_file configs/accelerate_configs/multi_gpu.yaml \
  scripts/run_sft.py --config configs/recipes/mistral-7b-full-ft.yaml
```

## Creating Your Own Recipe

1. Copy an existing recipe as a starting point
2. Update `model.name_or_path` to your target model
3. Adjust `dataset.path` and `dataset.format`
4. Tune hyperparameters based on your GPU memory
5. Test with a small `dataset.max_samples` first

### Memory-Saving Tips

- Use QLoRA for 24GB GPUs
- Enable `gradient_checkpointing: true`
- Reduce `per_device_train_batch_size` and increase `gradient_accumulation_steps`
- Lower `max_seq_length` if your data allows it
- Use `packing: true` for datasets with short samples
