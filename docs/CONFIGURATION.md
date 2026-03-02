# Configuration Reference

All training runs are driven by YAML recipe files. This document covers every available configuration option.

## Recipe Structure

```yaml
run_name: my-experiment        # Experiment name
output_dir: ./output/my-exp    # Output directory

model:                         # Model configuration
  ...

dataset:                       # Dataset configuration
  ...

training:                      # Training hyperparameters
  ...

tracking:                      # Experiment tracking
  ...

logging:                       # Logging settings
  ...
```

## Model Configuration

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `name_or_path` | str | *required* | HuggingFace model ID or local path |
| `method` | str | `sft` | Training method: `sft` or `dpo` |
| `peft_method` | str | `none` | PEFT method: `none`, `lora`, `qlora` |
| `torch_dtype` | str | `bfloat16` | Model dtype: `bfloat16`, `float16`, `float32` |
| `attn_implementation` | str | `sdpa` | Attention: `flash_attention_2`, `sdpa`, `eager` |
| `trust_remote_code` | bool | `true` | Trust remote code from HuggingFace |
| `gradient_checkpointing` | bool | `false` | Enable gradient checkpointing |

### LoRA Configuration (under `model.lora`)

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `r` | int | `16` | LoRA rank |
| `lora_alpha` | int | `32` | LoRA scaling factor |
| `lora_dropout` | float | `0.05` | LoRA dropout |
| `target_modules` | list | auto-detected | Modules to apply LoRA to |
| `bias` | str | `none` | Bias training: `none`, `all`, `lora_only` |

## Dataset Configuration

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `path` | str | *required* | HF dataset ID or local file path |
| `source` | str | auto | Source type: `huggingface`, `json`, `jsonl`, `csv` |
| `split` | str | `train` | Dataset split |
| `format` | str | none | Format: `alpaca`, `sharegpt`, `chatml` |
| `text_field` | str | `text` | Text column for SFT |
| `max_samples` | int | null | Limit number of samples |
| `test_size` | float | `0.0` | Fraction for test split |
| `seed` | int | `42` | Random seed |

## Training Configuration

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `num_train_epochs` | int | `3` | Number of training epochs |
| `per_device_train_batch_size` | int | `4` | Batch size per GPU |
| `gradient_accumulation_steps` | int | `4` | Gradient accumulation steps |
| `learning_rate` | float | `2e-5` | Peak learning rate |
| `weight_decay` | float | `0.01` | Weight decay |
| `warmup_ratio` | float | `0.1` | Warmup ratio |
| `lr_scheduler_type` | str | `cosine` | LR scheduler |
| `max_seq_length` | int | `2048` | Maximum sequence length |
| `bf16` | bool | `true` | Use bfloat16 mixed precision |
| `optim` | str | `adamw_torch` | Optimizer |
| `packing` | bool | `false` | Pack multiple samples per sequence |
| `deepspeed` | str | null | Path to DeepSpeed config |

## CLI Overrides

Any config value can be overridden from the command line:

```bash
python scripts/run_sft.py \
  --config recipe.yaml \
  -o training.learning_rate=1e-5 \
  -o training.num_train_epochs=5 \
  -o model.lora.r=32
```
