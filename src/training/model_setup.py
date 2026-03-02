"""Model and tokenizer setup with PEFT (LoRA/QLoRA) support."""

from __future__ import annotations

from typing import Any

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from src.utils.logging import get_logger

logger = get_logger(__name__)

# Registry of known model architectures and their LoRA target modules
LORA_TARGET_MODULES: dict[str, list[str]] = {
    "llama": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "mistral": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "qwen2": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "gemma": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "deepseek": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "phi": ["q_proj", "k_proj", "v_proj", "dense", "fc1", "fc2"],
}


def setup_model_and_tokenizer(
    model_config: dict[str, Any],
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Set up model and tokenizer based on configuration.

    Supports full fine-tuning, LoRA, and QLoRA (4-bit quantized LoRA).

    Args:
        model_config: Model configuration dictionary with keys:
            - name_or_path: HF model ID or local path
            - peft_method: 'none', 'lora', or 'qlora'
            - torch_dtype: 'bfloat16', 'float16', or 'float32'
            - attn_implementation: 'flash_attention_2', 'sdpa', or 'eager'
            - lora: LoRA-specific config (rank, alpha, dropout, target_modules)
            - trust_remote_code: Whether to trust remote code

    Returns:
        Tuple of (model, tokenizer).
    """
    model_name = model_config["name_or_path"]
    peft_method = model_config.get("peft_method", "none")
    torch_dtype = _parse_dtype(model_config.get("torch_dtype", "bfloat16"))
    trust_remote_code = model_config.get("trust_remote_code", True)
    attn_impl = model_config.get("attn_implementation", "sdpa")

    logger.info(f"Loading model: {model_name}")
    logger.info(f"PEFT method: {peft_method}")
    logger.info(f"dtype: {torch_dtype}")

    # Set up tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=trust_remote_code,
        padding_side="right",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Build model kwargs
    model_kwargs: dict[str, Any] = {
        "pretrained_model_name_or_path": model_name,
        "torch_dtype": torch_dtype,
        "trust_remote_code": trust_remote_code,
        "attn_implementation": attn_impl,
    }

    # QLoRA: 4-bit quantization
    if peft_method == "qlora":
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch_dtype,
            bnb_4bit_use_double_quant=True,
        )
        logger.info("QLoRA: 4-bit NF4 quantization enabled")
    elif model_config.get("load_in_8bit", False):
        model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)

    # Load model
    model = AutoModelForCausalLM.from_pretrained(**model_kwargs)

    # Apply LoRA/QLoRA adapters
    if peft_method in ("lora", "qlora"):
        model = _apply_lora(model, model_config)

    # Enable gradient checkpointing if requested
    if model_config.get("gradient_checkpointing", False):
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        logger.info("Gradient checkpointing enabled")

    trainable_params, total_params = _count_parameters(model)
    logger.info(
        f"Parameters: {trainable_params:,} trainable / {total_params:,} total "
        f"({trainable_params / total_params * 100:.2f}%)"
    )

    return model, tokenizer


def _apply_lora(
    model: PreTrainedModel, model_config: dict[str, Any]
) -> PreTrainedModel:
    """Apply LoRA adapters to the model.

    Args:
        model: The base model.
        model_config: Configuration with 'lora' sub-config.

    Returns:
        Model with LoRA adapters applied.
    """
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training

    lora_cfg = model_config.get("lora", {})

    # Prepare for quantized training if QLoRA
    if model_config.get("peft_method") == "qlora":
        model = prepare_model_for_kbit_training(model)

    # Determine target modules
    target_modules = lora_cfg.get("target_modules")
    if target_modules is None:
        target_modules = _infer_target_modules(model)

    config = LoraConfig(
        r=lora_cfg.get("r", 16),
        lora_alpha=lora_cfg.get("lora_alpha", 32),
        lora_dropout=lora_cfg.get("lora_dropout", 0.05),
        target_modules=target_modules,
        bias=lora_cfg.get("bias", "none"),
        task_type=TaskType.CAUSAL_LM,
        modules_to_save=lora_cfg.get("modules_to_save"),
    )

    model = get_peft_model(model, config)
    logger.info(
        f"LoRA applied: r={config.r}, alpha={config.lora_alpha}, "
        f"targets={config.target_modules}"
    )

    return model


def _infer_target_modules(model: PreTrainedModel) -> list[str]:
    """Infer LoRA target modules from the model architecture."""
    model_type = getattr(model.config, "model_type", "").lower()
    if model_type in LORA_TARGET_MODULES:
        return LORA_TARGET_MODULES[model_type]
    # Default fallback: attention projection layers
    logger.warning(
        f"Unknown model type '{model_type}' — using default LoRA target modules"
    )
    return ["q_proj", "v_proj"]


def _parse_dtype(dtype_str: str) -> torch.dtype:
    """Parse a string dtype to a torch dtype."""
    dtypes = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    return dtypes.get(dtype_str, torch.bfloat16)


def _count_parameters(model: PreTrainedModel) -> tuple[int, int]:
    """Count trainable and total parameters."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total
