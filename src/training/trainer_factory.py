"""Factory for creating the appropriate trainer based on config."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from datasets import Dataset, DatasetDict
from transformers import PreTrainedModel, PreTrainedTokenizerBase, TrainingArguments
from trl import SFTConfig, SFTTrainer, DPOConfig, DPOTrainer

from src.data.formatters import get_formatter
from src.training.callbacks import get_callbacks
from src.utils.logging import get_logger

logger = get_logger(__name__)


def create_trainer(
    config: dict[str, Any],
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    dataset: Dataset | DatasetDict,
) -> SFTTrainer | DPOTrainer:
    """Create the appropriate trainer based on configuration.

    Args:
        config: Full pipeline configuration.
        model: The model to train.
        tokenizer: The tokenizer.
        dataset: The training dataset.

    Returns:
        Configured trainer instance.
    """
    method = config.get("model", {}).get("method", "sft")

    if method == "dpo":
        return _create_dpo_trainer(config, model, tokenizer, dataset)
    return _create_sft_trainer(config, model, tokenizer, dataset)


def _create_sft_trainer(
    config: dict[str, Any],
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    dataset: Dataset | DatasetDict,
) -> SFTTrainer:
    """Create an SFT trainer."""
    training_cfg = config.get("training", {})
    data_cfg = config.get("dataset", {})

    # Split train/eval datasets
    if isinstance(dataset, DatasetDict):
        train_dataset = dataset["train"]
        eval_dataset = dataset.get("test")
    else:
        train_dataset = dataset
        eval_dataset = None

    # Build SFT config
    sft_config = SFTConfig(
        output_dir=config.get("output_dir", "./output"),
        num_train_epochs=training_cfg.get("num_train_epochs", 3),
        per_device_train_batch_size=training_cfg.get("per_device_train_batch_size", 4),
        per_device_eval_batch_size=training_cfg.get("per_device_eval_batch_size", 4),
        gradient_accumulation_steps=training_cfg.get("gradient_accumulation_steps", 4),
        learning_rate=float(training_cfg.get("learning_rate", 2e-5)),
        weight_decay=training_cfg.get("weight_decay", 0.01),
        warmup_ratio=training_cfg.get("warmup_ratio", 0.1),
        lr_scheduler_type=training_cfg.get("lr_scheduler_type", "cosine"),
        max_seq_length=training_cfg.get("max_seq_length", 2048),
        logging_steps=training_cfg.get("logging_steps", 10),
        save_steps=training_cfg.get("save_steps", 100),
        save_total_limit=training_cfg.get("save_total_limit", 3),
        eval_strategy=training_cfg.get("eval_strategy", "steps") if eval_dataset else "no",
        eval_steps=training_cfg.get("eval_steps", 100) if eval_dataset else None,
        bf16=training_cfg.get("bf16", True),
        fp16=training_cfg.get("fp16", False),
        gradient_checkpointing=training_cfg.get("gradient_checkpointing", False),
        optim=training_cfg.get("optim", "adamw_torch"),
        seed=training_cfg.get("seed", 42),
        report_to=_get_report_to(config),
        run_name=config.get("run_name"),
        dataloader_num_workers=training_cfg.get("dataloader_num_workers", 4),
        remove_unused_columns=training_cfg.get("remove_unused_columns", True),
        group_by_length=training_cfg.get("group_by_length", True),
        packing=training_cfg.get("packing", False),
        dataset_text_field=data_cfg.get("text_field", "text"),
    )

    # Build formatting function if specified
    formatting_func = None
    format_name = data_cfg.get("format")
    if format_name:
        formatter = get_formatter(format_name)
        formatting_func = formatter.format

    callbacks = get_callbacks(config)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        args=sft_config,
        formatting_func=formatting_func,
        callbacks=callbacks,
    )

    logger.info("SFT Trainer created successfully")
    return trainer


def _create_dpo_trainer(
    config: dict[str, Any],
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    dataset: Dataset | DatasetDict,
) -> DPOTrainer:
    """Create a DPO trainer for preference alignment."""
    training_cfg = config.get("training", {})
    dpo_cfg = config.get("dpo", {})

    if isinstance(dataset, DatasetDict):
        train_dataset = dataset["train"]
        eval_dataset = dataset.get("test")
    else:
        train_dataset = dataset
        eval_dataset = None

    dpo_config = DPOConfig(
        output_dir=config.get("output_dir", "./output"),
        num_train_epochs=training_cfg.get("num_train_epochs", 1),
        per_device_train_batch_size=training_cfg.get("per_device_train_batch_size", 2),
        per_device_eval_batch_size=training_cfg.get("per_device_eval_batch_size", 2),
        gradient_accumulation_steps=training_cfg.get("gradient_accumulation_steps", 8),
        learning_rate=float(training_cfg.get("learning_rate", 5e-7)),
        beta=dpo_cfg.get("beta", 0.1),
        max_length=training_cfg.get("max_seq_length", 1024),
        max_prompt_length=dpo_cfg.get("max_prompt_length", 512),
        loss_type=dpo_cfg.get("loss_type", "sigmoid"),
        logging_steps=training_cfg.get("logging_steps", 10),
        save_steps=training_cfg.get("save_steps", 100),
        bf16=training_cfg.get("bf16", True),
        gradient_checkpointing=training_cfg.get("gradient_checkpointing", True),
        optim=training_cfg.get("optim", "adamw_torch"),
        seed=training_cfg.get("seed", 42),
        report_to=_get_report_to(config),
    )

    callbacks = get_callbacks(config)

    trainer = DPOTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        args=dpo_config,
        callbacks=callbacks,
    )

    logger.info("DPO Trainer created successfully")
    return trainer


def _get_report_to(config: dict[str, Any]) -> list[str]:
    """Determine experiment tracking backends."""
    tracking = config.get("tracking", {})
    report_to: list[str] = []

    if tracking.get("wandb", {}).get("enabled", False):
        report_to.append("wandb")
    if tracking.get("mlflow", {}).get("enabled", False):
        report_to.append("mlflow")
    if tracking.get("tensorboard", {}).get("enabled", False):
        report_to.append("tensorboard")

    return report_to if report_to else ["none"]
