"""Custom training callbacks for logging, checkpointing, and tracking."""

from __future__ import annotations

import os
import time
from typing import Any

from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments

from src.utils.logging import get_logger

logger = get_logger(__name__)


class LoggingCallback(TrainerCallback):
    """Enhanced logging callback with training metrics and ETA."""

    def __init__(self) -> None:
        self.start_time: float | None = None

    def on_train_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        self.start_time = time.time()
        logger.info("Training started")

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if logs is None:
            return

        step = state.global_step
        max_steps = state.max_steps

        metrics = []
        if "loss" in logs:
            metrics.append(f"loss={logs['loss']:.4f}")
        if "learning_rate" in logs:
            metrics.append(f"lr={logs['learning_rate']:.2e}")
        if "grad_norm" in logs:
            metrics.append(f"grad_norm={logs['grad_norm']:.4f}")
        if "eval_loss" in logs:
            metrics.append(f"eval_loss={logs['eval_loss']:.4f}")

        progress = f"[{step}/{max_steps}]" if max_steps > 0 else f"[step {step}]"

        # ETA calculation
        eta_str = ""
        if self.start_time and step > 0 and max_steps > 0:
            elapsed = time.time() - self.start_time
            remaining = (elapsed / step) * (max_steps - step)
            eta_str = f" | ETA: {_format_time(remaining)}"

        logger.info(f"{progress} {', '.join(metrics)}{eta_str}")

    def on_train_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        if self.start_time:
            elapsed = time.time() - self.start_time
            logger.info(f"Training finished in {_format_time(elapsed)}")


class CheckpointCallback(TrainerCallback):
    """Callback for managing checkpoints and saving best model."""

    def __init__(self, save_best: bool = True, metric: str = "eval_loss") -> None:
        self.save_best = save_best
        self.metric = metric
        self.best_value: float | None = None

    def on_evaluate(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        metrics: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if not self.save_best or metrics is None:
            return

        current_value = metrics.get(self.metric)
        if current_value is None:
            return

        is_better = self.best_value is None or current_value < self.best_value
        if is_better:
            self.best_value = current_value
            logger.info(
                f"New best {self.metric}: {current_value:.4f} at step {state.global_step}"
            )
            control.should_save = True


class WandbSetupCallback(TrainerCallback):
    """Callback to configure Weights & Biases tracking."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.wandb_config = config.get("tracking", {}).get("wandb", {})

    def on_train_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        if not self.wandb_config.get("enabled", False):
            return

        try:
            import wandb

            if not wandb.run:
                wandb.init(
                    project=self.wandb_config.get("project", "llm-finetuning"),
                    name=self.wandb_config.get("run_name"),
                    tags=self.wandb_config.get("tags", []),
                    config=self.wandb_config.get("log_config", {}),
                )
                logger.info(f"W&B initialized: {wandb.run.url}")
        except ImportError:
            logger.warning("wandb not installed — skipping W&B tracking")


def get_callbacks(config: dict[str, Any]) -> list[TrainerCallback]:
    """Build the list of training callbacks from config.

    Args:
        config: Full pipeline configuration.

    Returns:
        List of TrainerCallback instances.
    """
    callbacks: list[TrainerCallback] = [LoggingCallback()]

    # Checkpoint callback
    eval_cfg = config.get("training", {})
    if eval_cfg.get("save_best_model", True):
        callbacks.append(
            CheckpointCallback(
                save_best=True,
                metric=eval_cfg.get("metric_for_best_model", "eval_loss"),
            )
        )

    # W&B callback
    tracking = config.get("tracking", {})
    if tracking.get("wandb", {}).get("enabled", False):
        callbacks.append(WandbSetupCallback(config))

    return callbacks


def _format_time(seconds: float) -> str:
    """Format seconds into human-readable time string."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    if hours > 0:
        return f"{hours}h {minutes}m {secs}s"
    if minutes > 0:
        return f"{minutes}m {secs}s"
    return f"{secs}s"
