"""Main training pipeline orchestrator."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.data.dataset_loader import DatasetLoader
from src.data.formatters import get_formatter
from src.data.validation import DatasetValidator
from src.training.model_setup import setup_model_and_tokenizer
from src.training.trainer_factory import create_trainer
from src.utils.config import load_config, merge_cli_overrides
from src.utils.gpu import get_gpu_info, select_device
from src.utils.logging import get_logger, setup_logging

logger = get_logger(__name__)


class TrainingPipeline:
    """End-to-end training pipeline driven by YAML configuration.

    Loads config, prepares data, sets up model + tokenizer + trainer,
    and runs the training loop.

    Args:
        config_path: Path to a YAML training recipe.
        overrides: Optional CLI overrides as ``key=value`` strings.
    """

    def __init__(
        self,
        config_path: str | Path,
        overrides: list[str] | None = None,
    ) -> None:
        self.config = load_config(config_path)
        if overrides:
            self.config = merge_cli_overrides(self.config, overrides)

        log_cfg = self.config.get("logging", {})
        setup_logging(
            level=log_cfg.get("level", "INFO"),
            log_file=log_cfg.get("log_file"),
        )

        self.device = select_device()
        self.output_dir = Path(self.config.get("output_dir", "./output"))
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def run(self) -> Path:
        """Execute the full training pipeline.

        Returns:
            Path to the output directory with the trained model.
        """
        self._print_summary()
        dataset = self._prepare_data()
        model, tokenizer = self._setup_model()
        trainer = self._create_trainer(model, tokenizer, dataset)
        self._train(trainer)
        self._save(trainer)
        return self.output_dir

    def _print_summary(self) -> None:
        """Print training configuration summary."""
        model_cfg = self.config.get("model", {})
        training_cfg = self.config.get("training", {})
        data_cfg = self.config.get("dataset", {})

        logger.info("=" * 60)
        logger.info("LLM Fine-Tuning Pipeline")
        logger.info("=" * 60)
        logger.info(f"Model: {model_cfg.get('name_or_path', 'N/A')}")
        logger.info(f"Method: {model_cfg.get('method', 'sft')}")
        logger.info(f"PEFT: {model_cfg.get('peft_method', 'none')}")
        logger.info(f"Dataset: {data_cfg.get('path', 'N/A')}")
        logger.info(f"Epochs: {training_cfg.get('num_train_epochs', 3)}")
        logger.info(f"Batch size: {training_cfg.get('per_device_train_batch_size', 4)}")
        logger.info(f"Learning rate: {training_cfg.get('learning_rate', 2e-5)}")
        logger.info(f"Output: {self.output_dir}")
        logger.info(f"Device: {self.device}")

        gpus = get_gpu_info()
        if gpus:
            for gpu in gpus:
                logger.info(
                    f"GPU {gpu.index}: {gpu.name} "
                    f"({gpu.total_memory_gb:.1f} GB total, {gpu.free_memory_gb:.1f} GB free)"
                )
        else:
            logger.warning("No GPUs detected — training will use CPU")

        logger.info("=" * 60)

    def _prepare_data(self) -> dict[str, Any]:
        """Load, format, validate, and tokenize the dataset."""
        data_cfg = self.config.get("dataset", {})

        loader = DatasetLoader(data_cfg)
        dataset = loader.load()

        # Validate
        validation_cfg = data_cfg.get("validation", {})
        if validation_cfg.get("enabled", True):
            validator = DatasetValidator(
                required_fields=validation_cfg.get("required_fields", []),
                max_token_length=validation_cfg.get(
                    "max_token_length",
                    self.config.get("training", {}).get("max_seq_length", 2048),
                ),
            )
            from datasets import DatasetDict

            ds = dataset["train"] if isinstance(dataset, DatasetDict) else dataset
            report = validator.validate(ds)
            if not report.is_valid:
                logger.warning("Dataset validation found issues — review warnings above")

        return dataset

    def _setup_model(self) -> tuple[Any, Any]:
        """Set up the model and tokenizer from config."""
        model_cfg = self.config.get("model", {})
        return setup_model_and_tokenizer(model_cfg)

    def _create_trainer(
        self, model: Any, tokenizer: Any, dataset: Any
    ) -> Any:
        """Create the appropriate trainer."""
        return create_trainer(
            config=self.config,
            model=model,
            tokenizer=tokenizer,
            dataset=dataset,
        )

    def _train(self, trainer: Any) -> None:
        """Run the training loop."""
        logger.info("Starting training...")
        training_cfg = self.config.get("training", {})

        resume_from = training_cfg.get("resume_from_checkpoint")
        trainer.train(resume_from_checkpoint=resume_from)

        logger.info("Training complete!")

    def _save(self, trainer: Any) -> None:
        """Save the final model and tokenizer."""
        logger.info(f"Saving model to {self.output_dir}")
        trainer.save_model(str(self.output_dir))

        if hasattr(trainer, "tokenizer"):
            trainer.tokenizer.save_pretrained(str(self.output_dir))

        logger.info("Model saved successfully")
