"""Model merging utilities for LoRA adapter merging."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.utils.logging import get_logger

logger = get_logger(__name__)


class ModelMerger:
    """Merge LoRA adapters back into the base model.

    Args:
        config: Merge configuration dictionary with keys:
            - base_model: Base model name or path
            - adapter_path: Path to the LoRA adapter
            - output_dir: Where to save the merged model
            - torch_dtype: Output dtype (default: 'bfloat16')
            - push_to_hub: Whether to push to HuggingFace Hub
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.base_model = config["base_model"]
        self.adapter_path = config["adapter_path"]
        self.output_dir = Path(config.get("output_dir", "./merged_model"))
        self.torch_dtype = config.get("torch_dtype", "bfloat16")
        self.push_to_hub = config.get("push_to_hub", False)
        self.hub_repo_id = config.get("hub_repo_id")

    def merge(self) -> Path:
        """Merge LoRA adapters and save the full model.

        Returns:
            Path to the merged model directory.
        """
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        torch_dtype = dtype_map.get(self.torch_dtype, torch.bfloat16)

        logger.info(f"Loading base model: {self.base_model}")
        base_model = AutoModelForCausalLM.from_pretrained(
            self.base_model,
            torch_dtype=torch_dtype,
            trust_remote_code=True,
        )

        logger.info(f"Loading adapter: {self.adapter_path}")
        model = PeftModel.from_pretrained(base_model, self.adapter_path)

        logger.info("Merging adapters into base model...")
        model = model.merge_and_unload()

        self.output_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(self.output_dir))

        tokenizer = AutoTokenizer.from_pretrained(
            self.base_model, trust_remote_code=True
        )
        tokenizer.save_pretrained(str(self.output_dir))

        logger.info(f"Merged model saved to: {self.output_dir}")

        if self.push_to_hub and self.hub_repo_id:
            logger.info(f"Pushing to Hub: {self.hub_repo_id}")
            model.push_to_hub(self.hub_repo_id)
            tokenizer.push_to_hub(self.hub_repo_id)

        return self.output_dir
