"""HuggingFace Hub upload with automatic model card generation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.utils.logging import get_logger

logger = get_logger(__name__)


class HubUploader:
    """Upload models to HuggingFace Hub with model card generation.

    Args:
        config: Upload configuration with keys:
            - model_path: Local path to the model
            - repo_id: HuggingFace Hub repo ID (e.g., 'user/model-name')
            - private: Whether the repo should be private
            - base_model: Name of the base model used for fine-tuning
            - license: Model license (e.g., 'apache-2.0')
            - tags: List of model tags
            - training_info: Dict with training details for model card
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.model_path = Path(config["model_path"])
        self.repo_id = config["repo_id"]
        self.private = config.get("private", False)
        self.base_model = config.get("base_model", "")
        self.license = config.get("license", "apache-2.0")
        self.tags = config.get("tags", [])
        self.training_info = config.get("training_info", {})

    def upload(self) -> str:
        """Upload the model to HuggingFace Hub.

        Returns:
            URL of the uploaded model.
        """
        from huggingface_hub import HfApi

        api = HfApi()

        # Create repo if needed
        api.create_repo(
            repo_id=self.repo_id,
            exist_ok=True,
            private=self.private,
        )

        # Generate and write model card
        model_card = self._generate_model_card()
        card_path = self.model_path / "README.md"
        with open(card_path, "w") as f:
            f.write(model_card)

        # Upload all files
        logger.info(f"Uploading model to: {self.repo_id}")
        api.upload_folder(
            folder_path=str(self.model_path),
            repo_id=self.repo_id,
        )

        url = f"https://huggingface.co/{self.repo_id}"
        logger.info(f"Model uploaded successfully: {url}")
        return url

    def _generate_model_card(self) -> str:
        """Generate a model card (README.md) for the uploaded model."""
        tags_yaml = "\n".join(f"- {tag}" for tag in self.tags)

        card = f"""---
language:
- en
license: {self.license}
base_model: {self.base_model}
tags:
- fine-tuned
{tags_yaml}
library_name: transformers
pipeline_tag: text-generation
---

# {self.repo_id.split('/')[-1]}

Fine-tuned from [{self.base_model}](https://huggingface.co/{self.base_model}) using the LLM Fine-Tuning Pipeline.

## Training Details

| Parameter | Value |
|-----------|-------|
| Base Model | {self.base_model} |
| Method | {self.training_info.get('method', 'SFT')} |
| PEFT | {self.training_info.get('peft_method', 'N/A')} |
| Epochs | {self.training_info.get('epochs', 'N/A')} |
| Learning Rate | {self.training_info.get('learning_rate', 'N/A')} |
| Batch Size | {self.training_info.get('batch_size', 'N/A')} |

## Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("{self.repo_id}")
tokenizer = AutoTokenizer.from_pretrained("{self.repo_id}")

inputs = tokenizer("Hello, how are you?", return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=100)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

## Framework

Trained with [LLM Fine-Tuning Pipeline](https://github.com/trinity652/LLM-fine-tuning-pipeline).
"""
        return card
