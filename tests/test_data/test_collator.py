"""Tests for DynamicPaddingCollator."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
import torch

from src.data.collator import DynamicPaddingCollator


@pytest.fixture
def mock_tokenizer() -> MagicMock:
    tokenizer = MagicMock()
    tokenizer.pad_token_id = 0
    return tokenizer


@pytest.fixture
def collator(mock_tokenizer: MagicMock) -> DynamicPaddingCollator:
    return DynamicPaddingCollator(
        tokenizer=mock_tokenizer,
        max_seq_length=128,
        padding_side="right",
    )


class TestDynamicPaddingCollator:
    def test_basic_padding(self, collator: DynamicPaddingCollator) -> None:
        features = [
            {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1]},
            {"input_ids": [4, 5], "attention_mask": [1, 1]},
        ]
        batch = collator(features)
        assert batch["input_ids"].shape == (2, 3)
        assert batch["attention_mask"].shape == (2, 3)
        # Second sample should be padded
        assert batch["input_ids"][1, 2].item() == 0
        assert batch["attention_mask"][1, 2].item() == 0

    def test_with_labels(self, collator: DynamicPaddingCollator) -> None:
        features = [
            {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1], "labels": [1, 2, 3]},
            {"input_ids": [4, 5], "attention_mask": [1, 1], "labels": [4, 5]},
        ]
        batch = collator(features)
        assert "labels" in batch
        assert batch["labels"].shape == (2, 3)
        # Label padding should use -100
        assert batch["labels"][1, 2].item() == -100

    def test_left_padding(self, mock_tokenizer: MagicMock) -> None:
        collator = DynamicPaddingCollator(
            tokenizer=mock_tokenizer,
            max_seq_length=128,
            padding_side="left",
        )
        features = [
            {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1]},
            {"input_ids": [4, 5], "attention_mask": [1, 1]},
        ]
        batch = collator(features)
        # Padding should be on the left
        assert batch["input_ids"][1, 0].item() == 0
        assert batch["attention_mask"][1, 0].item() == 0

    def test_truncation(self, mock_tokenizer: MagicMock) -> None:
        collator = DynamicPaddingCollator(
            tokenizer=mock_tokenizer,
            max_seq_length=3,
        )
        features = [
            {"input_ids": [1, 2, 3, 4, 5], "attention_mask": [1, 1, 1, 1, 1]},
        ]
        batch = collator(features)
        assert batch["input_ids"].shape == (1, 3)

    def test_output_tensors(self, collator: DynamicPaddingCollator) -> None:
        features = [{"input_ids": [1, 2], "attention_mask": [1, 1]}]
        batch = collator(features)
        assert isinstance(batch["input_ids"], torch.Tensor)
        assert batch["input_ids"].dtype == torch.long
