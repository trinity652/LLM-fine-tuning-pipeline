"""Tests for dataset validation."""

from __future__ import annotations

import pytest
from datasets import Dataset

from src.data.validation import DatasetValidator, ValidationReport


@pytest.fixture
def sample_dataset() -> Dataset:
    """Create a small test dataset."""
    return Dataset.from_dict({
        "instruction": ["Q1", "Q2", "Q3", "Q4", "Q5"],
        "output": ["A1", "A2", "A3", "A4", "A5"],
    })


@pytest.fixture
def dataset_with_issues() -> Dataset:
    """Create a dataset with validation issues."""
    return Dataset.from_dict({
        "instruction": ["Q1", "", "Q3", "", "Q5"],
        "output": ["A1", "A2", "", "A4", "A5"],
    })


@pytest.fixture
def dataset_with_duplicates() -> Dataset:
    """Create a dataset with duplicates."""
    return Dataset.from_dict({
        "instruction": ["Q1", "Q2", "Q1", "Q4", "Q1"],
        "output": ["A1", "A2", "A1", "A4", "A1"],
    })


class TestDatasetValidator:
    def test_valid_dataset(self, sample_dataset: Dataset) -> None:
        validator = DatasetValidator(required_fields=["instruction", "output"])
        report = validator.validate(sample_dataset)
        assert report.is_valid
        assert report.total_samples == 5
        assert report.duplicate_count == 0

    def test_empty_fields_detected(self, dataset_with_issues: Dataset) -> None:
        validator = DatasetValidator(required_fields=["instruction", "output"])
        report = validator.validate(dataset_with_issues)
        assert "instruction" in report.empty_fields
        assert report.empty_fields["instruction"] == 2
        assert "output" in report.empty_fields
        assert report.empty_fields["output"] == 1

    def test_duplicates_detected(self, dataset_with_duplicates: Dataset) -> None:
        validator = DatasetValidator(check_duplicates=True)
        report = validator.validate(dataset_with_duplicates)
        assert report.duplicate_count == 2

    def test_no_duplicate_check(self, dataset_with_duplicates: Dataset) -> None:
        validator = DatasetValidator(check_duplicates=False)
        report = validator.validate(dataset_with_duplicates)
        assert report.duplicate_count == 0

    def test_token_length_stats(self, sample_dataset: Dataset) -> None:
        validator = DatasetValidator()
        report = validator.validate(sample_dataset)
        assert "min" in report.token_length_stats
        assert "max" in report.token_length_stats
        assert "mean" in report.token_length_stats


class TestValidationReport:
    def test_summary(self) -> None:
        report = ValidationReport(
            total_samples=100,
            duplicate_count=5,
            warnings=["test warning"],
            is_valid=True,
        )
        summary = report.summary()
        assert "100 samples" in summary
        assert "5" in summary
        assert "test warning" in summary
        assert "Valid: True" in summary
