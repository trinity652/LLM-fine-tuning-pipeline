"""Tests for DatasetLoader."""

from __future__ import annotations

import json
import pytest
from pathlib import Path

from datasets import Dataset, DatasetDict

from src.data.dataset_loader import DatasetLoader


@pytest.fixture
def json_dataset(tmp_path: Path) -> Path:
    """Create a temporary JSON dataset file."""
    data = [
        {"instruction": "Q1", "output": "A1"},
        {"instruction": "Q2", "output": "A2"},
        {"instruction": "Q3", "output": "A3"},
    ]
    path = tmp_path / "data.json"
    with open(path, "w") as f:
        json.dump(data, f)
    return path


@pytest.fixture
def jsonl_dataset(tmp_path: Path) -> Path:
    """Create a temporary JSONL dataset file."""
    data = [
        {"instruction": "Q1", "output": "A1"},
        {"instruction": "Q2", "output": "A2"},
    ]
    path = tmp_path / "data.jsonl"
    with open(path, "w") as f:
        for item in data:
            f.write(json.dumps(item) + "\n")
    return path


@pytest.fixture
def csv_dataset(tmp_path: Path) -> Path:
    """Create a temporary CSV dataset file."""
    path = tmp_path / "data.csv"
    with open(path, "w") as f:
        f.write("instruction,output\n")
        f.write("Q1,A1\n")
        f.write("Q2,A2\n")
    return path


class TestDatasetLoader:
    def test_load_json(self, json_dataset: Path) -> None:
        loader = DatasetLoader({"path": str(json_dataset), "source": "json"})
        dataset = loader.load()
        assert isinstance(dataset, Dataset)
        assert len(dataset) == 3

    def test_load_jsonl(self, jsonl_dataset: Path) -> None:
        loader = DatasetLoader({"path": str(jsonl_dataset), "source": "jsonl"})
        dataset = loader.load()
        assert isinstance(dataset, Dataset)
        assert len(dataset) == 2

    def test_load_csv(self, csv_dataset: Path) -> None:
        loader = DatasetLoader({"path": str(csv_dataset), "source": "csv"})
        dataset = loader.load()
        assert isinstance(dataset, Dataset)
        assert len(dataset) == 2

    def test_infer_source_json(self, json_dataset: Path) -> None:
        loader = DatasetLoader({"path": str(json_dataset)})
        assert loader.source == "json"

    def test_infer_source_jsonl(self, jsonl_dataset: Path) -> None:
        loader = DatasetLoader({"path": str(jsonl_dataset)})
        assert loader.source == "jsonl"

    def test_infer_source_csv(self, csv_dataset: Path) -> None:
        loader = DatasetLoader({"path": str(csv_dataset)})
        assert loader.source == "csv"

    def test_infer_source_huggingface(self) -> None:
        loader = DatasetLoader({"path": "some/dataset"})
        assert loader.source == "huggingface"

    def test_max_samples(self, json_dataset: Path) -> None:
        loader = DatasetLoader({
            "path": str(json_dataset),
            "source": "json",
            "max_samples": 2,
        })
        dataset = loader.load()
        assert len(dataset) == 2

    def test_train_test_split(self, json_dataset: Path) -> None:
        loader = DatasetLoader({
            "path": str(json_dataset),
            "source": "json",
            "test_size": 0.33,
        })
        dataset = loader.load()
        assert isinstance(dataset, DatasetDict)
        assert "train" in dataset
        assert "test" in dataset

    def test_select_columns(self, json_dataset: Path) -> None:
        loader = DatasetLoader({
            "path": str(json_dataset),
            "source": "json",
            "columns": ["instruction"],
        })
        dataset = loader.load()
        assert "instruction" in dataset.column_names
        assert "output" not in dataset.column_names

    def test_missing_file(self) -> None:
        loader = DatasetLoader({"path": "/nonexistent.json", "source": "json"})
        with pytest.raises(FileNotFoundError):
            loader.load()

    def test_json_wrapper_format(self, tmp_path: Path) -> None:
        """Test loading JSON with a wrapper object like {"data": [...]}."""
        data = {"data": [{"text": "hello"}, {"text": "world"}]}
        path = tmp_path / "wrapped.json"
        with open(path, "w") as f:
            json.dump(data, f)

        loader = DatasetLoader({"path": str(path), "source": "json"})
        dataset = loader.load()
        assert len(dataset) == 2
