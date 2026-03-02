"""Tests for the Evaluator class."""

from __future__ import annotations

import json
import pytest
from pathlib import Path

from src.evaluation.evaluator import EvalResult


class TestEvalResult:
    def test_summary(self) -> None:
        result = EvalResult(
            model_path="./test-model",
            tasks=["hellaswag"],
            results={"hellaswag": {"acc": 0.75, "acc_norm": 0.78}},
        )
        summary = result.summary()
        assert "test-model" in summary
        assert "hellaswag" in summary
        assert "0.7500" in summary

    def test_save(self, tmp_path: Path) -> None:
        result = EvalResult(
            model_path="./test-model",
            tasks=["hellaswag"],
            results={"hellaswag": {"acc": 0.75}},
        )
        output_path = tmp_path / "results.json"
        result.save(output_path)

        assert output_path.exists()
        with open(output_path) as f:
            data = json.load(f)
        assert data["model_path"] == "./test-model"
        assert data["results"]["hellaswag"]["acc"] == 0.75
