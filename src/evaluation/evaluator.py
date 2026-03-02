"""Evaluation module wrapping lm-evaluation-harness and custom benchmarks."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.utils.config import load_config
from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class EvalResult:
    """Results from an evaluation run."""

    model_path: str
    tasks: list[str]
    results: dict[str, dict[str, float]] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> str:
        """Return a human-readable summary of evaluation results."""
        lines = [f"Evaluation Results for: {self.model_path}", "=" * 60]
        for task, metrics in self.results.items():
            lines.append(f"\n{task}:")
            for metric_name, value in metrics.items():
                lines.append(f"  {metric_name}: {value:.4f}")
        return "\n".join(lines)

    def save(self, output_path: str | Path) -> None:
        """Save results to a JSON file."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(
                {
                    "model_path": self.model_path,
                    "tasks": self.tasks,
                    "results": self.results,
                    "metadata": self.metadata,
                },
                f,
                indent=2,
            )
        logger.info(f"Results saved to {output_path}")


class Evaluator:
    """Run evaluations using lm-evaluation-harness or custom benchmarks.

    Args:
        config: Evaluation configuration dictionary with keys:
            - model_path: Path to the model to evaluate
            - tasks: List of evaluation tasks (e.g., 'hellaswag', 'arc_easy')
            - num_fewshot: Number of few-shot examples (default: 0)
            - batch_size: Evaluation batch size (default: 'auto')
            - device: Device to use (default: 'cuda')
            - output_dir: Directory to save results
            - limit: Optional sample limit per task (for quick testing)
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.model_path = config["model_path"]
        self.tasks = config.get("tasks", ["hellaswag"])
        self.num_fewshot = config.get("num_fewshot", 0)
        self.batch_size = config.get("batch_size", "auto")
        self.device = config.get("device", "cuda")
        self.output_dir = Path(config.get("output_dir", "./eval_results"))
        self.limit = config.get("limit")
        self.trust_remote_code = config.get("trust_remote_code", True)

    def run(self) -> EvalResult:
        """Run the evaluation and return results.

        Returns:
            EvalResult with per-task metrics.
        """
        logger.info(f"Evaluating model: {self.model_path}")
        logger.info(f"Tasks: {self.tasks}")
        logger.info(f"Few-shot: {self.num_fewshot}")

        try:
            return self._run_lm_eval()
        except ImportError:
            logger.error(
                "lm-eval not installed. Install with: pip install lm-eval"
            )
            raise

    def _run_lm_eval(self) -> EvalResult:
        """Run evaluation using lm-evaluation-harness."""
        import lm_eval

        results = lm_eval.simple_evaluate(
            model="hf",
            model_args=f"pretrained={self.model_path},trust_remote_code={self.trust_remote_code}",
            tasks=self.tasks,
            num_fewshot=self.num_fewshot,
            batch_size=self.batch_size,
            device=self.device,
            limit=self.limit,
        )

        eval_result = EvalResult(
            model_path=self.model_path,
            tasks=self.tasks,
            metadata={
                "num_fewshot": self.num_fewshot,
                "batch_size": self.batch_size,
            },
        )

        # Parse results
        if "results" in results:
            for task_name, task_results in results["results"].items():
                eval_result.results[task_name] = {
                    k: v
                    for k, v in task_results.items()
                    if isinstance(v, (int, float))
                }

        # Save results
        self.output_dir.mkdir(parents=True, exist_ok=True)
        eval_result.save(self.output_dir / "eval_results.json")

        logger.info(eval_result.summary())
        return eval_result

    @classmethod
    def from_config_file(cls, config_path: str | Path) -> "Evaluator":
        """Create an Evaluator from a YAML config file.

        Args:
            config_path: Path to evaluation config YAML.

        Returns:
            Configured Evaluator instance.
        """
        config = load_config(config_path)
        return cls(config)
