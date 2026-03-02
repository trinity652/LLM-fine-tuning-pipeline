#!/usr/bin/env python3
"""Evaluation entrypoint using lm-evaluation-harness.

Usage:
    python scripts/run_eval.py --config configs/eval_configs/standard.yaml
    python scripts/run_eval.py --model-path ./output --tasks hellaswag,arc_easy
"""

from __future__ import annotations

import sys
from pathlib import Path

import typer
from rich.console import Console

from src.evaluation.evaluator import Evaluator
from src.utils.config import load_config
from src.utils.logging import get_logger, setup_logging

app = typer.Typer(help="LLM Fine-Tuning Pipeline — Evaluation")
console = Console()
logger = get_logger(__name__)


@app.command()
def main(
    config: Path | None = typer.Option(
        None,
        "--config",
        "-c",
        help="Path to YAML evaluation config",
    ),
    model_path: str | None = typer.Option(
        None,
        "--model-path",
        "-m",
        help="Path to the model to evaluate",
    ),
    tasks: str | None = typer.Option(
        None,
        "--tasks",
        "-t",
        help="Comma-separated list of evaluation tasks",
    ),
    num_fewshot: int = typer.Option(
        0,
        "--num-fewshot",
        "-n",
        help="Number of few-shot examples",
    ),
    output_dir: str = typer.Option(
        "./eval_results",
        "--output-dir",
        help="Directory to save evaluation results",
    ),
    limit: int | None = typer.Option(
        None,
        "--limit",
        help="Limit samples per task (for quick testing)",
    ),
    log_level: str = typer.Option(
        "INFO",
        "--log-level",
        help="Logging level",
    ),
) -> None:
    """Run model evaluation benchmarks."""
    setup_logging(level=log_level)

    console.print(f"\n[bold green]LLM Fine-Tuning Pipeline — Evaluation[/bold green]\n")

    # Build config from file or CLI args
    if config and config.exists():
        eval_config = load_config(config)
    else:
        if not model_path:
            console.print("[red]Either --config or --model-path is required[/red]")
            sys.exit(1)
        eval_config = {
            "model_path": model_path,
            "tasks": tasks.split(",") if tasks else ["hellaswag"],
            "num_fewshot": num_fewshot,
            "output_dir": output_dir,
            "limit": limit,
        }

    try:
        evaluator = Evaluator(eval_config)
        result = evaluator.run()
        console.print(f"\n[bold green]Evaluation complete![/bold green]")
        console.print(result.summary())
    except Exception as e:
        console.print(f"\n[bold red]Evaluation failed:[/bold red] {e}")
        logger.exception("Evaluation failed")
        sys.exit(1)


if __name__ == "__main__":
    app()
