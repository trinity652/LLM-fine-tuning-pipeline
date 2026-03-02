#!/usr/bin/env python3
"""Main SFT (Supervised Fine-Tuning) training entrypoint.

Usage:
    python scripts/run_sft.py --config configs/recipes/llama4-8b-qlora.yaml
    python scripts/run_sft.py --config configs/recipes/llama4-8b-qlora.yaml --learning_rate 1e-5
"""

from __future__ import annotations

import sys
from pathlib import Path

import typer
from rich.console import Console

from src.training.pipeline import TrainingPipeline
from src.utils.logging import get_logger, setup_logging

app = typer.Typer(help="LLM Fine-Tuning Pipeline — SFT Training")
console = Console()
logger = get_logger(__name__)


@app.command()
def main(
    config: Path = typer.Option(
        ...,
        "--config",
        "-c",
        help="Path to YAML training recipe",
        exists=True,
    ),
    overrides: list[str] = typer.Option(
        [],
        "--override",
        "-o",
        help="Config overrides as key=value (e.g., -o training.learning_rate=1e-5)",
    ),
    log_level: str = typer.Option(
        "INFO",
        "--log-level",
        help="Logging level",
    ),
) -> None:
    """Run supervised fine-tuning with the specified configuration."""
    setup_logging(level=log_level)

    console.print(f"\n[bold green]LLM Fine-Tuning Pipeline — SFT[/bold green]")
    console.print(f"Config: {config}")
    if overrides:
        console.print(f"Overrides: {overrides}")
    console.print()

    try:
        pipeline = TrainingPipeline(config_path=config, overrides=overrides)
        output_dir = pipeline.run()
        console.print(f"\n[bold green]Training complete![/bold green] Output: {output_dir}")
    except KeyboardInterrupt:
        console.print("\n[yellow]Training interrupted by user[/yellow]")
        sys.exit(1)
    except Exception as e:
        console.print(f"\n[bold red]Training failed:[/bold red] {e}")
        logger.exception("Training failed")
        sys.exit(1)


if __name__ == "__main__":
    app()
