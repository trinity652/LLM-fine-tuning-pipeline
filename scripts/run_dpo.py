#!/usr/bin/env python3
"""DPO (Direct Preference Optimization) alignment training entrypoint.

Usage:
    python scripts/run_dpo.py --config configs/recipes/llama4-8b-dpo.yaml
"""

from __future__ import annotations

import sys
from pathlib import Path

import typer
from rich.console import Console

from src.training.pipeline import TrainingPipeline
from src.utils.logging import get_logger, setup_logging

app = typer.Typer(help="LLM Fine-Tuning Pipeline — DPO Training")
console = Console()
logger = get_logger(__name__)


@app.command()
def main(
    config: Path = typer.Option(
        ...,
        "--config",
        "-c",
        help="Path to YAML DPO training recipe",
        exists=True,
    ),
    overrides: list[str] = typer.Option(
        [],
        "--override",
        "-o",
        help="Config overrides as key=value",
    ),
    log_level: str = typer.Option(
        "INFO",
        "--log-level",
        help="Logging level",
    ),
) -> None:
    """Run DPO preference alignment training."""
    setup_logging(level=log_level)

    console.print(f"\n[bold green]LLM Fine-Tuning Pipeline — DPO[/bold green]")
    console.print(f"Config: {config}\n")

    try:
        pipeline = TrainingPipeline(config_path=config, overrides=overrides)
        output_dir = pipeline.run()
        console.print(f"\n[bold green]DPO training complete![/bold green] Output: {output_dir}")
    except KeyboardInterrupt:
        console.print("\n[yellow]Training interrupted by user[/yellow]")
        sys.exit(1)
    except Exception as e:
        console.print(f"\n[bold red]DPO training failed:[/bold red] {e}")
        logger.exception("DPO training failed")
        sys.exit(1)


if __name__ == "__main__":
    app()
