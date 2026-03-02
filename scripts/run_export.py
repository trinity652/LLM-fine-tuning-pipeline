#!/usr/bin/env python3
"""Model export entrypoint — merge LoRA, quantize, and upload.

Usage:
    python scripts/run_export.py --config configs/recipes/llama4-8b-qlora.yaml --merge
    python scripts/run_export.py --model-path ./merged --quantize q4_k_m,q8_0
    python scripts/run_export.py --model-path ./merged --upload user/my-model
"""

from __future__ import annotations

import sys
from pathlib import Path

import typer
from rich.console import Console

from src.utils.config import load_config
from src.utils.logging import get_logger, setup_logging

app = typer.Typer(help="LLM Fine-Tuning Pipeline — Export & Quantization")
console = Console()
logger = get_logger(__name__)


@app.command()
def main(
    config: Path | None = typer.Option(
        None,
        "--config",
        "-c",
        help="Path to YAML config with export settings",
    ),
    model_path: str | None = typer.Option(
        None,
        "--model-path",
        "-m",
        help="Path to the trained model",
    ),
    merge: bool = typer.Option(
        False,
        "--merge",
        help="Merge LoRA adapters into base model",
    ),
    quantize: str | None = typer.Option(
        None,
        "--quantize",
        "-q",
        help="Comma-separated GGUF quantization types (e.g., q4_k_m,q8_0)",
    ),
    upload: str | None = typer.Option(
        None,
        "--upload",
        "-u",
        help="HuggingFace Hub repo ID to upload to",
    ),
    output_dir: str = typer.Option(
        "./export_output",
        "--output-dir",
        help="Output directory",
    ),
    log_level: str = typer.Option(
        "INFO",
        "--log-level",
        help="Logging level",
    ),
) -> None:
    """Export, merge, quantize, or upload a fine-tuned model."""
    setup_logging(level=log_level)

    console.print(f"\n[bold green]LLM Fine-Tuning Pipeline — Export[/bold green]\n")

    # Load config if provided
    export_config = load_config(config) if config and config.exists() else {}

    try:
        final_model_path = model_path or export_config.get("output_dir", "./output")

        # Step 1: Merge LoRA adapters
        if merge:
            from src.export.merger import ModelMerger

            merge_config = export_config.get("merge", {})
            merge_config.setdefault("base_model", export_config.get("model", {}).get("name_or_path", ""))
            merge_config.setdefault("adapter_path", final_model_path)
            merge_config.setdefault("output_dir", f"{output_dir}/merged")

            merger = ModelMerger(merge_config)
            final_model_path = str(merger.merge())
            console.print(f"[green]Merged model saved to: {final_model_path}[/green]")

        # Step 2: Quantize to GGUF
        if quantize:
            from src.export.quantizer import GGUFQuantizer

            quant_config = {
                "model_path": final_model_path,
                "output_dir": f"{output_dir}/gguf",
                "quant_types": quantize.split(","),
                "llama_cpp_path": export_config.get("llama_cpp_path", "./llama.cpp"),
            }

            quantizer = GGUFQuantizer(quant_config)
            gguf_paths = quantizer.quantize()
            for p in gguf_paths:
                console.print(f"[green]GGUF: {p}[/green]")

        # Step 3: Upload to Hub
        if upload:
            from src.export.hub_upload import HubUploader

            upload_config = {
                "model_path": final_model_path,
                "repo_id": upload,
                "base_model": export_config.get("model", {}).get("name_or_path", ""),
                "tags": ["fine-tuned", "llm-finetuning-pipeline"],
            }

            uploader = HubUploader(upload_config)
            url = uploader.upload()
            console.print(f"[green]Uploaded to: {url}[/green]")

        console.print(f"\n[bold green]Export complete![/bold green]")

    except Exception as e:
        console.print(f"\n[bold red]Export failed:[/bold red] {e}")
        logger.exception("Export failed")
        sys.exit(1)


if __name__ == "__main__":
    app()
