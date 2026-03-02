#!/usr/bin/env python3
"""Quick inference testing entrypoint.

Usage:
    python scripts/run_inference.py --model-path ./output --prompt "Hello, how are you?"
    python scripts/run_inference.py --model-path ./output --interactive
"""

from __future__ import annotations

import sys
from pathlib import Path

import typer
from rich.console import Console

from src.utils.logging import get_logger, setup_logging

app = typer.Typer(help="LLM Fine-Tuning Pipeline — Inference")
console = Console()
logger = get_logger(__name__)


@app.command()
def main(
    model_path: str = typer.Option(
        ...,
        "--model-path",
        "-m",
        help="Path to the model (local or HF Hub ID)",
    ),
    prompt: str | None = typer.Option(
        None,
        "--prompt",
        "-p",
        help="Input prompt for generation",
    ),
    interactive: bool = typer.Option(
        False,
        "--interactive",
        "-i",
        help="Run in interactive mode",
    ),
    max_new_tokens: int = typer.Option(
        256,
        "--max-new-tokens",
        help="Maximum tokens to generate",
    ),
    temperature: float = typer.Option(
        0.7,
        "--temperature",
        help="Sampling temperature",
    ),
    top_p: float = typer.Option(
        0.9,
        "--top-p",
        help="Top-p (nucleus) sampling",
    ),
    use_vllm: bool = typer.Option(
        False,
        "--vllm",
        help="Use vLLM for inference (faster)",
    ),
    log_level: str = typer.Option(
        "INFO",
        "--log-level",
        help="Logging level",
    ),
) -> None:
    """Run inference with a fine-tuned model."""
    setup_logging(level=log_level)

    console.print(f"\n[bold green]LLM Fine-Tuning Pipeline — Inference[/bold green]")
    console.print(f"Model: {model_path}\n")

    try:
        if use_vllm:
            _run_vllm_inference(model_path, prompt, interactive, max_new_tokens, temperature, top_p)
        else:
            _run_hf_inference(model_path, prompt, interactive, max_new_tokens, temperature, top_p)
    except KeyboardInterrupt:
        console.print("\n[yellow]Inference stopped[/yellow]")
    except Exception as e:
        console.print(f"\n[bold red]Inference failed:[/bold red] {e}")
        logger.exception("Inference failed")
        sys.exit(1)


def _run_hf_inference(
    model_path: str,
    prompt: str | None,
    interactive: bool,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> None:
    """Run inference using HuggingFace transformers."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    console.print("Loading model with HuggingFace transformers...")

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )

    def generate(text: str) -> str:
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=temperature > 0,
            )
        return tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    if interactive:
        console.print("[dim]Interactive mode — type 'quit' to exit[/dim]\n")
        while True:
            user_input = input(">>> ")
            if user_input.lower() in ("quit", "exit", "q"):
                break
            response = generate(user_input)
            console.print(f"\n[bold]{response}[/bold]\n")
    elif prompt:
        response = generate(prompt)
        console.print(f"\n[bold]Response:[/bold]\n{response}")
    else:
        console.print("[red]Provide --prompt or use --interactive mode[/red]")


def _run_vllm_inference(
    model_path: str,
    prompt: str | None,
    interactive: bool,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> None:
    """Run inference using vLLM (faster)."""
    from vllm import LLM, SamplingParams

    console.print("Loading model with vLLM...")

    llm = LLM(model=model_path, trust_remote_code=True)
    sampling_params = SamplingParams(
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_new_tokens,
    )

    def generate(text: str) -> str:
        outputs = llm.generate([text], sampling_params)
        return outputs[0].outputs[0].text

    if interactive:
        console.print("[dim]Interactive mode — type 'quit' to exit[/dim]\n")
        while True:
            user_input = input(">>> ")
            if user_input.lower() in ("quit", "exit", "q"):
                break
            response = generate(user_input)
            console.print(f"\n[bold]{response}[/bold]\n")
    elif prompt:
        response = generate(prompt)
        console.print(f"\n[bold]Response:[/bold]\n{response}")
    else:
        console.print("[red]Provide --prompt or use --interactive mode[/red]")


if __name__ == "__main__":
    app()
