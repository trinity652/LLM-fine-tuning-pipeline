"""GGUF quantization for local deployment with llama.cpp/Ollama."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from src.utils.logging import get_logger

logger = get_logger(__name__)

# Supported GGUF quantization types ordered by size (smallest to largest)
QUANT_TYPES = [
    "q2_k", "q3_k_s", "q3_k_m", "q3_k_l",
    "q4_0", "q4_1", "q4_k_s", "q4_k_m",
    "q5_0", "q5_1", "q5_k_s", "q5_k_m",
    "q6_k", "q8_0", "f16", "f32",
]


class GGUFQuantizer:
    """Quantize models to GGUF format for llama.cpp / Ollama deployment.

    Requires ``llama.cpp`` to be installed and ``convert_hf_to_gguf.py`` and
    ``llama-quantize`` to be available.

    Args:
        config: Quantization configuration dictionary with keys:
            - model_path: Path to the HF model directory
            - output_dir: Directory for GGUF outputs
            - quant_types: List of quantization types (e.g., ['q4_k_m', 'q8_0'])
            - llama_cpp_path: Path to llama.cpp installation
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.model_path = Path(config["model_path"])
        self.output_dir = Path(config.get("output_dir", "./gguf_output"))
        self.quant_types = config.get("quant_types", ["q4_k_m"])
        self.llama_cpp_path = Path(config.get("llama_cpp_path", "./llama.cpp"))

    def quantize(self) -> list[Path]:
        """Convert and quantize the model to GGUF format.

        Returns:
            List of paths to quantized GGUF files.
        """
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Step 1: Convert HF model to GGUF F16
        f16_path = self._convert_to_gguf()

        # Step 2: Quantize to each requested type
        output_paths: list[Path] = []
        for quant_type in self.quant_types:
            if quant_type not in QUANT_TYPES:
                logger.warning(f"Unknown quantization type: {quant_type}, skipping")
                continue

            if quant_type in ("f16", "f32"):
                output_paths.append(f16_path)
                continue

            quant_path = self._quantize(f16_path, quant_type)
            output_paths.append(quant_path)

        return output_paths

    def _convert_to_gguf(self) -> Path:
        """Convert HuggingFace model to GGUF F16 format."""
        convert_script = self.llama_cpp_path / "convert_hf_to_gguf.py"
        output_path = self.output_dir / "model-f16.gguf"

        if output_path.exists():
            logger.info(f"F16 GGUF already exists: {output_path}")
            return output_path

        logger.info(f"Converting {self.model_path} to GGUF F16...")

        cmd = [
            "python",
            str(convert_script),
            str(self.model_path),
            "--outtype", "f16",
            "--outfile", str(output_path),
        ]

        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"GGUF conversion failed: {result.stderr}")

        logger.info(f"Converted to: {output_path}")
        return output_path

    def _quantize(self, input_path: Path, quant_type: str) -> Path:
        """Quantize a GGUF file to a specific quantization type."""
        output_path = self.output_dir / f"model-{quant_type}.gguf"

        if output_path.exists():
            logger.info(f"Quantized model already exists: {output_path}")
            return output_path

        logger.info(f"Quantizing to {quant_type}...")
        quantize_bin = self.llama_cpp_path / "llama-quantize"

        cmd = [str(quantize_bin), str(input_path), str(output_path), quant_type]

        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"Quantization failed: {result.stderr}")

        logger.info(f"Quantized to: {output_path}")
        return output_path
