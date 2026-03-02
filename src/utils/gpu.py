"""GPU detection and memory utilities."""

from __future__ import annotations

import os
from dataclasses import dataclass

from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class GPUInfo:
    """Information about a single GPU device."""

    index: int
    name: str
    total_memory_gb: float
    free_memory_gb: float
    used_memory_gb: float


def is_cuda_available() -> bool:
    """Check if CUDA is available."""
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return False


def get_gpu_count() -> int:
    """Return the number of available CUDA GPUs."""
    try:
        import torch

        return torch.cuda.device_count() if torch.cuda.is_available() else 0
    except ImportError:
        return 0


def get_gpu_info() -> list[GPUInfo]:
    """Get information about all available GPUs.

    Returns:
        List of GPUInfo dataclass instances.
    """
    gpus: list[GPUInfo] = []

    try:
        import torch

        if not torch.cuda.is_available():
            return gpus

        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            total = props.total_mem / (1024**3)
            reserved = torch.cuda.memory_reserved(i) / (1024**3)
            allocated = torch.cuda.memory_allocated(i) / (1024**3)
            free = total - reserved

            gpus.append(
                GPUInfo(
                    index=i,
                    name=props.name,
                    total_memory_gb=round(total, 2),
                    free_memory_gb=round(free, 2),
                    used_memory_gb=round(allocated, 2),
                )
            )
    except ImportError:
        logger.warning("PyTorch not installed — GPU info unavailable")

    return gpus


def check_gpu_memory(min_memory_gb: float = 16.0) -> bool:
    """Check that at least one GPU has enough free memory.

    Args:
        min_memory_gb: Minimum free memory required in GB.

    Returns:
        True if a GPU with sufficient memory exists.
    """
    gpus = get_gpu_info()
    if not gpus:
        logger.warning("No GPUs detected")
        return False

    for gpu in gpus:
        if gpu.free_memory_gb >= min_memory_gb:
            logger.info(
                f"GPU {gpu.index} ({gpu.name}) has {gpu.free_memory_gb:.1f} GB free"
            )
            return True

    logger.warning(
        f"No GPU with >= {min_memory_gb:.1f} GB free memory. "
        f"Available: {[f'{g.name}: {g.free_memory_gb:.1f}GB' for g in gpus]}"
    )
    return False


def select_device() -> str:
    """Select the best available device.

    Returns:
        Device string: 'cuda', 'mps', or 'cpu'.
    """
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def set_visible_gpus(gpu_ids: list[int] | str | None) -> None:
    """Set CUDA_VISIBLE_DEVICES environment variable.

    Args:
        gpu_ids: List of GPU indices or comma-separated string. None for all GPUs.
    """
    if gpu_ids is None:
        return
    if isinstance(gpu_ids, list):
        gpu_ids = ",".join(str(g) for g in gpu_ids)
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_ids
    logger.info(f"CUDA_VISIBLE_DEVICES set to: {gpu_ids}")
