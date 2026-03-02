"""Tests for GPU utilities."""

from __future__ import annotations

import os
import pytest

from src.utils.gpu import (
    GPUInfo,
    get_gpu_count,
    is_cuda_available,
    select_device,
    set_visible_gpus,
)


class TestGPUUtils:
    def test_is_cuda_available_returns_bool(self) -> None:
        result = is_cuda_available()
        assert isinstance(result, bool)

    def test_get_gpu_count_returns_int(self) -> None:
        result = get_gpu_count()
        assert isinstance(result, int)
        assert result >= 0

    def test_select_device_returns_string(self) -> None:
        device = select_device()
        assert device in ("cuda", "mps", "cpu")

    def test_set_visible_gpus_with_list(self) -> None:
        set_visible_gpus([0, 1])
        assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0,1"

    def test_set_visible_gpus_with_string(self) -> None:
        set_visible_gpus("0,2")
        assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0,2"

    def test_set_visible_gpus_none(self) -> None:
        original = os.environ.get("CUDA_VISIBLE_DEVICES")
        set_visible_gpus(None)
        # Should not change the environment variable
        assert os.environ.get("CUDA_VISIBLE_DEVICES") == original


class TestGPUInfo:
    def test_dataclass_creation(self) -> None:
        info = GPUInfo(
            index=0,
            name="NVIDIA A100",
            total_memory_gb=80.0,
            free_memory_gb=70.0,
            used_memory_gb=10.0,
        )
        assert info.index == 0
        assert info.name == "NVIDIA A100"
        assert info.total_memory_gb == 80.0
