"""Caching and hardware utilities
"""

import torch
import streamlit as st


def get_hardware_info():
    """Returns hardware acceleration details."""
    cuda_available = torch.cuda.is_available()
    if cuda_available:
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        return {
            "device": "cuda",
            "gpu_name": gpu_name,
            "vram_gb": round(vram_gb, 1),
            "status": f"CUDA Accelerated ({gpu_name}, {vram_gb:.1f} GB)",
        }
    else:
        return {
            "device": "cpu",
            "gpu_name": "CPU Only",
            "vram_gb": 0.0,
            "status": "CPU Mode (Active)",
        }


def clear_gpu_cache():
    """Clears GPU cache if CUDA is active."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
