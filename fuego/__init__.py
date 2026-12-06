"""Fuego: Open-source Prompt-Aware 4-bit Dynamic MoE Offloading Library for 4 GB VRAM GPUs."""
from __future__ import annotations

from .engine import FuegoEngine, load
from .quantizer import convert

__version__ = "0.1.0"
__all__ = ["FuegoEngine", "load", "convert", "__version__"]
