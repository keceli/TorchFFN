"""
TorchFFN: A PyTorch implementation of Flood-Filling Networks for EM connectomics.

This package provides a faithful port of Google's FFN algorithm for 3D volumetric
segmentation, with modern engineering practices and production-ready features.
"""

__version__ = "0.1.0"
__author__ = "TorchFFN Contributors"

from .inference import FloodFillConfig, FloodFillEngine
from .models import FFN3D

__all__ = ["FFN3D", "FloodFillEngine", "FloodFillConfig"]
