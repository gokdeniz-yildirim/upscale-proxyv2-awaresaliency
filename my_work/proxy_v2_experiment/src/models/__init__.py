"""
UPSCALE-Aware Model Components
==============================

This module contains custom neural network layers and models
designed for UPSCALE-aware pruning optimization.

Key Components:
- ScalableConv2d: Conv2d layer with learnable channel scaling (gamma)
- ScalableLinear: Linear layer with learnable feature scaling (gamma)
- Utility functions for gamma extraction and pruning
"""

from .scalable_layers import (
    ScalableConv2d,
    ScalableLinear,
    extract_gamma_from_model,
    count_active_channels,
    apply_pruning_mask
)

__all__ = [
    'ScalableConv2d',
    'ScalableLinear',
    'extract_gamma_from_model',
    'count_active_channels',
    'apply_pruning_mask'
]