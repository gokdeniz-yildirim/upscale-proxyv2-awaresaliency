"""
UPSCALE-Aware Training Components
==================================

This module contains the training pipeline for UPSCALE-aware pruning,
including the trainer class that orchestrates the optimization of both
task loss and proxy losses.

Key Components:
- UPSCALEAwareTrainer: Main training orchestrator
"""

from .trainer import UPSCALEAwareTrainer

__all__ = ['UPSCALEAwareTrainer']