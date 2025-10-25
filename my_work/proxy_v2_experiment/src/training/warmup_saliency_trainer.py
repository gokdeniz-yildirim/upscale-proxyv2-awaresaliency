#!/usr/bin/env python3
"""
Warmup-Enabled Saliency-Aware Trainer
======================================
Combines saliency-based sparsity with extended warmup strategy
for training from scratch.

Key Features:
- Two-phase warmup for scratch training (40 epochs task + 110 epochs full)
- Saliency-based task-aware pruning
- Phase transition logging
- Compatible with extended training (150 epochs)

Design Rationale:
Training from scratch requires MORE warmup than fine-tuning because:
1. Model starts with random weights (no pretrained features)
2. Need time to learn good features before introducing pruning
3. Phase 1: Establish strong baseline features
4. Phase 2: Learn sparsity with established features
"""

import torch
import torch.nn as nn
from typing import Dict, Optional
from .saliency_trainer import SaliencyAwareTrainer


class WarmupSaliencyAwareTrainer(SaliencyAwareTrainer):
    """
    Saliency-aware trainer with extended warmup for scratch training.

    Warmup Strategy:
    - Phase 1 (0 to warmup_epochs): Task loss only (λ=0)
    - Phase 2 (warmup_epochs onwards): Full saliency + proxy losses

    Recommended for 150-epoch training:
    - warmup_epochs=40 (26% of training)
    - Allows model to learn good features first
    - Then introduce sparsity learning

    Args:
        Same as SaliencyAwareTrainer plus:
        warmup_config: Dictionary with warmup settings:
            - warmup_epochs: Epochs for task-only training (default: 40)
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        train_loader,
        val_loader,
        config,
        task_criterion=None,
        lambda_sparsity=None,
        lambda_proxy: float = 0.2,
        lambda_gamma_sparsity: float = 0.002,
        lambda_mask_sparsity: float = 1.0,
        device: str = 'cuda',
        warmup_config: Optional[Dict] = None
    ):
        super().__init__(
            model=model,
            optimizer=optimizer,
            train_loader=train_loader,
            val_loader=val_loader,
            config=config,
            task_criterion=task_criterion,
            lambda_sparsity=lambda_sparsity,
            lambda_proxy=lambda_proxy,
            lambda_gamma_sparsity=lambda_gamma_sparsity,
            lambda_mask_sparsity=lambda_mask_sparsity,
            device=device
        )

        # Store target lambdas
        self.target_lambda_gamma = lambda_gamma_sparsity
        self.target_lambda_mask = lambda_mask_sparsity
        self.target_lambda_proxy = lambda_proxy

        # Warmup configuration
        self.warmup_config = warmup_config or {}
        self.warmup_epochs = self.warmup_config.get('warmup_epochs', 40)

        # Initialize with zero lambdas for warmup
        self.lambda_gamma_sparsity = 0.0
        self.lambda_mask_sparsity = 0.0
        self.lambda_proxy = 0.0

        print(f"\n⚙️  Warmup Configuration:")
        print(f"  • Warmup epochs: {self.warmup_epochs}")
        print(f"  • Phase 1 (0-{self.warmup_epochs-1}): Task learning only (all λ=0)")
        print(f"  • Phase 2 ({self.warmup_epochs}+): Full regularization (all λ at target)")

    def update_lambdas(self, epoch: int) -> str:
        """
        Update lambda values based on warmup phase.

        Phase 1 (0 to warmup_epochs): All lambdas = 0 (Task learning)
        Phase 2 (warmup_epochs onwards): Full target values (Sparsity learning)

        Args:
            epoch: Current epoch number (0-indexed)

        Returns:
            Phase description string
        """
        if epoch < self.warmup_epochs:
            # Phase 1: Task learning only
            self.lambda_gamma_sparsity = 0.0
            self.lambda_mask_sparsity = 0.0
            self.lambda_proxy = 0.0
            phase = f"🏗️  Phase 1/2: Task Learning (epoch {epoch+1}/{self.warmup_epochs}, all λ=0)"
        else:
            # Phase 2: Full regularization
            self.lambda_gamma_sparsity = self.target_lambda_gamma
            self.lambda_mask_sparsity = self.target_lambda_mask
            self.lambda_proxy = self.target_lambda_proxy
            phase = "🔬 Phase 2/2: Sparsity Learning (full regularization)"

        return phase

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """
        Train for one epoch with warmup-adjusted lambdas.

        Updates lambdas before training based on current epoch.
        Adds phase information to metrics.

        Args:
            epoch: Current epoch number (0-indexed)

        Returns:
            Dictionary of training metrics with phase info
        """
        # Update lambdas based on warmup phase
        phase = self.update_lambdas(epoch)

        # Detect phase transition
        is_phase_transition = (epoch == self.warmup_epochs)

        # Log phase and current lambdas
        if is_phase_transition or epoch % 10 == 0 or epoch < 3:
            if is_phase_transition:
                print("\n" + "="*80)
                print(f"⚡ PHASE TRANSITION at Epoch {epoch + 1}")
                print("="*80)
                print(f"\n  🎯 Starting SPARSITY LEARNING phase!")
                print(f"     Model has learned base features, now optimizing for sparsity...")
                print(f"     λ_gamma: 0.000 → {self.target_lambda_gamma:.3f}")
                print(f"     λ_mask:  0.000 → {self.target_lambda_mask:.3f}")
                print(f"     λ_proxy: 0.000 → {self.target_lambda_proxy:.3f}")
            else:
                print(f"\n  {phase}")
                print(f"    Current λ values:")
                print(f"      λ_gamma: {self.lambda_gamma_sparsity:.4f}")
                print(f"      λ_mask:  {self.lambda_mask_sparsity:.4f}")
                print(f"      λ_proxy: {self.lambda_proxy:.4f}")

        # Call parent train_epoch
        metrics = super().train_epoch(epoch)

        # Add phase info to metrics
        metrics['warmup_phase'] = phase
        metrics['in_warmup'] = epoch < self.warmup_epochs

        return metrics

    def get_warmup_progress(self, epoch: int) -> Dict[str, any]:
        """
        Get current warmup progress information.

        Args:
            epoch: Current epoch number (0-indexed)

        Returns:
            Dictionary with warmup progress info
        """
        return {
            'current_epoch': epoch + 1,
            'warmup_epochs': self.warmup_epochs,
            'in_warmup': epoch < self.warmup_epochs,
            'warmup_complete': epoch >= self.warmup_epochs,
            'progress_pct': min(100.0, (epoch + 1) / self.warmup_epochs * 100),
            'current_lambda_gamma': self.lambda_gamma_sparsity,
            'current_lambda_mask': self.lambda_mask_sparsity,
            'current_lambda_proxy': self.lambda_proxy,
            'target_lambda_gamma': self.target_lambda_gamma,
            'target_lambda_mask': self.target_lambda_mask,
            'target_lambda_proxy': self.target_lambda_proxy
        }