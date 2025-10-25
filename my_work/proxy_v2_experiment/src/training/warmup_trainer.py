#!/usr/bin/env python3
"""
Warmup-enabled UPSCALE-Aware Trainer
=====================================
Implements 3-phase warmup strategy to prevent loss function conflicts:
- Phase 1: Task loss only (learn the task)
- Phase 2: Gradual regularization (introduce constraints)
- Phase 3: Full regularization (final refinement)
"""

import torch
import torch.nn as nn
from typing import Dict, Optional
from .trainer import UPSCALEAwareTrainer


class WarmupUPSCALEAwareTrainer(UPSCALEAwareTrainer):
    """
    Enhanced trainer with warmup strategy to prevent loss conflicts.

    The warmup strategy gradually introduces regularization terms to
    prevent them from dominating task loss during early training.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        train_loader,
        val_loader,
        config,
        lambda_gamma_sparsity: float = 0.002,
        lambda_mask_sparsity: float = 0.05,
        lambda_proxy: float = 0.2,
        device: str = 'cuda',
        warmup_config: Optional[Dict] = None
    ):
        """
        Initialize warmup trainer.

        Args:
            Same as UPSCALEAwareTrainer plus:
            warmup_config: Dictionary with warmup settings:
                - two_phase_mode: If True, use simple two-phase strategy (default: False)
                - finetune_epochs: Epochs for fine-tuning only (default: 5, only for two-phase)
                - phase1_epochs: Epochs for task-only training (default: 10, for 3-phase)
                - phase2_epochs: Epochs for gradual regularization (default: 10, for 3-phase)
                - enable_gradient_clipping: Whether to clip gradients (default: True)
                - gradient_clip_norm: Max gradient norm (default: 1.0)
        """
        super().__init__(
            model=model,
            optimizer=optimizer,
            train_loader=train_loader,
            val_loader=val_loader,
            config=config,
            task_criterion=None,  # Will use default CrossEntropyLoss
            lambda_sparsity=None,  # Deprecated parameter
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

        # Two-phase mode configuration
        self.two_phase_mode = self.warmup_config.get('two_phase_mode', False)
        self.finetune_epochs = self.warmup_config.get('finetune_epochs', 5)

        # Three-phase mode configuration (original)
        self.phase1_epochs = self.warmup_config.get('phase1_epochs', 10)
        self.phase2_epochs = self.warmup_config.get('phase2_epochs', 10)
        self.phase3_start = self.phase1_epochs + self.phase2_epochs

        self.enable_gradient_clipping = self.warmup_config.get('enable_gradient_clipping', True)
        self.gradient_clip_norm = self.warmup_config.get('gradient_clip_norm', 1.0)

        # Initialize with zero lambdas for warmup
        self.lambda_gamma_sparsity = 0.0
        self.lambda_mask_sparsity = 0.0
        self.lambda_proxy = 0.0

        # Track gradient conflicts
        self.gradient_conflicts = []

    def update_lambdas(self, epoch: int):
        """
        Update lambda values based on warmup strategy.

        Two-Phase Mode:
            Phase 1 (0 to finetune_epochs): All lambdas = 0 (Fine-tuning)
            Phase 2 (finetune_epochs onwards): Full target values (Pruning)

        Three-Phase Mode (original):
            Phase 1 (0 to phase1_epochs): All lambdas = 0
            Phase 2 (phase1_epochs to phase3_start): Linear increase to target
            Phase 3 (phase3_start onwards): Full target values
        """
        if self.two_phase_mode:
            # Two-phase strategy: Sharp transition
            if epoch < self.finetune_epochs:
                # Phase 1: Fine-tuning ONLY (no regularization)
                self.lambda_gamma_sparsity = 0.0
                self.lambda_mask_sparsity = 0.0
                self.lambda_proxy = 0.0
                phase = f"🔧 Phase 1/2: Fine-Tuning (epoch {epoch+1}/{self.finetune_epochs})"

            else:
                # Phase 2: Full pruning (immediate full lambdas)
                self.lambda_gamma_sparsity = self.target_lambda_gamma
                self.lambda_mask_sparsity = self.target_lambda_mask
                self.lambda_proxy = self.target_lambda_proxy
                phase = "✂️ Phase 2/2: Pruning (Full Regularization)"

        else:
            # Three-phase strategy: Gradual transition (original)
            if epoch < self.phase1_epochs:
                # Phase 1: Task only
                self.lambda_gamma_sparsity = 0.0
                self.lambda_mask_sparsity = 0.0
                self.lambda_proxy = 0.0
                phase = "Phase 1/3: Task Only"

            elif epoch < self.phase3_start:
                # Phase 2: Gradual increase
                progress = (epoch - self.phase1_epochs) / self.phase2_epochs
                self.lambda_gamma_sparsity = self.target_lambda_gamma * progress
                self.lambda_mask_sparsity = self.target_lambda_mask * progress
                self.lambda_proxy = self.target_lambda_proxy * progress
                phase = f"Phase 2/3: Gradual ({progress:.0%})"

            else:
                # Phase 3: Full regularization
                self.lambda_gamma_sparsity = self.target_lambda_gamma
                self.lambda_mask_sparsity = self.target_lambda_mask
                self.lambda_proxy = self.target_lambda_proxy
                phase = "Phase 3/3: Full"

        return phase

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """
        Train for one epoch with warmup-adjusted lambdas.
        """
        # Update lambdas based on warmup phase
        phase = self.update_lambdas(epoch)

        # Enhanced logging with phase transition detection
        is_phase_transition = False
        if self.two_phase_mode:
            # Two-phase: Transition at finetune_epochs
            is_phase_transition = (epoch == self.finetune_epochs)
        else:
            # Three-phase: Transitions at phase1_epochs and phase3_start
            is_phase_transition = (epoch == self.phase1_epochs or epoch == self.phase3_start)

        # Log phase and current lambdas (always log transitions, otherwise every 5 epochs)
        if is_phase_transition or epoch % 5 == 0 or epoch < 3:
            if is_phase_transition:
                print("\n" + "="*60)
                print(f"⚡ PHASE TRANSITION at Epoch {epoch + 1}")
                print("="*60)

            print(f"\n  {phase}:")
            print(f"    λ_gamma: {self.lambda_gamma_sparsity:.4f}")
            print(f"    λ_mask:  {self.lambda_mask_sparsity:.4f}")
            print(f"    λ_proxy: {self.lambda_proxy:.4f}")

            if is_phase_transition and self.two_phase_mode and epoch == self.finetune_epochs:
                print(f"\n  🎯 Starting PRUNING phase!")
                print(f"     Model fine-tuned, now optimizing for sparsity...")

        # Call parent train_epoch
        metrics = super().train_epoch(epoch)

        # Add gradient clipping if enabled
        if self.enable_gradient_clipping:
            total_norm = nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.gradient_clip_norm
            )
            metrics['gradient_norm'] = total_norm.item() if hasattr(total_norm, 'item') else total_norm

        # Add phase info to metrics
        metrics['warmup_phase'] = phase

        return metrics

    def analyze_gradient_conflicts(self):
        """
        Analyze gradient conflicts between loss components.

        Returns:
            Dictionary with conflict analysis metrics
        """
        conflicts = {
            'task_vs_sparsity': [],
            'task_vs_proxy': [],
            'sparsity_vs_proxy': []
        }

        # Store current lambdas
        orig_gamma = self.lambda_gamma_sparsity
        orig_mask = self.lambda_mask_sparsity
        orig_proxy = self.lambda_proxy

        # Get a batch of data
        data_iter = iter(self.train_loader)
        data, target = next(data_iter)
        data, target = data.to(self.device), target.to(self.device)

        # 1. Compute task-only gradients
        self.lambda_gamma_sparsity = 0
        self.lambda_mask_sparsity = 0
        self.lambda_proxy = 0

        self.model.zero_grad()
        output = self.model(data)
        task_loss = self.task_criterion(output, target)
        task_loss.backward()

        task_grads = {}
        for name, param in self.model.named_parameters():
            if param.grad is not None and 'mask' in name:
                task_grads[name] = param.grad.clone()

        # 2. Compute sparsity-only gradients
        self.lambda_gamma_sparsity = orig_gamma
        self.lambda_mask_sparsity = orig_mask
        self.lambda_proxy = 0

        self.model.zero_grad()
        output = self.model(data)
        gamma_dict = self._extract_gamma_values()
        sparsity_losses = self._calculate_sparsity_loss(gamma_dict)
        sparsity_losses['combined'].backward()

        sparsity_grads = {}
        for name, param in self.model.named_parameters():
            if param.grad is not None and 'mask' in name:
                sparsity_grads[name] = param.grad.clone()

        # 3. Compute cosine similarities
        for name in task_grads:
            if name in sparsity_grads:
                cos_sim = torch.nn.functional.cosine_similarity(
                    task_grads[name].flatten(),
                    sparsity_grads[name].flatten(),
                    dim=0
                )
                conflicts['task_vs_sparsity'].append(cos_sim.item())

        # Restore original lambdas
        self.lambda_gamma_sparsity = orig_gamma
        self.lambda_mask_sparsity = orig_mask
        self.lambda_proxy = orig_proxy

        return {
            'avg_task_vs_sparsity': sum(conflicts['task_vs_sparsity']) / len(conflicts['task_vs_sparsity'])
                if conflicts['task_vs_sparsity'] else 0.0
        }