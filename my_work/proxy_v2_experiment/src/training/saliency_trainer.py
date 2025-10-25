#!/usr/bin/env python3
"""
Saliency-Aware UPSCALE Trainer
================================
Implements task-aware sparsity using gradient-based channel importance (saliency).

Key Innovation:
Instead of blind sparsity loss (ReLU(logits)), uses saliency:
    L_sparsity = Σ |logit * ∂L_task/∂logit|

This measures: "How much does keeping this channel affect task performance?"
- High saliency → important for task → keep
- Low saliency → unimportant → prune

Implementation:
Two-pass backward:
1. First backward: Compute task gradients (∂L_task/∂logit)
2. Compute saliency: |logit * gradient|
3. Second backward: Combined loss with saliency
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple
from .trainer import UPSCALEAwareTrainer


class SaliencyAwareTrainer(UPSCALEAwareTrainer):
    """
    Enhanced trainer using gradient-based saliency for intelligent pruning.

    Advantages over blind sparsity:
    - Task-aware: Prunes channels based on their task importance
    - Natural prioritization: Important channels protected automatically
    - Better sparsity-accuracy trade-off

    Args:
        Same as UPSCALEAwareTrainer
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
        lambda_mask_sparsity: float = 1.0,  # Higher default for saliency
        device: str = 'cuda'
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

        # Track saliency metrics
        self.saliency_history = []

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """
        Train for one epoch using saliency-based sparsity.

        Key difference from parent:
        - Two-pass backward for gradient-based saliency
        - Replaces blind sparsity with task-aware saliency

        Returns:
            Dictionary of training metrics
        """
        self.model.train()

        total_loss_accum = 0.0
        task_loss_accum = 0.0
        saliency_loss_accum = 0.0
        gamma_sparsity_loss_accum = 0.0
        proxy_loss_accum = 0.0
        correct_predictions = 0
        total_predictions = 0
        num_batches = 0

        for batch_idx, (data, target) in enumerate(self.train_loader):
            # Move data to device
            data = data.to(self.device)
            target = target.to(self.device)

            # ============================================================
            # PASS 1: Compute task gradients for saliency
            # ============================================================
            self.optimizer.zero_grad()

            # Forward pass
            output = self.model(data)

            # Calculate task loss
            task_loss = self.task_criterion(output, target)

            # Backward to get task gradients
            # CRITICAL: retain_graph=True so we can reuse the graph
            task_loss.backward(retain_graph=True)

            # Save mask gradients for saliency computation
            saved_gradients = self._extract_mask_gradients()

            # ============================================================
            # PASS 2: Compute saliency loss
            # ============================================================
            saliency_loss = self._calculate_saliency_loss(saved_gradients)

            # ============================================================
            # PASS 3: Compute other losses (gamma sparsity, proxy)
            # ============================================================

            # Extract gamma values
            gamma_dict = self._extract_gamma_values()

            # Calculate proxy loss
            proxy_loss = torch.tensor(0.0, device=self.device)
            if gamma_dict:
                layer_proxy_losses = []

                for layer_name, gamma in gamma_dict.items():
                    if layer_name in self.channel_connections_cache:
                        consumer_connections = self.channel_connections_cache[layer_name]
                        if consumer_connections.numel() > 0:
                            consumer_connections = consumer_connections.to(self.device)

                            layer_proxy = self.proxy_calculator.compute(
                                gamma,
                                consumer_connections,
                                return_components=False
                            )
                            layer_proxy_losses.append(layer_proxy)

                if layer_proxy_losses:
                    proxy_loss = torch.stack(layer_proxy_losses).mean()

            # Calculate gamma sparsity loss (unchanged from parent)
            gamma_sparsity_loss = torch.tensor(0.0, device=self.device)
            if gamma_dict:
                all_gammas = torch.cat([gamma.flatten() for gamma in gamma_dict.values()])
                gamma_sparsity_loss = torch.mean(F.relu(all_gammas))

            # ============================================================
            # FINAL: Combine all losses and backward
            # ============================================================
            self.optimizer.zero_grad()  # Clear pass 1 gradients

            total_loss = (
                task_loss +
                self.lambda_gamma_sparsity * gamma_sparsity_loss +
                self.lambda_mask_sparsity * saliency_loss +  # SALIENCY instead of blind sparsity
                self.lambda_proxy * proxy_loss
            )

            # Final backward with combined loss
            total_loss.backward()

            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            # Optimizer step
            self.optimizer.step()

            # ============================================================
            # Metrics tracking
            # ============================================================
            predictions = output.argmax(dim=1)
            correct_predictions += (predictions == target).sum().item()
            total_predictions += target.size(0)

            total_loss_accum += total_loss.item()
            task_loss_accum += task_loss.item()
            saliency_loss_accum += saliency_loss.item()
            gamma_sparsity_loss_accum += gamma_sparsity_loss.item()
            proxy_loss_accum += proxy_loss.item()
            num_batches += 1

        # Calculate epoch metrics
        metrics = {
            'train_loss': total_loss_accum / num_batches,
            'train_acc': 100.0 * correct_predictions / total_predictions,
            'task_loss': task_loss_accum / num_batches,
            'saliency_loss': saliency_loss_accum / num_batches,
            'gamma_sparsity_loss': gamma_sparsity_loss_accum / num_batches,
            'proxy_loss': proxy_loss_accum / num_batches,
            'saliency_to_task_ratio': saliency_loss_accum / max(task_loss_accum, 1e-8)
        }

        # Compute sparsity metrics
        sparsity_metrics = self._compute_sparsity_metrics()
        metrics.update(sparsity_metrics)

        # Log progress
        if epoch % 5 == 0 or epoch < 3:
            print(f"\nEpoch {epoch + 1} - Saliency-Based Training:")
            print(f"  • Task Loss: {metrics['task_loss']:.4f}")
            print(f"  • Saliency Loss: {metrics['saliency_loss']:.4f} (ratio: {metrics['saliency_to_task_ratio']:.3f})")
            print(f"  • Proxy Loss: {metrics['proxy_loss']:.4f}")
            print(f"  • Train Acc: {metrics['train_acc']:.2f}%")
            print(f"  • Hard Sparsity: {metrics.get('hard_sparsity', 0.0):.2%}")

        return metrics

    def _extract_mask_gradients(self) -> Dict[str, torch.Tensor]:
        """
        Extract and save gradients from mask logits after task loss backward.

        Returns:
            Dictionary mapping layer names to gradient tensors
        """
        mask_gradients = {}

        for name, module in self.model.named_modules():
            # Use same imports as parent class
            from src.models.scalable_layers import _ScalableModule

            if isinstance(module, _ScalableModule):
                if hasattr(module, 'input_mask') and module.input_mask is not None:
                    if module.input_mask.logits.grad is not None:
                        # Clone gradient to preserve it
                        mask_gradients[name] = module.input_mask.logits.grad.clone()

        return mask_gradients

    def _calculate_saliency_loss(self, saved_gradients: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Calculate saliency-based sparsity loss.

        Formula: L_saliency = Σ |logit * ∂L_task/∂logit|

        Interpretation:
        - High |logit * grad| → channel is important for task → high saliency
        - Low |logit * grad| → channel is unimportant → low saliency
        - Sparsity loss penalizes high saliency, encouraging low-saliency channels to be pruned

        Args:
            saved_gradients: Task gradients for each mask

        Returns:
            Saliency loss tensor
        """
        if not saved_gradients:
            return torch.tensor(0.0, device=self.device)

        saliency_total = 0.0
        num_channels = 0

        for name, module in self.model.named_modules():
            from src.models.scalable_layers import _ScalableModule

            if isinstance(module, _ScalableModule):
                if hasattr(module, 'input_mask') and module.input_mask is not None:
                    if name in saved_gradients:
                        logits = module.input_mask.logits
                        grad = saved_gradients[name]

                        # Saliency = |logit * gradient|
                        # This measures task-relevance of keeping each channel
                        saliency = torch.abs(logits * grad)

                        saliency_total += saliency.sum()
                        num_channels += logits.numel()

        # Average saliency across all channels
        if num_channels > 0:
            return saliency_total / num_channels
        else:
            return torch.tensor(0.0, device=self.device)

    def _compute_sparsity_metrics(self) -> Dict[str, float]:
        """
        Compute current sparsity metrics.

        Returns:
            Dictionary with soft and hard sparsity percentages
        """
        from src.models.learnable_mask_v2 import LearnableMaskV2

        total_channels = 0
        soft_pruned = 0.0
        hard_pruned = 0

        for name, module in self.model.named_modules():
            if hasattr(module, 'input_mask') and isinstance(module.input_mask, LearnableMaskV2):
                stats = module.input_mask.get_sparsity()
                total_channels += stats['total_channels']
                soft_pruned += stats['pruned_channels_soft']
                hard_pruned += stats['pruned_channels_hard']

        if total_channels > 0:
            return {
                'soft_sparsity': soft_pruned / total_channels,
                'hard_sparsity': hard_pruned / total_channels,
                'total_channels': total_channels
            }
        else:
            return {
                'soft_sparsity': 0.0,
                'hard_sparsity': 0.0,
                'total_channels': 0
            }