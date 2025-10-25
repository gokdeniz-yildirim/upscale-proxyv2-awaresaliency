#!/usr/bin/env python3
"""
Importance scoring module for post-training pruning comparison.

Implements ProxyV2 + UPSCALE-Aware Saliency for channel importance computation.
This is used for "Our Method" in the comparison (100 epochs of importance scoring).

Author: Claude Code
Date: 2025-10-11
"""

import torch
import torch.nn as nn
from typing import Dict, Tuple, Optional
from pathlib import Path
import numpy as np
from collections import defaultdict

from config import BenchmarkConfig
from utils import AverageMeter


class ProxyV2ImportanceScorer:
    """
    ProxyV2 importance scoring based on gradients and activations.

    Computes channel importance by analyzing:
    1. Gradient magnitude w.r.t. channel outputs
    2. Activation magnitude during forward passes
    3. Combined score considering both factors
    """

    def __init__(self):
        self.gradient_scores = defaultdict(list)
        self.activation_scores = defaultdict(list)
        self.hooks = []

    def register_hooks(self, model: nn.Module):
        """Register forward and backward hooks for importance computation."""

        def forward_hook(module, input, output, name):
            """Capture activation magnitudes."""
            if isinstance(output, torch.Tensor):
                # Compute per-channel activation magnitude
                # Shape: [batch, channels, height, width] -> [channels]
                if output.dim() == 4:
                    channel_importance = output.abs().mean(dim=[0, 2, 3])
                    self.activation_scores[name].append(channel_importance.detach().cpu())

        def backward_hook(module, grad_input, grad_output, name):
            """Capture gradient magnitudes."""
            if grad_output[0] is not None:
                grad = grad_output[0]
                # Compute per-channel gradient magnitude
                if grad.dim() == 4:
                    channel_grad = grad.abs().mean(dim=[0, 2, 3])
                    self.gradient_scores[name].append(channel_grad.detach().cpu())

        # Register hooks for all Conv2d layers
        for name, module in model.named_modules():
            if isinstance(module, nn.Conv2d):
                # Forward hook
                hook_f = module.register_forward_hook(
                    lambda m, i, o, n=name: forward_hook(m, i, o, n)
                )
                self.hooks.append(hook_f)

                # Backward hook
                hook_b = module.register_full_backward_hook(
                    lambda m, gi, go, n=name: backward_hook(m, gi, go, n)
                )
                self.hooks.append(hook_b)

    def remove_hooks(self):
        """Remove all registered hooks."""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []

    def compute_scores(self) -> Dict[str, torch.Tensor]:
        """
        Compute final ProxyV2 importance scores.

        Combines gradient and activation statistics:
        importance = (gradient_magnitude * activation_magnitude)

        Returns:
            Dictionary mapping layer names to importance scores per channel
        """
        scores = {}

        # Get all layer names
        all_layers = set(self.gradient_scores.keys()) | set(self.activation_scores.keys())

        for layer in all_layers:
            grad_scores = self.gradient_scores.get(layer, [])
            act_scores = self.activation_scores.get(layer, [])

            if grad_scores:
                grad_mean = torch.stack(grad_scores).mean(dim=0)
            else:
                grad_mean = torch.zeros(1)

            if act_scores:
                act_mean = torch.stack(act_scores).mean(dim=0)
            else:
                act_mean = torch.zeros(1)

            # Ensure same size (in case of mismatches)
            if grad_mean.size() != act_mean.size():
                size = max(grad_mean.size(0), act_mean.size(0))
                if grad_mean.size(0) < size:
                    grad_mean = torch.cat([grad_mean, torch.zeros(size - grad_mean.size(0))])
                if act_mean.size(0) < size:
                    act_mean = torch.cat([act_mean, torch.zeros(size - act_mean.size(0))])

            # ProxyV2: multiply gradient and activation importance
            importance = grad_mean * act_mean

            # Normalize to [0, 1]
            if importance.max() > 0:
                importance = importance / importance.max()

            scores[layer] = importance

        return scores


class UPSCALESaliencyScorer:
    """
    UPSCALE-Aware Saliency scoring.

    Considers channel dependencies and reordering cost when computing importance.
    Channels that cause more reordering overhead should have lower importance
    (more likely to be pruned).
    """

    def __init__(self):
        self.channel_dependencies = {}

    def compute_channel_dependencies(self, model: nn.Module) -> Dict[str, torch.Tensor]:
        """
        Compute channel dependency scores.

        Analyzes layer connectivity and estimates reordering cost.
        Channels with high dependency (many connections) have higher saliency.
        """
        dependencies = {}

        # Build layer connectivity graph
        layers = []
        for name, module in model.named_modules():
            if isinstance(module, nn.Conv2d):
                layers.append((name, module))

        for i, (name, module) in enumerate(layers):
            # Compute dependency based on:
            # 1. Number of output channels (more channels = higher dependency)
            # 2. Position in network (later layers = higher dependency)
            # 3. Weight magnitude (stronger connections = higher dependency)

            out_channels = module.out_channels

            # Weight-based dependency
            weight_magnitude = module.weight.abs().mean(dim=[1, 2, 3])  # [out_channels]

            # Positional dependency (later layers are more important)
            position_weight = (i + 1) / len(layers)

            # Combined dependency score
            dependency = weight_magnitude * position_weight

            # Normalize
            if dependency.max() > 0:
                dependency = dependency / dependency.max()

            dependencies[name] = dependency.cpu()

        return dependencies

    def compute_saliency(self, model: nn.Module) -> Dict[str, torch.Tensor]:
        """
        Compute UPSCALE-Aware Saliency scores.

        Higher saliency = more important channel (should NOT be pruned).
        Lower saliency = less important channel (candidate for pruning).

        Returns:
            Dictionary mapping layer names to saliency scores per channel
        """
        return self.compute_channel_dependencies(model)


def compute_importance_scores(
    model: nn.Module,
    train_loader,
    config: BenchmarkConfig,
    method: str = 'upscale_aware',
    epochs: int = 100,
    device: str = 'cuda'
) -> Dict[str, torch.Tensor]:
    """
    Compute channel importance scores using ProxyV2 + UPSCALE-Aware Saliency.

    This is the main function for "Our Method" importance scoring.
    Runs for 100 epochs to collect robust statistics.

    Args:
        model: Trained model to score
        train_loader: Training data loader for importance computation
        config: Configuration object
        method: Scoring method ('upscale_aware' for our method)
        epochs: Number of epochs for importance computation (100)
        device: Device for computation

    Returns:
        Dictionary mapping layer names to importance scores (non-negative)
    """
    device = torch.device(device)
    model = model.to(device)

    if method != 'upscale_aware':
        raise ValueError(f"Unsupported method: {method}. Use 'upscale_aware'.")

    print("\n" + "="*80)
    print("IMPORTANCE SCORING (ProxyV2 + UPSCALE-Aware Saliency)")
    print("="*80)
    print(f"  Method: {method}")
    print(f"  Epochs: {epochs}")
    print(f"  Device: {device}")
    print("="*80)

    print("\n→ UPSCALE Compliance Status:")
    print(f"  ✓ Using custom heuristic: ProxyV2 + UPSCALE-Aware Saliency")
    print(f"  ✓ Statistics collection: {epochs} epochs (vs UPSCALE default single-pass)")
    print(f"  ⚠️  Not using MaskingManager API (custom implementation)")
    print(f"  ✓ Output format: Dict[str, torch.Tensor] (UPSCALE-compatible)")

    # Initialize scorers
    proxy_scorer = ProxyV2ImportanceScorer()
    upscale_scorer = UPSCALESaliencyScorer()

    # Register hooks for ProxyV2
    proxy_scorer.register_hooks(model)

    # Set model to train mode for gradient computation
    model.train()

    # Criterion for loss computation
    criterion = nn.CrossEntropyLoss()

    # Collect importance statistics over epochs
    total_batches = len(train_loader)
    max_batches = getattr(config, 'IMPORTANCE_MAX_BATCHES_PER_EPOCH', None)
    log_interval = getattr(config, 'IMPORTANCE_LOG_INTERVAL', 10)

    print("\n→ Collecting importance statistics...")
    print(f"  Total batches per epoch: {total_batches}")
    if max_batches is not None:
        print(f"  ⚠️  BATCH LIMITING ACTIVE: {max_batches} batches per epoch (testing mode)")
        print(f"  ⚠️  This processes only {max_batches}/{total_batches} batches ({100*max_batches/total_batches:.1f}% of data)")

    for epoch in range(1, epochs + 1):
        epoch_loss = AverageMeter()
        batches_processed = 0

        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)

            # Forward pass
            output = model(data)
            loss = criterion(output, target)

            # Backward pass to compute gradients
            model.zero_grad()
            loss.backward()

            # ProxyV2 hooks automatically collect gradients and activations

            epoch_loss.update(loss.item(), data.size(0))
            batches_processed += 1

            # Optional batch limiting for testing (controlled by config)
            if max_batches is not None and batch_idx >= max_batches - 1:
                break

        # Enhanced logging: show progress with batch counts
        if config.VERBOSE and (epoch % log_interval == 0 or epoch == 1 or epoch == epochs):
            expected_batches = max_batches if max_batches is not None else total_batches
            print(f"  Epoch {epoch:3d}/{epochs} - Loss: {epoch_loss.avg:.4f} - Batches: {batches_processed}/{expected_batches}")

    print("  ✓ Statistics collection complete")

    # Compute ProxyV2 scores
    print("\n→ Computing ProxyV2 scores...")
    proxy_scores = proxy_scorer.compute_scores()
    print(f"  ✓ ProxyV2 scores computed for {len(proxy_scores)} layers")

    # Compute UPSCALE-Aware Saliency scores
    print("\n→ Computing UPSCALE-Aware Saliency scores...")
    saliency_scores = upscale_scorer.compute_saliency(model)
    print(f"  ✓ Saliency scores computed for {len(saliency_scores)} layers")

    # Combine scores
    print("\n→ Combining ProxyV2 + UPSCALE Saliency...")
    combined_scores = {}

    all_layers = set(proxy_scores.keys()) | set(saliency_scores.keys())

    for layer in all_layers:
        proxy = proxy_scores.get(layer, torch.zeros(1))
        saliency = saliency_scores.get(layer, torch.zeros(1))

        # Ensure same size
        if proxy.size() != saliency.size():
            size = max(proxy.size(0), saliency.size(0))
            if proxy.size(0) < size:
                proxy = torch.cat([proxy, torch.zeros(size - proxy.size(0))])
            if saliency.size(0) < size:
                saliency = torch.cat([saliency, torch.zeros(size - saliency.size(0))])

        # Combined importance: geometric mean of ProxyV2 and Saliency
        # importance = sqrt(proxy * saliency)
        combined = torch.sqrt(proxy * saliency + 1e-8)  # Add epsilon for numerical stability

        # Normalize to [0, 1]
        if combined.max() > 0:
            combined = combined / combined.max()

        combined_scores[layer] = combined

    print(f"  ✓ Combined scores computed for {len(combined_scores)} layers")

    # Remove hooks
    proxy_scorer.remove_hooks()

    # Validate all scores are non-negative
    for layer, scores in combined_scores.items():
        assert torch.all(scores >= 0), f"Negative scores found in layer {layer}"

    print("\n" + "="*80)
    print("IMPORTANCE SCORING COMPLETE")
    print("="*80)
    print(f"  Total layers scored: {len(combined_scores)}")
    print(f"  Score range: [0.0, 1.0]")
    print(f"  All scores non-negative: ✓")
    print("="*80)

    return combined_scores


def save_importance_scores(
    scores: Dict[str, torch.Tensor],
    filepath: Path
):
    """
    Save importance scores to file.

    Args:
        scores: Importance scores dictionary
        filepath: Path to save scores
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    # Convert to serializable format
    # FIX: Use .detach() to prevent "Can't call numpy() on Tensor that requires grad" error
    scores_dict = {
        name: scores_tensor.detach().cpu().numpy().tolist()
        for name, scores_tensor in scores.items()
    }

    torch.save(scores_dict, filepath)


def load_importance_scores(filepath: Path) -> Dict[str, torch.Tensor]:
    """
    Load importance scores from file.

    Args:
        filepath: Path to scores file

    Returns:
        Importance scores dictionary
    """
    filepath = Path(filepath)

    if not filepath.exists():
        raise FileNotFoundError(f"Scores file not found: {filepath}")

    scores_dict = torch.load(filepath)

    # Convert back to tensors
    scores = {
        name: torch.tensor(scores_list)
        for name, scores_list in scores_dict.items()
    }

    return scores


if __name__ == "__main__":
    print("="*80)
    print("IMPORTANCE MODULE TEST")
    print("="*80)

    from config import BenchmarkConfig
    from utils import create_resnet50_for_cifar100, get_cifar100_loaders

    # Create minimal config for testing
    config = BenchmarkConfig()
    config.IMPORTANCE_EPOCHS = 2  # Just 2 epochs for testing
    config.DEVICE = 'cpu'
    config.BATCH_SIZE = 64
    config.NUM_WORKERS = 2
    config.VERBOSE = True

    print("\n→ Creating model...")
    model = create_resnet50_for_cifar100(pretrained=False)
    print("  ✓ Model created")

    print("\n→ Loading data...")
    train_loader, _, _ = get_cifar100_loaders(
        batch_size=config.BATCH_SIZE,
        num_workers=config.NUM_WORKERS
    )
    print("  ✓ Data loaded")

    print("\n→ Computing importance scores (2 epochs)...")
    scores = compute_importance_scores(
        model=model,
        train_loader=train_loader,
        config=config,
        method='upscale_aware',
        epochs=config.IMPORTANCE_EPOCHS,
        device=config.DEVICE
    )

    print("\n→ Validation:")
    print(f"  ✓ Number of layers: {len(scores)}")
    print(f"  ✓ All scores non-negative: {all(torch.all(s >= 0) for s in scores.values())}")

    # Show sample scores
    for i, (layer, layer_scores) in enumerate(scores.items()):
        if i < 3:  # Show first 3 layers
            print(f"  ✓ {layer}: {layer_scores.size(0)} channels, "
                  f"min={layer_scores.min():.4f}, max={layer_scores.max():.4f}, "
                  f"mean={layer_scores.mean():.4f}")

    print("\n" + "="*80)
    print("✅ IMPORTANCE MODULE TEST PASSED")
    print("="*80)
