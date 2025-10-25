#!/usr/bin/env python3
"""
Hybrid Importance Scoring for Channel Pruning
==============================================
Combines task-based saliency and UPSCALE efficiency-based proxy cost
to create a hybrid importance score for each channel.

Innovation:
-----------
Traditional pruning methods (magnitude, LAMP) only consider weight values.
Our hybrid approach considers:
1. Task Importance: How much does channel affect accuracy?
2. Efficiency Importance: How much does channel affect UPSCALE reordering cost?

Formula:
--------
Importance_i = α * Saliency_i + β * Proxy_i

Where:
- Saliency_i = |logit_i * ∂L_task/∂logit_i|  (task gradient-based)
- Proxy_i = |logit_i * ∂L_proxy/∂logit_i|   (efficiency gradient-based)
- α, β: Balance hyperparameters (default: 1.0, 1.0)

Usage:
------
1. Train model to high accuracy
2. Compute hybrid importance scores
3. Prune channels with lowest importance
4. Finetune pruned model

This implements the "train-score-prune-finetune" protocol.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional
import numpy as np


def compute_saliency_scores(
    model: nn.Module,
    data_loader,
    criterion: nn.Module,
    device: str = 'cuda',
    num_batches: int = 10
) -> Dict[str, torch.Tensor]:
    """
    Compute task-based saliency scores for all mask logits.

    Saliency measures: "How much does keeping this channel affect task loss?"

    Formula: Saliency_i = |logit_i * ∂L_task/∂logit_i|

    High saliency → channel is important for task → should keep
    Low saliency → channel is unimportant → can prune

    Args:
        model: Trained model with LearnableMask modules
        data_loader: Data loader for computing gradients
        criterion: Loss criterion (e.g., CrossEntropyLoss)
        device: Device to run on
        num_batches: Number of batches to average over

    Returns:
        Dictionary mapping layer names to saliency score tensors
    """
    try:
        from src.models.scalable_layers import _ScalableModule
    except ModuleNotFoundError:
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).parent.parent / 'models'))
        from scalable_layers import _ScalableModule

    # CRITICAL: Keep model in training mode for differentiable masks
    # model.eval() would use hard thresholds which block gradients
    model.train()

    # Defensive check: Ensure gradient computation is enabled
    assert torch.is_grad_enabled(), \
        "Gradient computation is disabled. Saliency scores cannot be computed."

    saliency_scores = {}

    # Debug: Count modules with masks and ensure requires_grad
    mask_count = 0
    for name, module in model.named_modules():
        if isinstance(module, _ScalableModule):
            if hasattr(module, 'input_mask') and module.input_mask is not None:
                mask_count += 1
                # Ensure logits have requires_grad enabled
                if hasattr(module.input_mask, 'logits'):
                    module.input_mask.logits.requires_grad_(True)
    print(f"  • Found {mask_count} modules with input masks (requires_grad enabled)")

    # Accumulate gradients over multiple batches
    accumulated_grads = {}
    batch_count = 0

    for batch_idx, (data, target) in enumerate(data_loader):
        if batch_idx >= num_batches:
            break

        data, target = data.to(device), target.to(device)

        # Zero gradients
        model.zero_grad()

        # Forward pass
        output = model(data)
        task_loss = criterion(output, target)

        # Backward to get task gradients
        task_loss.backward()

        # Accumulate gradients
        for name, module in model.named_modules():
            if isinstance(module, _ScalableModule):
                if hasattr(module, 'input_mask') and module.input_mask is not None:
                    if module.input_mask.logits.grad is not None:
                        grad = module.input_mask.logits.grad.clone()
                        if name not in accumulated_grads:
                            accumulated_grads[name] = grad
                        else:
                            accumulated_grads[name] += grad

        batch_count += 1

    # Compute saliency: |logit * grad| averaged over batches
    print(f"  • Accumulated gradients for {len(accumulated_grads)} layers across {batch_count} batches")

    for name, module in model.named_modules():
        if isinstance(module, _ScalableModule):
            if hasattr(module, 'input_mask') and module.input_mask is not None:
                if name in accumulated_grads:
                    logits = module.input_mask.logits
                    avg_grad = accumulated_grads[name] / batch_count

                    # Saliency = |logit * gradient|
                    saliency = torch.abs(logits * avg_grad)
                    saliency_scores[name] = saliency.detach().cpu()

    print(f"  • Computed saliency for {len(saliency_scores)} layers")
    return saliency_scores


def compute_proxy_scores(
    model: nn.Module,
    gamma_dict: Dict[str, torch.Tensor],
    connections_dict: Dict[str, torch.Tensor],
    device: str = 'cuda'
) -> Dict[str, torch.Tensor]:
    """
    Compute UPSCALE efficiency-based proxy cost scores for mask logits.

    Proxy cost measures: "How much does keeping this channel increase reordering cost?"

    Formula: Proxy_i = |logit_i * ∂L_proxy/∂logit_i|

    High proxy → channel creates memory copies → efficiency cost
    Low proxy → channel aligns well → efficient

    Args:
        model: Model with LearnableMask modules
        gamma_dict: Dictionary of gamma scaling factors per layer
        connections_dict: Channel connection information per layer
        device: Device to run on

    Returns:
        Dictionary mapping layer names to proxy score tensors
    """
    try:
        from src.models.scalable_layers import _ScalableModule
        from src.losses.proxy_losses import ProxyLossCalculator
    except ModuleNotFoundError:
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).parent.parent / 'models'))
        sys.path.insert(0, str(Path(__file__).parent.parent / 'losses'))
        from scalable_layers import _ScalableModule
        from proxy_losses import ProxyLossCalculator

    # Defensive check: Ensure gradient computation is enabled
    assert torch.is_grad_enabled(), \
        "Gradient computation is disabled. Proxy scores cannot be computed."

    model.zero_grad()
    proxy_calculator = ProxyLossCalculator()
    proxy_scores = {}

    # Compute total proxy loss
    total_proxy_loss = torch.tensor(0.0, device=device, requires_grad=True)
    layer_count = 0

    # Track connection types for verification
    tensor_connection_count = 0
    dict_connection_count = 0
    missing_connection_count = 0

    for layer_name, gamma in gamma_dict.items():
        if layer_name in connections_dict:
            consumer_connections = connections_dict[layer_name]

            # Check if consumer_connections is a dict (metadata) or tensor
            if isinstance(consumer_connections, dict):
                # connections_dict contains metadata, not actual connection tensors
                # For now, use a simplified proxy: L1 norm of gamma (channel importance)
                # This measures "keeping more channels" as higher proxy cost
                layer_proxy = gamma.abs().sum()
                total_proxy_loss = total_proxy_loss + layer_proxy
                layer_count += 1
                dict_connection_count += 1
            elif isinstance(consumer_connections, torch.Tensor) and consumer_connections.numel() > 0:
                consumer_connections = consumer_connections.to(device)

                # Compute proxy loss for this layer
                layer_proxy = proxy_calculator.compute(
                    gamma,
                    consumer_connections,
                    return_components=False
                )
                total_proxy_loss = total_proxy_loss + layer_proxy
                layer_count += 1
                tensor_connection_count += 1
        else:
            # Layer not in connections_dict at all
            missing_connection_count += 1

    if layer_count > 0:
        # Average proxy loss
        avg_proxy_loss = total_proxy_loss / layer_count

        # Backward to get proxy gradients
        avg_proxy_loss.backward()

        # Extract proxy scores
        for name, module in model.named_modules():
            if isinstance(module, _ScalableModule):
                if hasattr(module, 'input_mask') and module.input_mask is not None:
                    if module.input_mask.logits.grad is not None:
                        logits = module.input_mask.logits
                        grad = module.input_mask.logits.grad

                        # Proxy score = |logit * gradient|
                        proxy = torch.abs(logits * grad)
                        proxy_scores[name] = proxy.detach().cpu()

    # Print connection statistics
    total_layers = tensor_connection_count + dict_connection_count + missing_connection_count
    print("\n" + "="*70)
    print("PROXY COMPUTATION - CONNECTION TYPE STATISTICS")
    print("="*70)
    print(f"✅ Layers with CONNECTION TENSORS (UPSCALE-aware): {tensor_connection_count}/{total_layers} ({100*tensor_connection_count/total_layers:.1f}%)")
    print(f"⚠️  Layers with METADATA DICT (fallback to L1):    {dict_connection_count}/{total_layers} ({100*dict_connection_count/total_layers:.1f}%)")
    print(f"❌ Layers MISSING from connections_dict:          {missing_connection_count}/{total_layers} ({100*missing_connection_count/total_layers:.1f}%)")
    print("="*70)

    if dict_connection_count > tensor_connection_count:
        print("⚠️  WARNING: More layers using fallback than proper proxy! Consider investigating.")
    elif tensor_connection_count > 0:
        print("✅ Good: Majority of layers using UPSCALE-aware proxy computation")
    print()

    return proxy_scores


def compute_hybrid_importance(
    model: nn.Module,
    data_loader,
    criterion: nn.Module,
    gamma_dict: Dict[str, torch.Tensor],
    connections_dict: Dict[str, torch.Tensor],
    alpha: float = 1.0,
    beta: float = 1.0,
    device: str = 'cuda',
    num_batches: int = 10
) -> Dict[str, torch.Tensor]:
    """
    Compute hybrid importance scores combining saliency and proxy cost.

    Formula: Importance = α * Saliency + β * Proxy

    This hybrid score considers both:
    - Task importance (saliency): accuracy impact
    - Efficiency importance (proxy): UPSCALE reordering cost

    Args:
        model: Trained model
        data_loader: Data loader
        criterion: Loss criterion
        gamma_dict: Gamma scaling factors
        connections_dict: Channel connections
        alpha: Weight for saliency component (default: 1.0)
        beta: Weight for proxy component (default: 1.0)
        device: Device
        num_batches: Batches for saliency computation

    Returns:
        Dictionary of hybrid importance scores per layer
    """
    print("\n🔍 Computing Hybrid Importance Scores...")
    print(f"  • α (saliency weight): {alpha}")
    print(f"  • β (proxy weight): {beta}")

    # Compute saliency scores
    print("  • Computing saliency scores (task importance)...")
    saliency_scores = compute_saliency_scores(
        model, data_loader, criterion, device, num_batches
    )

    # Compute proxy scores
    print("  • Computing proxy scores (efficiency importance)...")
    proxy_scores = compute_proxy_scores(
        model, gamma_dict, connections_dict, device
    )

    # Combine into hybrid scores
    print("  • Combining into hybrid scores...")
    hybrid_scores = {}

    for name in saliency_scores.keys():
        saliency = saliency_scores[name]

        # Check if proxy score exists (some layers may not have proxy)
        if name in proxy_scores:
            proxy = proxy_scores[name]

            # Normalize to [0, 1] before combining
            saliency_norm = saliency / (saliency.max() + 1e-8)
            proxy_norm = proxy / (proxy.max() + 1e-8)

            # Hybrid combination
            hybrid = alpha * saliency_norm + beta * proxy_norm
        else:
            # No proxy score → use saliency only
            hybrid = alpha * saliency

        hybrid_scores[name] = hybrid

    print(f"  ✓ Computed importance scores for {len(hybrid_scores)} layers")

    return hybrid_scores


def prune_by_importance(
    model: nn.Module,
    importance_scores: Dict[str, torch.Tensor],
    target_sparsity: float
) -> Tuple[int, int]:
    """
    Prune channels based on hybrid importance scores.

    Strategy:
    1. Collect all channels with their importance scores
    2. Sort by importance (ascending)
    3. Prune bottom X% (lowest importance)
    4. Set their logits to -∞ (hard prune via sigmoid)

    Args:
        model: Model to prune
        importance_scores: Importance scores per layer
        target_sparsity: Target pruning ratio (e.g., 0.3 for 30%)

    Returns:
        Tuple of (total_channels, pruned_channels)
    """
    try:
        from src.models.scalable_layers import _ScalableModule
    except ModuleNotFoundError:
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).parent.parent / 'models'))
        from scalable_layers import _ScalableModule

    print(f"\n✂️  Pruning Channels by Importance...")
    print(f"  • Target sparsity: {target_sparsity:.1%}")

    # Collect all channels with their importance
    all_channels = []
    for name, module in model.named_modules():
        if isinstance(module, _ScalableModule):
            if hasattr(module, 'input_mask') and module.input_mask is not None:
                if name in importance_scores:
                    importance = importance_scores[name]
                    for ch_idx, imp_value in enumerate(importance):
                        all_channels.append({
                            'layer': name,
                            'channel': ch_idx,
                            'importance': imp_value.item(),
                            'module': module
                        })

    total_channels = len(all_channels)
    num_to_prune = int(total_channels * target_sparsity)

    print(f"  • Total channels: {total_channels}")
    print(f"  • Channels to prune: {num_to_prune}")

    # Sort by importance (ascending)
    all_channels.sort(key=lambda x: x['importance'])

    # Prune lowest importance channels
    pruned_count = 0
    for i in range(num_to_prune):
        ch_info = all_channels[i]
        module = ch_info['module']
        ch_idx = ch_info['channel']

        # Set logit to very negative value
        # sigmoid(-10) ≈ 0.000045 (effectively pruned)
        with torch.no_grad():
            module.input_mask.logits[ch_idx] = -10.0

        pruned_count += 1

    print(f"  ✓ Pruned {pruned_count} channels")
    print(f"  • Actual sparsity: {pruned_count / total_channels:.2%}")

    # Print importance statistics
    kept_importance = [ch['importance'] for ch in all_channels[num_to_prune:]]
    pruned_importance = [ch['importance'] for ch in all_channels[:num_to_prune]]

    print(f"\n  📊 Importance Statistics:")
    print(f"    Kept channels:")
    print(f"      Mean: {np.mean(kept_importance):.6f}")
    print(f"      Std:  {np.std(kept_importance):.6f}")
    print(f"    Pruned channels:")
    print(f"      Mean: {np.mean(pruned_importance):.6f}")
    print(f"      Std:  {np.std(pruned_importance):.6f}")

    return total_channels, pruned_count


def analyze_importance_distribution(
    importance_scores: Dict[str, torch.Tensor],
    num_bins: int = 10
):
    """
    Analyze and visualize importance score distribution.

    Args:
        importance_scores: Importance scores per layer
        num_bins: Number of histogram bins
    """
    all_scores = []
    for scores in importance_scores.values():
        all_scores.extend(scores.cpu().numpy().flatten())

    all_scores = np.array(all_scores)

    print(f"\n📊 Importance Score Distribution:")
    print(f"  • Total channels: {len(all_scores)}")
    print(f"  • Mean: {np.mean(all_scores):.6f}")
    print(f"  • Std:  {np.std(all_scores):.6f}")
    print(f"  • Min:  {np.min(all_scores):.6f}")
    print(f"  • Max:  {np.max(all_scores):.6f}")

    # Percentiles
    percentiles = [10, 25, 50, 75, 90]
    print(f"\n  Percentiles:")
    for p in percentiles:
        val = np.percentile(all_scores, p)
        print(f"    {p}th: {val:.6f}")

    # Simple text histogram
    hist, bin_edges = np.histogram(all_scores, bins=num_bins)
    print(f"\n  Histogram:")
    max_bar = 50
    max_count = max(hist)
    for i, count in enumerate(hist):
        bar_len = int((count / max_count) * max_bar)
        bar = '█' * bar_len
        print(f"    [{bin_edges[i]:.4f}, {bin_edges[i+1]:.4f}): {bar} ({count})")