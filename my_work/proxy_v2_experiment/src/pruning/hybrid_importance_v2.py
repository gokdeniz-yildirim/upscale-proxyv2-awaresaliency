#!/usr/bin/env python3
"""
Hybrid Importance V2: Path Cost Approximation
==============================================
Enhanced version using direct MRAP path cost approximation instead of
Channel Intersection Entropy.

Key Improvements:
----------------
1. Direct approximation of UPSCALE's graph optimization
2. Soft node and edge costs that match MRAP formulation
3. Better correlation with actual reordering costs

Formula:
--------
Importance_i = α * Saliency_i + β * PathCostProxy_i

Where:
- Saliency_i = |logit_i * ∂L_task/∂logit_i|  (task gradient-based)
- PathCostProxy_i = |logit_i * ∂L_pathcost/∂logit_i|  (MRAP approximation)
- α, β: Balance hyperparameters

Author: UPSCALE-Aware Pruning Research Team
Date: 2025
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional, List
import numpy as np
import sys
import os

# Add parent directory for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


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
        from models.scalable_layers import _ScalableModule
    except:
        try:
            from src.models.scalable_layers import _ScalableModule
        except:
            # Fallback for testing
            _ScalableModule = type('_ScalableModule', (), {})

    # Keep model in training mode for differentiable masks
    model.train()

    assert torch.is_grad_enabled(), \
        "Gradient computation is disabled. Saliency scores cannot be computed."

    saliency_scores = {}

    # Count modules with masks
    mask_count = 0
    for name, module in model.named_modules():
        if isinstance(module, _ScalableModule):
            if hasattr(module, 'input_mask') and module.input_mask is not None:
                mask_count += 1
                if hasattr(module.input_mask, 'logits'):
                    module.input_mask.logits.requires_grad_(True)
    print(f"  • Found {mask_count} modules with input masks (requires_grad enabled)")

    # Accumulate gradients over multiple batches
    accumulated_grads = {}
    batch_count = 0

    for batch_idx, (inputs, targets) in enumerate(data_loader):
        if batch_idx >= num_batches:
            break

        inputs = inputs.to(device)
        targets = targets.to(device)

        # Zero gradients
        model.zero_grad()

        # Forward pass
        outputs = model(inputs)

        # Compute loss
        loss = criterion(outputs, targets)

        # Backward to get gradients
        loss.backward()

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

    # Compute saliency scores from accumulated gradients
    for name, module in model.named_modules():
        if isinstance(module, _ScalableModule):
            if hasattr(module, 'input_mask') and module.input_mask is not None:
                if name in accumulated_grads:
                    logits = module.input_mask.logits
                    avg_grad = accumulated_grads[name] / batch_count

                    # Saliency = |logit * gradient|
                    saliency = torch.abs(logits * avg_grad)
                    saliency_scores[name] = saliency.detach().cpu()

    print(f"  • Computed saliency scores for {len(saliency_scores)} layers")
    return saliency_scores


def compute_path_cost_proxy_scores(
    model: nn.Module,
    gamma_dict: Dict[str, torch.Tensor],
    connections_dict: Dict[str, torch.Tensor],
    device: str = 'cuda',
    temperature: float = 1.0
) -> Dict[str, torch.Tensor]:
    """
    Compute UPSCALE path cost approximation scores using V2 proxy.

    This directly approximates MRAP's graph optimization objective,
    providing better correlation with actual reordering costs.

    Args:
        model: Model with LearnableMask modules
        gamma_dict: Dictionary of gamma scaling factors per layer
        connections_dict: Channel connection information per layer
        device: Device to run on
        temperature: Temperature for Gumbel-Softmax in path selection

    Returns:
        Dictionary mapping layer names to proxy score tensors
    """
    try:
        from losses.path_cost_proxy_loss import PathCostProxyLoss
    except:
        from src.losses.path_cost_proxy_loss import PathCostProxyLoss

    try:
        from models.scalable_layers import _ScalableModule
    except:
        try:
            from src.models.scalable_layers import _ScalableModule
        except:
            _ScalableModule = type('_ScalableModule', (), {})

    assert torch.is_grad_enabled(), \
        "Gradient computation is disabled. Proxy scores cannot be computed."

    model.zero_grad()

    # Initialize V2 proxy loss calculator
    proxy_calculator = PathCostProxyLoss(temperature=temperature)
    proxy_scores = {}

    # Compute total proxy loss
    total_proxy_loss = torch.tensor(0.0, device=device, requires_grad=True)
    layer_count = 0

    # Statistics
    tensor_connection_count = 0
    dict_connection_count = 0
    missing_connection_count = 0

    for layer_name, gamma in gamma_dict.items():
        if layer_name in connections_dict:
            consumer_connections = connections_dict[layer_name]

            if isinstance(consumer_connections, dict):
                # Fallback: metadata dict, use simple L1 proxy
                layer_proxy = gamma.abs().sum()
                total_proxy_loss = total_proxy_loss + layer_proxy
                layer_count += 1
                dict_connection_count += 1

            elif isinstance(consumer_connections, torch.Tensor) and consumer_connections.numel() > 0:
                consumer_connections = consumer_connections.to(device)

                # Compute V2 path cost proxy for this layer
                layer_proxy = proxy_calculator(gamma, consumer_connections)
                total_proxy_loss = total_proxy_loss + layer_proxy
                layer_count += 1
                tensor_connection_count += 1
        else:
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

    # Print statistics
    total_layers = tensor_connection_count + dict_connection_count + missing_connection_count
    print("\n" + "="*70)
    print("PATH COST PROXY V2 - CONNECTION STATISTICS")
    print("="*70)
    print(f"✅ Layers with CONNECTION TENSORS (V2 proxy):     {tensor_connection_count}/{total_layers} ({100*tensor_connection_count/total_layers:.1f}%)")
    print(f"⚠️  Layers with METADATA DICT (fallback to L1):    {dict_connection_count}/{total_layers} ({100*dict_connection_count/total_layers:.1f}%)")
    print(f"❌ Layers MISSING from connections_dict:          {missing_connection_count}/{total_layers} ({100*missing_connection_count/total_layers:.1f}%)")
    print("="*70)

    if tensor_connection_count > 0:
        print("✅ Good: Using Path Cost Approximation V2 for channel importance")
        print("   This directly models UPSCALE's MRAP optimization")
    print()

    return proxy_scores


def compute_hybrid_importance_v2(
    model: nn.Module,
    data_loader,
    criterion: nn.Module,
    gamma_dict: Dict[str, torch.Tensor],
    connections_dict: Dict[str, torch.Tensor],
    alpha: float = 1.0,
    beta: float = 1.0,
    device: str = 'cuda',
    num_batches: int = 10,
    temperature: float = 1.0,
    use_v2_proxy: bool = True
) -> Dict[str, torch.Tensor]:
    """
    Compute hybrid importance scores with V2 path cost proxy.

    Formula: Importance = α * Saliency + β * PathCostProxy

    This enhanced version uses direct MRAP approximation for better
    correlation with actual UPSCALE reordering costs.

    Args:
        model: Trained model
        data_loader: Data loader
        criterion: Loss criterion
        gamma_dict: Gamma scaling factors
        connections_dict: Channel connections
        alpha: Weight for saliency (task importance)
        beta: Weight for proxy (efficiency importance)
        device: Device
        num_batches: Batches for saliency computation
        temperature: Temperature for path selection
        use_v2_proxy: If True, use V2 proxy; if False, fall back to V1

    Returns:
        Dictionary mapping layer names to importance score tensors
    """
    print(f"\n📊 Computing Hybrid Importance V2 (α={alpha}, β={beta})")
    print(f"   Using {'Path Cost Proxy V2' if use_v2_proxy else 'Original Proxy'}")

    # Compute saliency scores (task importance)
    if alpha > 0:
        print(f"\n📈 Computing saliency scores (task importance)...")
        saliency_scores = compute_saliency_scores(
            model, data_loader, criterion, device, num_batches
        )
    else:
        print(f"\n⏭️  Skipping saliency (α=0)")
        saliency_scores = {}

    # Compute proxy scores (efficiency importance)
    if beta > 0:
        if use_v2_proxy:
            print(f"\n🎯 Computing Path Cost Proxy V2 scores (MRAP approximation)...")
            proxy_scores = compute_path_cost_proxy_scores(
                model, gamma_dict, connections_dict, device, temperature
            )
        else:
            # Fall back to original proxy if needed
            print(f"\n📊 Computing original proxy scores...")
            from hybrid_importance import compute_proxy_scores
            proxy_scores = compute_proxy_scores(
                model, gamma_dict, connections_dict, device
            )
    else:
        print(f"\n⏭️  Skipping proxy (β=0)")
        proxy_scores = {}

    # Combine scores
    print(f"\n🔄 Combining scores with α={alpha}, β={beta}...")
    hybrid_scores = {}

    # Get all layer names
    all_layers = set(saliency_scores.keys()) | set(proxy_scores.keys())

    for layer_name in all_layers:
        saliency = saliency_scores.get(layer_name, None)
        proxy = proxy_scores.get(layer_name, None)

        if saliency is not None and proxy is not None:
            # Both scores available
            hybrid = alpha * saliency + beta * proxy
        elif saliency is not None:
            # Only saliency available
            hybrid = alpha * saliency
            print(f"  ⚠️ Layer {layer_name}: Using saliency only (proxy missing)")
        elif proxy is not None:
            # Only proxy available
            hybrid = beta * proxy
            print(f"  ⚠️ Layer {layer_name}: Using proxy only (saliency missing)")
        else:
            # Neither available - skip
            continue

        hybrid_scores[layer_name] = hybrid

    print(f"\n✅ Computed hybrid importance for {len(hybrid_scores)} layers")

    # Print statistics
    if len(hybrid_scores) > 0:
        sample_layer = next(iter(hybrid_scores.keys()))
        sample_scores = hybrid_scores[sample_layer]
        print(f"\n📊 Sample layer '{sample_layer}':")
        print(f"   Shape: {sample_scores.shape}")
        print(f"   Mean: {sample_scores.mean().item():.6f}")
        print(f"   Std: {sample_scores.std().item():.6f}")
        print(f"   Min: {sample_scores.min().item():.6f}")
        print(f"   Max: {sample_scores.max().item():.6f}")

    return hybrid_scores


# Alias for backward compatibility
compute_hybrid_importance = compute_hybrid_importance_v2