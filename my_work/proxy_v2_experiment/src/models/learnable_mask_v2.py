#!/usr/bin/env python3
"""
Learnable Mask Module V2 with Configurable Initialization
==========================================================
Enhanced version with better initialization options for improved training.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class LearnableMaskV2(nn.Module):
    """
    Enhanced learnable mask using Binary Concrete distribution.

    Key improvements:
    - Configurable initialization (logit value)
    - Better gradient flow with proper scaling
    - Support for different learning rates

    Args:
        num_channels: Number of channels to mask
        temperature: Temperature for Binary Concrete (default: 0.5)
        init_logit: Initial logit value (default: 2.0 for safe initialization)
                   Positive values -> higher keep probability
                   Negative values -> higher prune probability
                   Common values:
                   - 2.0: ~88% keep (RECOMMENDED - preserves pretrained features)
                   - 1.0: ~73% keep
                   - 0.0: 50% keep (balanced but risky)
                   - -1.0: ~27% keep
                   - -2.0: ~12% keep (aggressive)
    """

    def __init__(
        self,
        num_channels: int,
        temperature: float = 0.5,
        init_logit: float = 2.0
    ):
        super().__init__()
        self.num_channels = num_channels
        self.temperature = temperature

        # Initialize logits with configurable value
        self.logits = nn.Parameter(
            torch.full((num_channels,), init_logit, dtype=torch.float32)
        )

        # Track initialization for debugging
        self.init_logit = init_logit

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply learnable mask to input tensor.

        Args:
            x: Input tensor of shape (batch, channels, height, width)

        Returns:
            Masked tensor with same shape as input
        """
        if self.training:
            # During training: Sample from Binary Concrete distribution
            mask = self._sample_binary_concrete()
        else:
            # During inference: Use hard threshold
            mask = (torch.sigmoid(self.logits) > 0.5).float()

        # Expand mask to match input dimensions
        # Shape: (channels,) -> (1, channels, 1, 1)
        mask = mask.view(1, -1, 1, 1)

        # Apply mask element-wise
        return x * mask

    def _sample_binary_concrete(self) -> torch.Tensor:
        """
        Sample from Binary Concrete distribution using reparameterization trick.

        The Binary Concrete distribution provides a differentiable approximation
        to discrete binary variables, allowing gradient-based optimization.

        CRITICAL FIX: Removed stretch+clamp operations that were killing gradients!

        Previous version stretched and clamped values, which caused gradient=0 when:
        - init_logit=2.0 → sigmoid(2.0) ≈ 0.88
        - After stretch: ~80% of values exceeded 1.0
        - clamp(0,1) has gradient=0 at boundaries
        - Result: No learning possible!

        Returns:
            Soft mask values between 0 and 1
        """
        # Sample from uniform distribution
        eps = 1e-7
        uniform = torch.rand_like(self.logits).clamp(eps, 1 - eps)

        # Apply Binary Concrete transformation
        # This is the "hard sigmoid" relaxation of the concrete distribution
        concrete = torch.sigmoid(
            (torch.log(uniform) - torch.log(1 - uniform) + self.logits) / self.temperature
        )

        # Return concrete directly - sigmoid ensures [0,1] range AND preserves gradients
        # No stretch/clamp needed - those were killing gradients!
        return concrete

    def get_sparsity(self) -> dict:
        """
        Compute various sparsity metrics for analysis.

        Returns:
            Dictionary with sparsity metrics
        """
        with torch.no_grad():
            probs = torch.sigmoid(self.logits)
            hard_mask = (probs > 0.5).float()

            return {
                'soft_sparsity': (1 - probs.mean()).item(),
                'hard_sparsity': (1 - hard_mask.mean()).item(),
                'mean_logit': self.logits.mean().item(),
                'std_logit': self.logits.std().item(),
                'min_logit': self.logits.min().item(),
                'max_logit': self.logits.max().item(),
                'pruned_channels_soft': (1 - probs).sum().item(),
                'pruned_channels_hard': (1 - hard_mask).sum().item(),
                'total_channels': self.num_channels
            }

    def extra_repr(self) -> str:
        """String representation for debugging."""
        sparsity = self.get_sparsity()
        return (f'channels={self.num_channels}, '
                f'temperature={self.temperature}, '
                f'init_logit={self.init_logit}, '
                f'hard_sparsity={sparsity["hard_sparsity"]:.2%}')


def create_mask_optimizer(model, mask_lr=0.01, weight_lr=0.001):
    """
    Create optimizer with separate learning rates for masks and weights.

    This is CRITICAL for proper mask learning! Masks need higher learning
    rates (10-100x) compared to weight parameters.

    Args:
        model: Model with parameters
        mask_lr: Learning rate for mask logits (default: 0.01)
        weight_lr: Learning rate for weights (default: 0.001)

    Returns:
        Optimizer with parameter groups
    """
    mask_params = []
    weight_params = []

    for name, param in model.named_parameters():
        if param.requires_grad:
            if 'mask' in name and 'logits' in name:
                mask_params.append(param)
            else:
                weight_params.append(param)

    # Create optimizer with separate groups
    param_groups = []

    if weight_params:
        param_groups.append({
            'params': weight_params,
            'lr': weight_lr,
            'weight_decay': 1e-4,
            'momentum': 0.9,
            'name': 'weights'
        })

    if mask_params:
        param_groups.append({
            'params': mask_params,
            'lr': mask_lr,
            'weight_decay': 0,  # No weight decay for masks
            'momentum': 0.9,
            'name': 'masks'
        })

    optimizer = torch.optim.SGD(param_groups)

    print(f"Optimizer created with {len(weight_params)} weight params (lr={weight_lr}) "
          f"and {len(mask_params)} mask params (lr={mask_lr})")

    return optimizer


def inject_learnable_masks_v2(model, temperature=0.5, init_logit=2.0):
    """
    Inject LearnableMaskV2 modules into a model (idempotent).

    This function is idempotent - it can be safely called multiple times
    on the same model without causing errors. Already-injected masks
    will be skipped.

    Args:
        model: Model to modify
        temperature: Temperature for Binary Concrete
        init_logit: Initial logit value (2.0 for safe initialization, ~88% retention)

    Returns:
        Number of masks injected (new masks only, not total)
    """
    try:
        from .scalable_layers import ScalableConv2d
    except ImportError:
        from scalable_layers import ScalableConv2d

    num_masks = 0
    num_skipped = 0

    for name, module in model.named_modules():
        if isinstance(module, ScalableConv2d):
            # Skip 1x1 convolutions (usually pointwise)
            if module.conv.kernel_size != (1, 1):
                # Check if mask already exists and is a LearnableMaskV2
                if hasattr(module, 'input_mask') and isinstance(module.input_mask, LearnableMaskV2):
                    num_skipped += 1
                    continue

                in_channels = module.conv.in_channels
                mask = LearnableMaskV2(
                    num_channels=in_channels,
                    temperature=temperature,
                    init_logit=init_logit
                )

                # Move mask to same device as the module
                device = next(module.parameters()).device
                mask = mask.to(device)

                # If input_mask exists but is None, delete it first
                if hasattr(module, 'input_mask'):
                    delattr(module, 'input_mask')

                # Properly register as a submodule for parameter tracking
                module.add_module('input_mask', mask)
                num_masks += 1

    if num_skipped > 0:
        print(f"Injected {num_masks} new LearnableMaskV2 modules (skipped {num_skipped} existing) with init_logit={init_logit}")
    else:
        print(f"Injected {num_masks} LearnableMaskV2 modules with init_logit={init_logit}")

    return num_masks


# Alias for backward compatibility
inject_learnable_masks = inject_learnable_masks_v2


def extract_learnable_masks(model, use_upscale_tracing=True):
    """
    Extract gamma (mask values) and connection information from a model.

    This function extracts the current state of all LearnableMaskV2 modules
    in the model, providing both the mask values (gamma) and layer connection
    information needed for hybrid importance computation.

    Args:
        model: Model with injected LearnableMaskV2 modules
        use_upscale_tracing: If True, compute actual UPSCALE connection tensors (default: True)
                            If False, use metadata dict (legacy behavior)

    Returns:
        Tuple of (gamma_dict, connections_dict) where:
        - gamma_dict: Dict[layer_name -> mask_tensor] - Current mask values
        - connections_dict: Dict[layer_name -> connection_tensor OR metadata_dict]
          If use_upscale_tracing=True: connection_tensor (num_consumers x num_channels)
          If use_upscale_tracing=False: metadata_dict {'in_channels', 'out_channels', ...}
    """
    try:
        from .scalable_layers import ScalableConv2d
    except ImportError:
        from scalable_layers import ScalableConv2d

    gamma_dict = {}
    connections_dict = {}

    for name, module in model.named_modules():
        if isinstance(module, ScalableConv2d):
            if hasattr(module, 'input_mask') and isinstance(module.input_mask, LearnableMaskV2):
                # Extract current mask values (gamma)
                with torch.no_grad():
                    # Get the hard mask values (binary)
                    gamma = module.input_mask.forward(torch.zeros(1, module.conv.in_channels, 1, 1,
                                                                   device=module.input_mask.logits.device))
                    gamma = gamma.squeeze()  # Shape: (in_channels,)
                    gamma_dict[name] = gamma

                if not use_upscale_tracing:
                    # Legacy behavior: store metadata dict
                    connections_dict[name] = {
                        'in_channels': module.conv.in_channels,
                        'out_channels': module.conv.out_channels,
                        'kernel_size': module.conv.kernel_size,
                        'has_mask': True
                    }

    if use_upscale_tracing:
        # Compute actual UPSCALE connection tensors using ConsumerAnalyzer
        print(f"  Computing UPSCALE connection tensors for {len(gamma_dict)} layers...")
        try:
            # Try relative import first
            from .graph_analyzer import ConsumerAnalyzer
        except ImportError:
            try:
                # Try direct import (if in same directory)
                from graph_analyzer import ConsumerAnalyzer
            except ImportError:
                try:
                    # Try models.graph_analyzer
                    from models.graph_analyzer import ConsumerAnalyzer
                except ImportError:
                    print("  ⚠️  WARNING: ConsumerAnalyzer not found, falling back to metadata dict")
                    # Fallback to metadata dict
                    for name, module in model.named_modules():
                        if isinstance(module, ScalableConv2d):
                            if hasattr(module, 'input_mask') and isinstance(module.input_mask, LearnableMaskV2):
                                connections_dict[name] = {
                                    'in_channels': module.conv.in_channels,
                                    'out_channels': module.conv.out_channels,
                                    'kernel_size': module.conv.kernel_size,
                                    'has_mask': True
                                }
                    print(f"  Extracted {len(gamma_dict)} masks from model (metadata only)")
                    return gamma_dict, connections_dict

        # Use ConsumerAnalyzer to compute connection tensors with UPSCALE tracing
        graph_analyzer = ConsumerAnalyzer()

        # First, run UPSCALE trace for accurate channel dependencies
        print("    Running UPSCALE trace...")
        dummy_input = torch.randn(1, 3, 224, 224, device=next(model.parameters()).device)
        graph_analyzer.analyze_with_upscale_trace(model, dummy_input)
        print("    ✓ UPSCALE trace complete")

        # Build channel connection cache
        # CRITICAL: Must cache ALL layers, not just masked ones!
        # Reason: Masked layers may depend on non-masked producers' connections
        channel_connections_cache = {}

        print("    Building connection cache for all layers...")
        for layer_name in graph_analyzer.connections.keys():
            # Get OUTPUT channel connections (this layer's consumer connections)
            connections = graph_analyzer.get_channel_connections(model, layer_name)
            if connections.numel() > 0:
                channel_connections_cache[layer_name] = connections

        print(f"    Cached {len(channel_connections_cache)} layer connections")

        # Now get INPUT channel connections for each layer
        print(f"    Computing input channel connections...")
        for layer_name in gamma_dict.keys():
            # Get INPUT channel connections (producer's connection matrix)
            # This is what we need for proxy loss computation
            connections = graph_analyzer.get_input_channel_connections(
                model,
                layer_name,
                channel_connections_cache
            )

            if connections.numel() > 0:
                connections_dict[layer_name] = connections
            else:
                # No connections found, use empty tensor
                connections_dict[layer_name] = torch.empty(0, 0)

        print(f"  ✅ Computed UPSCALE connection tensors for {len(connections_dict)} layers")
    else:
        print(f"  Extracted {len(gamma_dict)} masks from model (metadata only)")

    return gamma_dict, connections_dict