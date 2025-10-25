"""
Scalable Neural Network Layers for UPSCALE-Aware Pruning
=========================================================

This module implements neural network layers with learnable scaling factors
(gamma) that enable gradual channel pruning during training.

The gamma parameters serve as continuous importance scores that:
1. Scale channel outputs during training
2. Guide pruning decisions
3. Enable differentiable proxy metric calculation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Union
from abc import ABC, abstractmethod


class _ScalableModule(nn.Module, ABC):
    """
    Abstract base class for scalable neural network layers.

    This base class provides common functionality for layers with learnable
    scaling factors (gamma) that enable UPSCALE-aware pruning.

    Attributes:
        gamma: Learnable scaling factors for output channels/features
        num_features: Number of output features (channels for Conv2d, features for Linear)
    """

    def __init__(self, num_features: int):
        """
        Initialize the base scalable module.

        Args:
            num_features: Number of output features to scale
        """
        super().__init__()

        # Initialize learnable scaling factors (gamma)
        # Start with all ones (no scaling initially)
        self.gamma = nn.Parameter(torch.ones(num_features))
        self.num_features = num_features

    @abstractmethod
    def _compute_base_output(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute the base layer output before scaling.

        This method should be implemented by subclasses to compute
        the standard layer output (e.g., Conv2d, Linear).

        Args:
            x: Input tensor

        Returns:
            Output tensor before gamma scaling
        """
        pass

    @abstractmethod
    def _reshape_gamma_for_scaling(self) -> torch.Tensor:
        """
        Reshape gamma for broadcasting with the output tensor.

        This method should be implemented by subclasses to reshape
        gamma appropriately for their output tensor shape.

        Returns:
            Reshaped gamma tensor ready for broadcasting
        """
        pass

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with scaling.

        Args:
            x: Input tensor

        Returns:
            Scaled output tensor
        """
        # Compute base output
        output = self._compute_base_output(x)

        # Reshape gamma for broadcasting
        gamma_expanded = self._reshape_gamma_for_scaling()

        # Apply scaling
        scaled_output = output * gamma_expanded

        return scaled_output

    def get_channel_importance(self) -> torch.Tensor:
        """
        Get the importance scores (gamma values) for each channel/feature.

        Returns:
            Tensor of gamma values
        """
        return self.gamma.detach().clone()

    def prune_channels(self, threshold: float = 0.01) -> torch.Tensor:
        """
        Get mask of channels/features to keep based on gamma threshold.

        Args:
            threshold: Minimum gamma value to keep a channel/feature

        Returns:
            Boolean mask indicating which channels/features to keep
        """
        return self.gamma.abs() > threshold


class ScalableConv2d(_ScalableModule):
    """
    Conv2d layer with learnable channel scaling factors (gamma).

    This layer extends standard Conv2d by adding learnable gamma parameters
    that scale each output channel. During training, gamma values indicate
    channel importance and can be used for pruning decisions.

    Mathematical formulation:
    y_i = gamma_i * conv2d(x)_i

    where gamma_i is the scaling factor for channel i.

    NEW (Phase 4): Supports learnable input channel masking for end-to-end
    optimization of pruning decisions. When input_mask is provided, it is
    applied BEFORE convolution, enabling gradients to flow back to mask logits.

    Args:
        in_channels: Number of input channels
        out_channels: Number of output channels
        kernel_size: Size of the convolution kernel
        stride: Stride of the convolution
        padding: Padding added to both sides
        dilation: Spacing between kernel elements
        groups: Number of blocked connections
        bias: If True, adds a learnable bias
        padding_mode: 'zeros', 'reflect', 'replicate' or 'circular'. Default: 'zeros'
        input_mask: Optional LearnableMask for input channel pruning (Phase 4)
    """

    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 kernel_size: Union[int, Tuple[int, int]],
                 stride: Union[int, Tuple[int, int]] = 1,
                 padding: Union[int, Tuple[int, int]] = 0,
                 dilation: Union[int, Tuple[int, int]] = 1,
                 groups: int = 1,
                 bias: bool = True,
                 padding_mode: str = 'zeros',
                 input_mask: Optional['LearnableMask'] = None):
        # Initialize base class with number of output channels
        super().__init__(num_features=out_channels)

        # Create standard Conv2d layer
        self.conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
            padding_mode=padding_mode
        )

        # Store configuration for easy access
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.padding_mode = padding_mode

        # Store input mask (Phase 4: Learnable input channel pruning)
        self.input_mask = input_mask

        # For compatibility with standard Conv2d
        self.weight = self.conv.weight
        if bias:
            self.bias = self.conv.bias
        else:
            self.bias = None

    def _compute_base_output(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute convolution output, applying input mask if present.

        Phase 4: If input_mask is provided, apply it to the input tensor
        BEFORE convolution. This enables end-to-end optimization where
        gradients flow from task loss through conv weights to mask logits.

        Args:
            x: Input tensor (batch, in_channels, height, width)

        Returns:
            Convolution output (batch, out_channels, height, width)
        """
        # Apply input mask if present (Phase 4)
        if self.input_mask is not None:
            x = self.input_mask(x)

        # Standard convolution
        return self.conv(x)

    def _reshape_gamma_for_scaling(self) -> torch.Tensor:
        """Reshape gamma for Conv2d output: (out_channels,) -> (1, out_channels, 1, 1)."""
        return self.gamma.view(1, -1, 1, 1)


class ScalableLinear(_ScalableModule):
    """
    Linear layer with learnable feature scaling factors (gamma).

    This layer extends standard Linear by adding learnable gamma parameters
    that scale each output feature. During training, gamma values indicate
    feature importance and can be used for pruning decisions.

    Mathematical formulation:
    y_i = gamma_i * linear(x)_i

    where gamma_i is the scaling factor for feature i.

    Args:
        in_features: Number of input features
        out_features: Number of output features
        bias: If True, adds a learnable bias
    """

    def __init__(self,
                 in_features: int,
                 out_features: int,
                 bias: bool = True):
        # Initialize base class with number of output features
        super().__init__(num_features=out_features)

        # Create standard Linear layer
        self.linear = nn.Linear(
            in_features=in_features,
            out_features=out_features,
            bias=bias
        )

        # Store configuration for easy access
        self.in_features = in_features
        self.out_features = out_features

        # For compatibility with standard Linear
        self.weight = self.linear.weight
        if bias:
            self.bias = self.linear.bias
        else:
            self.bias = None

    def _compute_base_output(self, x: torch.Tensor) -> torch.Tensor:
        """Compute standard linear transformation."""
        return self.linear(x)

    def _reshape_gamma_for_scaling(self) -> torch.Tensor:
        """Reshape gamma for Linear output: (out_features,) -> (1, out_features)."""
        return self.gamma.view(1, -1)


# Utility functions for working with scalable modules

def extract_gamma_from_model(model: nn.Module) -> dict:
    """
    Extract all gamma parameters from a model containing scalable layers.

    Args:
        model: PyTorch model potentially containing scalable layers

    Returns:
        Dictionary mapping layer names to gamma tensors
    """
    gamma_dict = {}

    for name, module in model.named_modules():
        if isinstance(module, _ScalableModule):
            gamma_dict[name] = module.get_channel_importance()

    return gamma_dict


def count_active_channels(model: nn.Module, threshold: float = 0.01) -> dict:
    """
    Count active channels/features in each scalable layer.

    Args:
        model: PyTorch model containing scalable layers
        threshold: Minimum gamma value to consider a channel/feature active

    Returns:
        Dictionary mapping layer names to (active_count, total_count) tuples
    """
    channel_counts = {}

    for name, module in model.named_modules():
        if isinstance(module, _ScalableModule):
            keep_mask = module.prune_channels(threshold)
            active = keep_mask.sum().item()
            total = module.num_features
            channel_counts[name] = (active, total)

    return channel_counts


def apply_pruning_mask(model: nn.Module, threshold: float = 0.01) -> None:
    """
    Apply pruning by zeroing out weights of channels with low gamma values.

    Note: This is a soft pruning that zeros weights but doesn't remove them.
    For actual channel removal, use UPSCALE export functionality.

    Args:
        model: PyTorch model containing scalable layers
        threshold: Minimum gamma value to keep a channel/feature
    """
    for module in model.modules():
        if isinstance(module, _ScalableModule):
            keep_mask = module.prune_channels(threshold)

            # Apply mask to gamma (soft pruning)
            with torch.no_grad():
                module.gamma.data *= keep_mask.float()

            # Optionally apply to weights as well
            if isinstance(module, ScalableConv2d):
                # Zero out conv weights for pruned channels
                mask_expanded = keep_mask.view(-1, 1, 1, 1)
                module.conv.weight.data *= mask_expanded
            elif isinstance(module, ScalableLinear):
                # Zero out linear weights for pruned features
                mask_expanded = keep_mask.view(-1, 1)
                module.linear.weight.data *= mask_expanded


def convert_to_scalable(model: nn.Module) -> nn.Module:
    """
    Convert standard Conv2d layers to ScalableConv2d for hybrid importance scoring.

    This function is CRITICAL for the hybrid method to work. It enables learnable
    masks to be injected by wrapping standard Conv2d layers with ScalableConv2d.

    Args:
        model: PyTorch model with standard Conv2d layers

    Returns:
        Model with Conv2d layers replaced by ScalableConv2d (in-place modification)

    Example:
        >>> model = torchvision.models.resnet18(pretrained=True)
        >>> model = convert_to_scalable(model)
        >>> # Now inject_learnable_masks() will work
        >>> inject_learnable_masks(model)
    """
    import copy

    # Track which modules to replace (parent, name, old_module)
    modules_to_replace = []

    # First pass: identify all Conv2d modules (but not ScalableConv2d)
    for parent_name, parent_module in model.named_modules():
        # Skip internal Conv2d layers inside ScalableConv2d (for idempotency)
        if isinstance(parent_module, ScalableConv2d):
            continue

        for child_name, child_module in parent_module.named_children():
            # Only convert standard Conv2d, not ScalableConv2d (idempotent)
            if type(child_module) == nn.Conv2d:  # Exact type match, not isinstance
                modules_to_replace.append((parent_module, child_name, child_module))

    # Second pass: replace each Conv2d with ScalableConv2d
    for parent_module, child_name, conv_module in modules_to_replace:
        # Create ScalableConv2d with same parameters
        scalable_conv = ScalableConv2d(
            in_channels=conv_module.in_channels,
            out_channels=conv_module.out_channels,
            kernel_size=conv_module.kernel_size,
            stride=conv_module.stride,
            padding=conv_module.padding,
            dilation=conv_module.dilation,
            groups=conv_module.groups,
            bias=(conv_module.bias is not None),
            padding_mode=conv_module.padding_mode
        )

        # Copy weights and bias
        with torch.no_grad():
            scalable_conv.conv.weight.data.copy_(conv_module.weight.data)
            if conv_module.bias is not None:
                scalable_conv.conv.bias.data.copy_(conv_module.bias.data)

        # Move to same device as original
        scalable_conv = scalable_conv.to(conv_module.weight.device)

        # Replace in parent module
        setattr(parent_module, child_name, scalable_conv)

    print(f"✅ Converted {len(modules_to_replace)} Conv2d layers to ScalableConv2d")

    return model