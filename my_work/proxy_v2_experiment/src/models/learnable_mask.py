"""
Learnable Input Channel Masking with Binary Concrete Distribution

This module implements differentiable channel masking that enables end-to-end
optimization of pruning decisions through gradient-based learning.

Key Features:
- Binary Concrete distribution for continuous relaxation of discrete masks
- Soft masks during training (gradient flow)
- Hard masks during inference (actual pruning)
- Temperature-controlled sharpness
- Full gradient flow to learnable logits

Mathematical Foundation:
--------------------
Binary Concrete distribution (Maddison et al., 2016):

Training (soft):
    u ~ Uniform(0, 1)
    z = sigmoid((logit + log(u) - log(1-u)) / temperature)

Inference (hard):
    z = 1 if sigmoid(logit) > 0.5 else 0

References:
- Maddison et al. "The Concrete Distribution: A Continuous Relaxation of Discrete Random Variables" (2016)
- Jang et al. "Categorical Reparameterization with Gumbel-Softmax" (2016)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LearnableMask(nn.Module):
    """
    Learnable binary mask using Binary Concrete distribution.

    This module learns which input channels to keep/prune through
    gradient-based optimization. During training, it produces soft
    (continuous) masks for gradient flow. During inference, it
    produces hard (binary) masks for actual pruning.

    Args:
        num_channels: Number of input channels to mask
        temperature: Temperature for Binary Concrete distribution
                    Lower -> sharper masks (closer to 0/1)
                    Higher -> softer masks (more gradual)
                    Default: 0.5
        init_logit: Initial value for logits (default: 2.0 -> 88% prob)

    Attributes:
        logits: Learnable parameters (num_channels,) controlling mask probabilities
        temperature: Temperature parameter for Binary Concrete sampling
        eps: Small constant for numerical stability

    Example:
        >>> mask = LearnableMask(num_channels=64, temperature=0.5)
        >>> mask.train()
        >>> input = torch.randn(2, 64, 32, 32)  # (batch, channels, H, W)
        >>> output = mask(input)  # Apply soft mask
        >>> loss = some_task_loss(output)
        >>> loss.backward()  # Gradients flow to mask.logits
        >>>
        >>> mask.eval()
        >>> output = mask(input)  # Apply hard binary mask
    """

    def __init__(
        self,
        num_channels: int,
        temperature: float = 0.5,
        init_logit: float = 2.0
    ):
        """
        Initialize learnable mask.

        Args:
            num_channels: Number of input channels to mask
            temperature: Temperature for Binary Concrete (default: 0.5)
            init_logit: Initial logit value (default: 2.0 -> 88% probability)
                       NOTE: Using 0.0 causes activation shrinkage (sigmoid(0)=0.5)
                             through multiple masked layers, leading to model collapse.
                             Using 2.0 prevents this (sigmoid(2)≈0.88) while allowing
                             pruning to decrease to ~0.05 (95% sparsity).
        """
        super(LearnableMask, self).__init__()

        self.num_channels = num_channels
        self.temperature = temperature
        self.eps = 1e-8  # For numerical stability

        # Learnable logits (one per channel)
        # Initialized to init_logit (default 2.0 -> sigmoid(2) ≈ 0.88 probability)
        # NOTE: 0.0 initialization causes model collapse due to 0.5^N shrinkage
        #       through N masked layers. Using 2.0 prevents this.
        self.logits = nn.Parameter(
            torch.ones(num_channels) * init_logit,
            requires_grad=True
        )

    def sample_mask(self) -> torch.Tensor:
        """
        Sample mask using Binary Concrete distribution.

        Training mode (self.training=True):
            Produces soft/continuous masks in (0, 1) using Binary Concrete
            z = sigmoid((logit + noise) / temperature)
            where noise = log(u) - log(1-u), u ~ Uniform(0,1)

        Inference mode (self.training=False):
            Produces hard/binary masks {0, 1} via thresholding
            z = 1 if sigmoid(logit) > 0.5 else 0

        Returns:
            Mask tensor of shape (num_channels,) with values in (0, 1)

        Note:
            In training mode, returned tensor requires gradients for backprop.
            In inference mode, returned tensor is detached (no gradients needed).
        """
        if self.training:
            # Binary Concrete sampling (soft/continuous)
            # Sample u ~ Uniform(0, 1)
            u = torch.rand_like(self.logits)

            # Compute Gumbel noise: log(u) - log(1-u)
            # Add eps for numerical stability
            logit_noise = torch.log(u + self.eps) - torch.log(1.0 - u + self.eps)

            # Apply Binary Concrete transformation
            # z = sigmoid((logit + noise) / temperature)
            soft_mask = torch.sigmoid((self.logits + logit_noise) / self.temperature)

            return soft_mask

        else:
            # Hard thresholding (binary)
            # z = 1 if sigmoid(logit) > 0.5 else 0
            probs = torch.sigmoid(self.logits)
            hard_mask = (probs > 0.5).float()

            return hard_mask.detach()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply mask to input tensor.

        Args:
            x: Input tensor of shape (batch, channels, height, width)

        Returns:
            Masked output of same shape as input

        Raises:
            ValueError: If input channel dimension doesn't match num_channels
        """
        if x.size(1) != self.num_channels:
            raise ValueError(
                f"Input has {x.size(1)} channels, but mask expects {self.num_channels}"
            )

        # Sample mask: (num_channels,)
        mask = self.sample_mask()

        # Reshape for broadcasting: (1, num_channels, 1, 1)
        mask = mask.view(1, self.num_channels, 1, 1)

        # Apply mask via element-wise multiplication
        # Broadcasting handles batch and spatial dimensions
        output = x * mask

        return output

    def get_mask_probabilities(self) -> torch.Tensor:
        """
        Get current mask probabilities from logits.

        Returns probability that each channel will be kept (not pruned).
        Useful for monitoring mask sparsity during training.

        Returns:
            Probability tensor of shape (num_channels,) with values in (0, 1)

        Example:
            >>> mask = LearnableMask(64)
            >>> probs = mask.get_mask_probabilities()
            >>> sparsity = (probs < 0.5).float().mean()  # Fraction of channels pruned
            >>> print(f"Current sparsity: {sparsity.item():.2%}")
        """
        probs = torch.sigmoid(self.logits)
        return probs.detach()

    def get_sparsity(self) -> float:
        """
        Get current sparsity (fraction of channels that would be pruned).

        Returns:
            Sparsity value in [0, 1] where:
            0.0 = no pruning (all channels kept)
            1.0 = full pruning (all channels removed)
        """
        probs = self.get_mask_probabilities()
        sparsity = (probs < 0.5).float().mean().item()
        return sparsity

    def extra_repr(self) -> str:
        """String representation for module printing."""
        return (
            f"num_channels={self.num_channels}, "
            f"temperature={self.temperature}, "
            f"sparsity={self.get_sparsity():.2%}"
        )