#!/usr/bin/env python3
"""
Proxy V1: Channel Intersection Entropy Implementation
======================================================

This module implements the Channel Intersection Entropy proxy metric,
which uses information theory to estimate UPSCALE reordering difficulty.

Mathematical Foundation:
- Based on Shannon entropy of channel usage patterns
- Higher entropy = more diverse usage = harder reordering
- Indirect correlation with actual UPSCALE cost

Author: UPSCALE-Aware Pruning Research Team
Date: 2025-10-06
"""

import torch
import torch.nn as nn
from typing import Optional


class ChannelEntropyProxy(nn.Module):
    """
    Channel Intersection Entropy proxy for UPSCALE-aware pruning.

    This metric measures the entropy of channel usage patterns across consumers.
    It provides an indirect estimate of reordering difficulty based on the
    diversity of channel usage.

    Attributes:
        epsilon: Small constant for numerical stability (default: 1e-8)
    """

    def __init__(self, epsilon: float = 1e-8):
        """
        Initialize Channel Entropy Proxy.

        Args:
            epsilon: Small constant for numerical stability
        """
        super().__init__()
        self.epsilon = epsilon

    def forward(
        self,
        gamma: torch.Tensor,
        consumer_connections: torch.Tensor
    ) -> torch.Tensor:
        """
        Calculate Channel Intersection Entropy.

        Mathematical formulation:
        1. w_i = Σ_j consumer_connections[j, i] (channel usage weights)
        2. p_i(γ) = (γ_i * w_i) / Σ_k (γ_k * w_k) (soft usage probabilities)
        3. H(γ) = -Σ_i p_i(γ) · log(p_i(γ) + ε) (Shannon entropy)

        Args:
            gamma: Channel importance scores, shape [num_channels]
                   Values should be in [0, 1] range
            consumer_connections: Binary matrix indicating channel-consumer relationships
                                 Shape: [num_consumers, num_channels]
                                 consumer_connections[j, i] = 1 if consumer j uses channel i

        Returns:
            Entropy value (scalar tensor), higher values indicate harder reordering

        Example:
            >>> proxy = ChannelEntropyProxy()
            >>> gamma = torch.tensor([0.8, 0.8, 0.8, 0.8])
            >>> connections = torch.tensor([[1, 1, 0, 0],
            ...                            [0, 1, 1, 0],
            ...                            [0, 0, 1, 1]])
            >>> entropy = proxy(gamma, connections)
            >>> print(f"Entropy: {entropy.item():.4f}")
        """
        # Ensure inputs are float tensors
        gamma = gamma.float()
        consumer_connections = consumer_connections.float()

        # Step 1: Calculate channel usage weights
        # w_i = how many consumers use channel i
        channel_usage_weights = torch.sum(consumer_connections, dim=0)

        # Step 2: Calculate "soft" channel usage
        # This modulates usage by channel importance
        soft_channel_usage = gamma * channel_usage_weights

        # Step 3: Normalize to get probability distribution
        total_soft_usage = torch.sum(soft_channel_usage) + self.epsilon
        probabilities = soft_channel_usage / total_soft_usage

        # Step 4: Calculate Shannon entropy
        # Only compute for positive probabilities to avoid log(0)
        positive_mask = probabilities > 0
        positive_probs = probabilities[positive_mask]

        if positive_probs.numel() > 0:
            # H = -Σ p_i · log(p_i)
            entropy = -torch.sum(
                positive_probs * torch.log(positive_probs + self.epsilon)
            )
        else:
            # If no positive probabilities, entropy is 0
            entropy = torch.tensor(0.0, dtype=gamma.dtype, device=gamma.device,
                                  requires_grad=True)

        return entropy

    def analyze_distribution(
        self,
        gamma: torch.Tensor,
        consumer_connections: torch.Tensor
    ) -> dict:
        """
        Analyze the channel usage distribution for debugging.

        Args:
            gamma: Channel importance scores
            consumer_connections: Consumer connection matrix

        Returns:
            Dictionary with analysis metrics
        """
        with torch.no_grad():
            # Get channel usage weights
            channel_usage_weights = torch.sum(consumer_connections, dim=0)

            # Get probability distribution
            soft_channel_usage = gamma * channel_usage_weights
            total_soft_usage = torch.sum(soft_channel_usage) + self.epsilon
            probabilities = soft_channel_usage / total_soft_usage

            # Calculate entropy
            entropy = self.forward(gamma, consumer_connections)

            # Calculate additional metrics
            max_entropy = torch.log(torch.tensor(len(gamma), dtype=torch.float32))
            normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0

            return {
                'entropy': entropy.item(),
                'max_possible_entropy': max_entropy.item(),
                'normalized_entropy': normalized_entropy.item(),
                'mean_probability': probabilities.mean().item(),
                'std_probability': probabilities.std().item(),
                'num_active_channels': (probabilities > 0.01).sum().item(),
                'channel_usage_weights': channel_usage_weights.tolist(),
                'probabilities': probabilities.tolist()
            }


class NormalizedChannelEntropyProxy(ChannelEntropyProxy):
    """
    Normalized version of Channel Entropy Proxy.

    This version normalizes the entropy by the maximum possible entropy
    for the given number of channels, providing a value in [0, 1].
    """

    def forward(
        self,
        gamma: torch.Tensor,
        consumer_connections: torch.Tensor
    ) -> torch.Tensor:
        """
        Calculate normalized Channel Intersection Entropy.

        Args:
            gamma: Channel importance scores
            consumer_connections: Consumer connection matrix

        Returns:
            Normalized entropy in [0, 1], where 1 indicates maximum diversity
        """
        # Get base entropy
        entropy = super().forward(gamma, consumer_connections)

        # Calculate maximum possible entropy (uniform distribution)
        num_channels = len(gamma)
        max_entropy = torch.log(torch.tensor(num_channels, dtype=torch.float32,
                                            device=gamma.device))

        # Normalize
        if max_entropy > 0:
            normalized_entropy = entropy / max_entropy
        else:
            normalized_entropy = torch.tensor(0.0, dtype=gamma.dtype,
                                            device=gamma.device,
                                            requires_grad=True)

        return normalized_entropy


def compare_entropy_scenarios():
    """
    Demonstration function to show how entropy behaves in different scenarios.
    """
    proxy = ChannelEntropyProxy()

    print("="*60)
    print("Channel Entropy Proxy (V1) Behavior Analysis")
    print("="*60)

    # Scenario 1: Uniform usage (low entropy)
    print("\n1. Uniform Usage Pattern (Easy for UPSCALE):")
    gamma_uniform = torch.ones(4) * 0.8
    connections_uniform = torch.tensor([
        [1, 1, 1, 1],  # All consumers use all channels
        [1, 1, 1, 1],
        [1, 1, 1, 1],
    ], dtype=torch.float32)
    entropy_uniform = proxy(gamma_uniform, connections_uniform)
    print(f"   Entropy: {entropy_uniform.item():.4f} (low - easy reordering)")

    # Scenario 2: Diverse usage (high entropy)
    print("\n2. Diverse Usage Pattern (Hard for UPSCALE):")
    gamma_diverse = torch.ones(6) * 0.8
    connections_diverse = torch.tensor([
        [1, 0, 0, 1, 0, 0],  # Each consumer uses different channels
        [0, 1, 0, 0, 1, 0],
        [0, 0, 1, 0, 0, 1],
    ], dtype=torch.float32)
    entropy_diverse = proxy(gamma_diverse, connections_diverse)
    print(f"   Entropy: {entropy_diverse.item():.4f} (high - hard reordering)")

    # Scenario 3: Partial overlap (medium entropy)
    print("\n3. Partial Overlap Pattern (Medium difficulty):")
    gamma_partial = torch.ones(4) * 0.8
    connections_partial = torch.tensor([
        [1, 1, 0, 0],  # Some sharing between consumers
        [0, 1, 1, 0],
        [0, 0, 1, 1],
    ], dtype=torch.float32)
    entropy_partial = proxy(gamma_partial, connections_partial)
    print(f"   Entropy: {entropy_partial.item():.4f} (medium)")

    print("\n" + "="*60)
    print("Key Insight: Entropy measures diversity, not structure!")
    print("It cannot distinguish between different graph topologies.")
    print("="*60)


if __name__ == '__main__':
    # Run demonstration
    compare_entropy_scenarios()

    # Test gradient flow
    print("\nTesting gradient flow...")
    proxy = ChannelEntropyProxy()
    gamma = torch.rand(4, requires_grad=True)
    connections = torch.rand(3, 4) > 0.5
    loss = proxy(gamma, connections.float())
    loss.backward()
    print(f"Gradient norm: {gamma.grad.norm().item():.4f}")
    print("✓ Gradient flow works correctly")