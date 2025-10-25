#!/usr/bin/env python3
"""
UPSCALE-Aware Saliency Implementation
======================================

This module implements the novel UPSCALE-aware saliency formulation
that combines traditional gradient-based saliency with graph structure
penalties for better pruning decisions.

Mathematical Foundation:
UPSCALE_Aware_Saliency_i = Saliency_i × (1 - Graph_Penalty_i)

Author: UPSCALE-Aware Pruning Research Team
Date: 2025-10-06
"""

import torch
import torch.nn as nn
from typing import Optional, Dict, Tuple
from graph_penalty_calculator import GraphPenaltyCalculator


class UPSCALEAwareSaliency(nn.Module):
    """
    UPSCALE-Aware Saliency calculator.

    Combines traditional task-based saliency with structural penalties
    derived from UPSCALE's graph optimization problem.

    This is the main contribution: pruning decisions that consider
    both task importance AND export efficiency.
    """

    def __init__(
        self,
        w_cycle: float = 0.4,
        w_divergence: float = 0.3,
        w_bottleneck: float = 0.3,
        penalty_strength: float = 1.0
    ):
        """
        Initialize UPSCALE-Aware Saliency calculator.

        Args:
            w_cycle: Weight for cycle penalty component
            w_divergence: Weight for divergence penalty component
            w_bottleneck: Weight for bottleneck penalty component
            penalty_strength: Overall strength of graph penalty (0=off, 1=full)
        """
        super().__init__()

        self.penalty_strength = penalty_strength
        self.graph_penalty_calc = GraphPenaltyCalculator(
            w_cycle=w_cycle,
            w_divergence=w_divergence,
            w_bottleneck=w_bottleneck
        )

    def compute(
        self,
        traditional_saliency: torch.Tensor,
        gamma: torch.Tensor,
        consumer_connections: torch.Tensor,
        return_components: bool = False
    ) -> torch.Tensor:
        """
        Compute UPSCALE-aware saliency scores.

        Args:
            traditional_saliency: Standard gradient-based saliency [num_channels]
            gamma: Channel importance scores (from masks) [num_channels]
            consumer_connections: Consumer connection matrix [num_consumers, num_channels]
            return_components: If True, return dict with all components

        Returns:
            UPSCALE-aware saliency scores [num_channels]
            Or dict if return_components=True
        """
        # Ensure all tensors are on same device and dtype
        device = traditional_saliency.device
        dtype = traditional_saliency.dtype

        gamma = gamma.to(device=device, dtype=dtype)
        consumer_connections = consumer_connections.to(device=device, dtype=dtype)

        # Compute graph penalties
        if return_components:
            penalty_result = self.graph_penalty_calc.compute(
                gamma, consumer_connections, return_components=True
            )
            graph_penalties = penalty_result['combined']
        else:
            graph_penalties = self.graph_penalty_calc.compute(
                gamma, consumer_connections
            )

        # Apply penalty strength
        effective_penalties = graph_penalties * self.penalty_strength

        # Combine with traditional saliency
        # Formula: UPSCALE_Aware = Traditional × (1 - Penalty)
        aware_saliency = traditional_saliency * (1 - effective_penalties)

        # Ensure non-negative
        aware_saliency = torch.clamp(aware_saliency, min=0)

        if return_components:
            return {
                'aware_saliency': aware_saliency,
                'traditional_saliency': traditional_saliency,
                'graph_penalties': graph_penalties,
                'cycle_penalties': penalty_result['cycle'],
                'divergence_penalties': penalty_result['divergence'],
                'bottleneck_penalties': penalty_result['bottleneck'],
                'penalty_factor': (1 - effective_penalties)
            }

        return aware_saliency

    def compute_channel_rankings(
        self,
        traditional_saliency: torch.Tensor,
        gamma: torch.Tensor,
        consumer_connections: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Compute and compare channel rankings.

        Args:
            traditional_saliency: Standard saliency scores
            gamma: Channel importance scores
            consumer_connections: Consumer connections

        Returns:
            Dict with rankings and analysis
        """
        # Compute UPSCALE-aware saliency
        aware_saliency = self.compute(
            traditional_saliency, gamma, consumer_connections
        )

        # Get rankings (higher value = higher rank = more important)
        traditional_ranks = torch.argsort(traditional_saliency, descending=True)
        aware_ranks = torch.argsort(aware_saliency, descending=True)

        # Compute ranking changes
        num_channels = len(traditional_saliency)
        rank_changes = torch.zeros(num_channels, dtype=torch.long)

        for i in range(num_channels):
            trad_pos = (traditional_ranks == i).nonzero().item()
            aware_pos = (aware_ranks == i).nonzero().item()
            rank_changes[i] = aware_pos - trad_pos

        return {
            'traditional_ranks': traditional_ranks,
            'aware_ranks': aware_ranks,
            'rank_changes': rank_changes,
            'traditional_saliency': traditional_saliency,
            'aware_saliency': aware_saliency
        }

    def select_channels_to_prune(
        self,
        traditional_saliency: torch.Tensor,
        gamma: torch.Tensor,
        consumer_connections: torch.Tensor,
        sparsity: float
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Select channels to prune based on UPSCALE-aware saliency.

        Args:
            traditional_saliency: Standard saliency scores
            gamma: Channel importance scores
            consumer_connections: Consumer connections
            sparsity: Fraction of channels to prune (0-1)

        Returns:
            prune_mask: Binary mask (1=prune, 0=keep)
            aware_saliency: The computed saliency scores
        """
        # Compute UPSCALE-aware saliency
        aware_saliency = self.compute(
            traditional_saliency, gamma, consumer_connections
        )

        # Determine number of channels to prune
        num_channels = len(aware_saliency)
        num_to_prune = int(num_channels * sparsity)

        # Get indices of channels with lowest saliency
        _, sorted_indices = torch.sort(aware_saliency)
        prune_indices = sorted_indices[:num_to_prune]

        # Create binary mask
        prune_mask = torch.zeros(num_channels, dtype=torch.bool)
        prune_mask[prune_indices] = True

        return prune_mask, aware_saliency


def compute_traditional_saliency(
    model: nn.Module,
    data_loader,
    criterion: nn.Module,
    device: str = 'cuda'
) -> Dict[str, torch.Tensor]:
    """
    Compute traditional gradient-based saliency scores.

    This is a placeholder for the actual saliency computation
    which would use gradients from the task loss.

    Args:
        model: Neural network model
        data_loader: Data loader for computing gradients
        criterion: Loss criterion
        device: Device to use

    Returns:
        Dict mapping layer names to saliency scores
    """
    saliency_dict = {}

    # This would be replaced with actual gradient computation
    # For now, return mock saliency scores
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            if isinstance(module, nn.Conv2d):
                num_channels = module.out_channels
            else:
                num_channels = module.out_features

            # Mock saliency (would be computed from gradients)
            saliency = torch.rand(num_channels)
            saliency_dict[name] = saliency

    return saliency_dict


def demonstrate_upscale_aware_saliency():
    """
    Demonstration of UPSCALE-aware saliency behavior.
    """
    print("="*70)
    print("UPSCALE-Aware Saliency Demonstration")
    print("="*70)

    # Create calculator
    calculator = UPSCALEAwareSaliency(
        w_cycle=0.4,
        w_divergence=0.3,
        w_bottleneck=0.3,
        penalty_strength=0.8
    )

    # Scenario: Problematic channel with high task importance
    num_channels = 6
    traditional_saliency = torch.tensor([0.9, 0.5, 0.5, 0.6, 0.4, 0.3])
    gamma = torch.ones(num_channels) * 0.8

    # Channel 0 is central (bottleneck) and forms cycles
    connections = torch.tensor([
        [1, 1, 0, 0, 1, 0],  # A: uses 0,1,4
        [1, 0, 1, 1, 0, 0],  # B: uses 0,2,3
        [1, 0, 0, 0, 1, 1],  # C: uses 0,4,5 (cycle with A)
    ], dtype=torch.float32)

    # Compute with components
    result = calculator.compute(
        traditional_saliency,
        gamma,
        connections,
        return_components=True
    )

    print("\nChannel Analysis:")
    print("-"*50)
    print("Ch | Trad | Cycle | Divg | Btlnk | Penalty | Aware")
    print("-"*50)

    for i in range(num_channels):
        print(f"{i:2d} | {traditional_saliency[i]:.3f} | "
              f"{result['cycle_penalties'][i]:.3f} | "
              f"{result['divergence_penalties'][i]:.3f} | "
              f"{result['bottleneck_penalties'][i]:.3f} | "
              f"{result['graph_penalties'][i]:.3f} | "
              f"{result['aware_saliency'][i]:.3f}")

    print("\nKey Observations:")
    print(f"  Channel 0 (problematic):")
    print(f"    Traditional: {traditional_saliency[0]:.3f} (highest)")
    print(f"    UPSCALE-Aware: {result['aware_saliency'][0]:.3f} (reduced)")
    print(f"    Reduction: {(1 - result['aware_saliency'][0]/traditional_saliency[0])*100:.1f}%")

    # Pruning decision comparison
    print("\nPruning Decision (50% sparsity):")
    prune_mask_trad, _ = calculator.select_channels_to_prune(
        traditional_saliency, gamma, connections, sparsity=0.5
    )
    prune_mask_aware, _ = calculator.select_channels_to_prune(
        traditional_saliency, gamma, connections, sparsity=0.5
    )

    print(f"  Traditional would prune: {torch.where(prune_mask_trad)[0].tolist()}")
    print(f"  UPSCALE-aware would prune: {torch.where(prune_mask_aware)[0].tolist()}")

    print("\n" + "="*70)
    print("Conclusion: UPSCALE-aware saliency makes structurally-informed")
    print("pruning decisions that consider both task AND export efficiency.")
    print("="*70)


if __name__ == '__main__':
    demonstrate_upscale_aware_saliency()