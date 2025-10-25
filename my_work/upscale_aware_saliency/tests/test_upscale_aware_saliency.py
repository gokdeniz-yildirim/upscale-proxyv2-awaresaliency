#!/usr/bin/env python3
"""
TDD Test Suite for UPSCALE-Aware Saliency
==========================================

Test-driven development for the novel UPSCALE-aware saliency formulation
that incorporates graph structure into channel importance evaluation.

Author: UPSCALE-Aware Pruning Research Team
Date: 2025-10-06
"""

import unittest
import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, Dict, List
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))


class TestGraphPenaltyComponents(unittest.TestCase):
    """Test individual graph penalty components."""

    def setUp(self):
        """Set up test fixtures."""
        self.device = 'cpu'
        self.epsilon = 1e-8

    def create_cycle_scenario(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Create a scenario with a clear cycle: A→B→C→A.

        Returns:
            gamma: Channel importance [6]
            connections: Consumer connections [3, 6] forming a cycle
        """
        gamma = torch.ones(6) * 0.8

        # Cycle pattern: each consumer shares with next, last with first
        connections = torch.tensor([
            [1, 1, 0, 0, 1, 0],  # A: uses 0,1,4 (shares 4 with C)
            [0, 1, 1, 1, 0, 0],  # B: uses 1,2,3 (shares 1 with A)
            [0, 0, 0, 1, 1, 1],  # C: uses 3,4,5 (shares 3 with B, 4 with A)
        ], dtype=torch.float32)

        return gamma, connections

    def create_divergent_scenario(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Create a scenario with divergent consumers (spread out).

        Returns:
            gamma: Channel importance [8]
            connections: Consumers far apart in graph
        """
        gamma = torch.ones(8) * 0.8

        # Divergent: channel 0 used by consumers far apart
        connections = torch.tensor([
            [1, 1, 0, 0, 0, 0, 0, 0],  # A: uses 0,1
            [0, 0, 1, 1, 0, 0, 0, 0],  # B: uses 2,3 (no connection to A)
            [0, 0, 0, 0, 1, 1, 0, 0],  # C: uses 4,5 (no connection to A,B)
            [1, 0, 0, 0, 0, 0, 1, 1],  # D: uses 0,6,7 (shares 0 with A only)
        ], dtype=torch.float32)

        return gamma, connections

    def create_bottleneck_scenario(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Create a scenario with a clear bottleneck channel.

        Returns:
            gamma: Channel importance [5]
            connections: Star pattern with central bottleneck
        """
        gamma = torch.ones(5) * 0.8

        # Bottleneck: channel 0 is central to all consumers
        connections = torch.tensor([
            [1, 1, 0, 0, 0],  # A: uses 0,1
            [1, 0, 1, 0, 0],  # B: uses 0,2
            [1, 0, 0, 1, 0],  # C: uses 0,3
            [1, 0, 0, 0, 1],  # D: uses 0,4
        ], dtype=torch.float32)

        return gamma, connections

    def test_cycle_penalty_computation(self):
        """Test that cycle penalty correctly identifies cycle-breaking channels."""
        from graph_penalty_calculator import CyclePenaltyCalculator

        calculator = CyclePenaltyCalculator()
        gamma, connections = self.create_cycle_scenario()

        # Compute cycle penalties for all channels
        penalties = calculator.compute(gamma, connections)

        # Check shape
        self.assertEqual(penalties.shape, gamma.shape)

        # Channels involved in cycle (1, 3, 4) should have higher penalties
        # Channel 1: shared by A and B
        # Channel 3: shared by B and C
        # Channel 4: shared by C and A (closes the cycle)

        print(f"\nCycle Penalties:")
        for i, penalty in enumerate(penalties):
            print(f"  Channel {i}: {penalty.item():.4f}")

        # Channel 4 should have highest penalty (closes the cycle)
        self.assertGreater(penalties[4].item(), penalties[0].item(),
                          "Cycle-closing channel should have higher penalty")

    def test_divergence_penalty_computation(self):
        """Test that divergence penalty identifies spread-out consumers."""
        from graph_penalty_calculator import DivergencePenaltyCalculator

        calculator = DivergencePenaltyCalculator()
        gamma, connections = self.create_divergent_scenario()

        # Compute divergence penalties
        penalties = calculator.compute(gamma, connections)

        # Check shape
        self.assertEqual(penalties.shape, gamma.shape)

        print(f"\nDivergence Penalties:")
        for i, penalty in enumerate(penalties):
            print(f"  Channel {i}: {penalty.item():.4f}")

        # Channel 0 (used by A and D, which are far apart) should have high penalty
        self.assertGreater(penalties[0].item(), penalties[1].item(),
                          "Channel used by distant consumers should have higher penalty")

    def test_bottleneck_penalty_computation(self):
        """Test that bottleneck penalty identifies critical path channels."""
        from graph_penalty_calculator import BottleneckPenaltyCalculator

        calculator = BottleneckPenaltyCalculator()
        gamma, connections = self.create_bottleneck_scenario()

        # Compute bottleneck penalties
        penalties = calculator.compute(gamma, connections)

        # Check shape
        self.assertEqual(penalties.shape, gamma.shape)

        print(f"\nBottleneck Penalties:")
        for i, penalty in enumerate(penalties):
            print(f"  Channel {i}: {penalty.item():.4f}")

        # Channel 0 (central bottleneck) should have highest penalty
        max_penalty_idx = torch.argmax(penalties).item()
        self.assertEqual(max_penalty_idx, 0,
                        "Central bottleneck channel should have highest penalty")

    def test_combined_graph_penalty(self):
        """Test the combined graph penalty calculation."""
        from graph_penalty_calculator import GraphPenaltyCalculator

        calculator = GraphPenaltyCalculator(
            w_cycle=0.4,
            w_divergence=0.3,
            w_bottleneck=0.3
        )

        gamma, connections = self.create_cycle_scenario()

        # Compute combined penalties
        penalties = calculator.compute(gamma, connections)

        # Check shape and range
        self.assertEqual(penalties.shape, gamma.shape)
        self.assertTrue(torch.all(penalties >= 0))
        self.assertTrue(torch.all(penalties <= 1))

        print(f"\nCombined Graph Penalties:")
        for i, penalty in enumerate(penalties):
            print(f"  Channel {i}: {penalty.item():.4f}")


class TestUPSCALEAwareSaliency(unittest.TestCase):
    """Test the complete UPSCALE-aware saliency implementation."""

    def setUp(self):
        """Set up test fixtures."""
        self.device = 'cpu'

    def create_mock_saliency(self, num_channels: int, pattern: str = 'uniform') -> torch.Tensor:
        """Create mock traditional saliency scores."""
        if pattern == 'uniform':
            return torch.ones(num_channels) * 0.5
        elif pattern == 'random':
            return torch.rand(num_channels)
        elif pattern == 'sparse':
            saliency = torch.zeros(num_channels)
            saliency[::2] = 1.0
            return saliency
        else:
            raise ValueError(f"Unknown pattern: {pattern}")

    def test_upscale_aware_saliency_computation(self):
        """Test the complete UPSCALE-aware saliency computation."""
        from upscale_aware_saliency import UPSCALEAwareSaliency

        calculator = UPSCALEAwareSaliency()

        # Create test scenario
        num_channels = 6
        traditional_saliency = self.create_mock_saliency(num_channels, 'uniform')
        gamma = torch.ones(num_channels) * 0.8

        # Cycle scenario connections
        connections = torch.tensor([
            [1, 1, 0, 0, 1, 0],
            [0, 1, 1, 1, 0, 0],
            [0, 0, 0, 1, 1, 1],
        ], dtype=torch.float32)

        # Compute UPSCALE-aware saliency
        aware_saliency = calculator.compute(
            traditional_saliency,
            gamma,
            connections
        )

        # Check shape
        self.assertEqual(aware_saliency.shape, traditional_saliency.shape)

        # UPSCALE-aware should modify traditional saliency
        self.assertFalse(torch.allclose(aware_saliency, traditional_saliency))

        print(f"\nSaliency Comparison:")
        for i in range(num_channels):
            print(f"  Channel {i}: Traditional={traditional_saliency[i]:.4f}, "
                  f"UPSCALE-Aware={aware_saliency[i]:.4f}")

    def test_saliency_with_no_penalty(self):
        """Test that saliency is unchanged when graph penalties are zero."""
        from upscale_aware_saliency import UPSCALEAwareSaliency

        # Create calculator with zero weights (no penalties)
        calculator = UPSCALEAwareSaliency(
            w_cycle=0.0,
            w_divergence=0.0,
            w_bottleneck=0.0
        )

        traditional_saliency = torch.tensor([0.5, 0.6, 0.7, 0.8])
        gamma = torch.ones(4) * 0.8
        connections = torch.eye(4)  # No connections between consumers

        aware_saliency = calculator.compute(
            traditional_saliency,
            gamma,
            connections
        )

        # Should be identical when penalties are zero
        self.assertTrue(torch.allclose(aware_saliency, traditional_saliency))

    def test_gradient_flow(self):
        """Test that gradients flow through the UPSCALE-aware saliency."""
        from upscale_aware_saliency import UPSCALEAwareSaliency

        calculator = UPSCALEAwareSaliency()

        # Create inputs with gradient tracking
        traditional_saliency = torch.rand(4, requires_grad=True)
        gamma = torch.rand(4, requires_grad=True)
        connections = torch.rand(3, 4)

        # Compute and backward
        aware_saliency = calculator.compute(
            traditional_saliency,
            gamma,
            connections
        )

        loss = aware_saliency.sum()
        loss.backward()

        # Check gradients exist
        self.assertIsNotNone(traditional_saliency.grad)
        self.assertIsNotNone(gamma.grad)

        print(f"\nGradient norms:")
        print(f"  Traditional saliency grad: {traditional_saliency.grad.norm():.4f}")
        print(f"  Gamma grad: {gamma.grad.norm():.4f}")

    def test_improvement_over_traditional(self):
        """Test that UPSCALE-aware saliency makes better pruning decisions."""
        from upscale_aware_saliency import UPSCALEAwareSaliency

        calculator = UPSCALEAwareSaliency()

        # Scenario: Channel 0 has high task importance but causes cycles
        # Channel 3 has medium task importance but is structurally clean
        traditional_saliency = torch.tensor([0.9, 0.5, 0.5, 0.6, 0.4, 0.4])
        gamma = torch.ones(6) * 0.8

        # Connections where channel 0 is problematic (cycle-forming)
        connections = torch.tensor([
            [1, 1, 0, 0, 1, 0],  # A uses 0,1,4
            [1, 0, 1, 1, 0, 0],  # B uses 0,2,3
            [1, 0, 0, 0, 1, 1],  # C uses 0,4,5 (forms cycle with A)
        ], dtype=torch.float32)

        aware_saliency = calculator.compute(
            traditional_saliency,
            gamma,
            connections
        )

        print(f"\nPruning Decision Comparison:")
        print(f"  Channel 0 (high task, bad structure):")
        print(f"    Traditional: {traditional_saliency[0]:.4f}")
        print(f"    UPSCALE-Aware: {aware_saliency[0]:.4f}")
        print(f"  Channel 3 (medium task, good structure):")
        print(f"    Traditional: {traditional_saliency[3]:.4f}")
        print(f"    UPSCALE-Aware: {aware_saliency[3]:.4f}")

        # UPSCALE-aware should reduce importance of problematic channel 0
        reduction_ratio = aware_saliency[0] / traditional_saliency[0]
        self.assertLess(reduction_ratio, 0.9,
                       "Problematic channel should be penalized")


class TestIntegrationScenarios(unittest.TestCase):
    """Test complete scenarios with real-like network patterns."""

    def test_densenet_like_pattern(self):
        """Test with DenseNet-like concatenation pattern."""
        from upscale_aware_saliency import UPSCALEAwareSaliency

        calculator = UPSCALEAwareSaliency()

        # DenseNet has many skip connections and concatenations
        # This creates complex consumer dependencies
        num_channels = 12
        traditional_saliency = torch.rand(num_channels)
        gamma = torch.ones(num_channels) * 0.8

        # Dense connections: later layers use many earlier channels
        connections = torch.zeros(4, num_channels)
        connections[0, :3] = 1    # Layer 1 uses first 3 channels
        connections[1, :6] = 1    # Layer 2 uses first 6 (concat)
        connections[2, :9] = 1    # Layer 3 uses first 9 (concat)
        connections[3, :12] = 1   # Layer 4 uses all (concat)

        aware_saliency = calculator.compute(
            traditional_saliency,
            gamma,
            connections
        )

        print(f"\nDenseNet-like Pattern Analysis:")
        print(f"  Average traditional saliency: {traditional_saliency.mean():.4f}")
        print(f"  Average UPSCALE-aware saliency: {aware_saliency.mean():.4f}")

        # Early channels (used by many layers) should be preserved
        early_avg = aware_saliency[:3].mean()
        late_avg = aware_saliency[-3:].mean()
        print(f"  Early channels avg: {early_avg:.4f}")
        print(f"  Late channels avg: {late_avg:.4f}")


if __name__ == '__main__':
    # Run tests with verbose output
    unittest.main(verbosity=2)