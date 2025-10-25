#!/usr/bin/env python3
"""
TDD Test Suite for Proxy V1 vs V2 Comparison
=============================================

This test suite validates the theoretical predictions about V1 (Channel Entropy)
and V2 (Path Cost) proxy metrics through controlled scenarios.

Test-Driven Development approach: Tests written BEFORE implementation.

Author: UPSCALE-Aware Pruning Research Team
Date: 2025-10-06
"""

import unittest
import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, Dict
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))


class TestProxyComparison(unittest.TestCase):
    """Test suite comparing V1 and V2 proxy metrics."""

    def setUp(self):
        """Set up test fixtures."""
        self.device = 'cpu'
        self.epsilon = 1e-8

    def create_mock_gamma(self, num_channels: int, pattern: str = 'uniform') -> torch.Tensor:
        """
        Create mock channel importance scores (gamma).

        Args:
            num_channels: Number of channels
            pattern: 'uniform', 'sparse', 'dense', 'random'

        Returns:
            Gamma tensor with values in [0, 1]
        """
        if pattern == 'uniform':
            gamma = torch.ones(num_channels) * 0.8
        elif pattern == 'sparse':
            gamma = torch.zeros(num_channels)
            gamma[::3] = 1.0  # Every 3rd channel is important
        elif pattern == 'dense':
            gamma = torch.ones(num_channels) * 0.95
        elif pattern == 'random':
            gamma = torch.rand(num_channels)
        else:
            raise ValueError(f"Unknown pattern: {pattern}")

        return gamma.requires_grad_(True)

    def create_linear_chain_scenario(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Create Test 1: Linear Chain (A→B→C).

        Consumers form a simple sequential dependency.
        Expected: V2 should identify this as easy (low cost).

        Returns:
            gamma: Channel importance scores [4]
            connections: Consumer connections [3, 4]
        """
        # 4 channels, 3 consumers
        gamma = self.create_mock_gamma(4, 'uniform')

        # Linear chain pattern: each consumer shares one channel with next
        connections = torch.tensor([
            [1, 1, 0, 0],  # Consumer A uses channels 0, 1
            [0, 1, 1, 0],  # Consumer B uses channels 1, 2 (shares 1 with A)
            [0, 0, 1, 1],  # Consumer C uses channels 2, 3 (shares 2 with B)
        ], dtype=torch.float32)

        return gamma, connections

    def create_disjoint_groups_scenario(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Create Test 2: Disjoint Groups.

        Consumers have no shared channels at all.
        Expected: V2 should identify maximum difficulty (no edge benefits).

        Returns:
            gamma: Channel importance scores [6]
            connections: Consumer connections [3, 6]
        """
        # 6 channels, 3 consumers
        gamma = self.create_mock_gamma(6, 'uniform')

        # Disjoint groups: no sharing between consumers
        connections = torch.tensor([
            [1, 1, 0, 0, 0, 0],  # Consumer A uses channels 0, 1
            [0, 0, 1, 1, 0, 0],  # Consumer B uses channels 2, 3
            [0, 0, 0, 0, 1, 1],  # Consumer C uses channels 4, 5
        ], dtype=torch.float32)

        return gamma, connections

    def create_complex_cycle_scenario(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Create Test 3: Complex Cycle (A→B→C→A).

        Consumers form a cyclic dependency pattern.
        Expected: V2 should identify as hardest (no valid acyclic path).

        Returns:
            gamma: Channel importance scores [6]
            connections: Consumer connections [3, 6]
        """
        # 6 channels, 3 consumers
        gamma = self.create_mock_gamma(6, 'uniform')

        # Cyclic pattern: A→B, B→C, C→A
        connections = torch.tensor([
            [1, 1, 0, 0, 1, 0],  # Consumer A uses 0, 1, 4 (shares 4 with C)
            [0, 1, 1, 1, 0, 0],  # Consumer B uses 1, 2, 3 (shares 1 with A)
            [0, 0, 0, 1, 1, 1],  # Consumer C uses 3, 4, 5 (shares 3 with B)
        ], dtype=torch.float32)

        return gamma, connections

    def test_v1_entropy_implementation(self):
        """Test that V1 (Channel Entropy) is correctly implemented."""
        from proxy_v1_implementation import ChannelEntropyProxy

        proxy = ChannelEntropyProxy()
        gamma, connections = self.create_linear_chain_scenario()

        # Test forward pass
        entropy = proxy(gamma, connections)
        self.assertIsInstance(entropy, torch.Tensor)
        self.assertEqual(entropy.shape, ())  # Scalar
        self.assertGreater(entropy.item(), 0)  # Entropy should be positive

        # Test gradient flow
        entropy.backward()
        self.assertIsNotNone(gamma.grad)
        self.assertEqual(gamma.grad.shape, gamma.shape)

    def test_v2_path_cost_implementation(self):
        """Test that V2 (Path Cost) is correctly implemented."""
        from proxy_v2_implementation import PathCostProxy

        proxy = PathCostProxy()
        gamma, connections = self.create_linear_chain_scenario()

        # Test forward pass
        path_cost = proxy(gamma, connections)
        self.assertIsInstance(path_cost, torch.Tensor)
        self.assertEqual(path_cost.shape, ())  # Scalar

        # Path cost can be negative (we minimize negative of MRAP objective)
        # No constraint on sign

        # Test gradient flow
        path_cost.backward()
        self.assertIsNotNone(gamma.grad)
        self.assertEqual(gamma.grad.shape, gamma.shape)

    def test_scenario_1_linear_chain(self):
        """
        Test Scenario 1: Linear Chain.

        V2 should identify this as easy (low difficulty).
        V1 might show moderate entropy.
        """
        from proxy_v1_implementation import ChannelEntropyProxy
        from proxy_v2_implementation import PathCostProxy

        v1_proxy = ChannelEntropyProxy()
        v2_proxy = PathCostProxy()

        gamma, connections = self.create_linear_chain_scenario()

        # Calculate both metrics
        v1_entropy = v1_proxy(gamma, connections)
        v2_cost = v2_proxy(gamma, connections)

        print(f"\nLinear Chain Scenario:")
        print(f"  V1 Entropy: {v1_entropy.item():.4f}")
        print(f"  V2 Path Cost: {v2_cost.item():.4f}")

        # V2 should show relatively low cost (easy reordering)
        # We'll validate the relative ordering across scenarios

    def test_scenario_2_disjoint_groups(self):
        """
        Test Scenario 2: Disjoint Groups.

        V2 should identify maximum difficulty (no edge benefits).
        V1 might show high entropy.
        """
        from proxy_v1_implementation import ChannelEntropyProxy
        from proxy_v2_implementation import PathCostProxy

        v1_proxy = ChannelEntropyProxy()
        v2_proxy = PathCostProxy()

        gamma, connections = self.create_disjoint_groups_scenario()

        # Calculate both metrics
        v1_entropy = v1_proxy(gamma, connections)
        v2_cost = v2_proxy(gamma, connections)

        print(f"\nDisjoint Groups Scenario:")
        print(f"  V1 Entropy: {v1_entropy.item():.4f}")
        print(f"  V2 Path Cost: {v2_cost.item():.4f}")

        # V2 should show high cost (hard reordering due to no sharing)

    def test_scenario_3_complex_cycle(self):
        """
        Test Scenario 3: Complex Cycle.

        V2 should identify as hardest (cycle makes MRAP infeasible).
        V1 cannot detect the cycle structure.
        """
        from proxy_v1_implementation import ChannelEntropyProxy
        from proxy_v2_implementation import PathCostProxy

        v1_proxy = ChannelEntropyProxy()
        v2_proxy = PathCostProxy()

        gamma, connections = self.create_complex_cycle_scenario()

        # Calculate both metrics
        v1_entropy = v1_proxy(gamma, connections)
        v2_cost = v2_proxy(gamma, connections)

        print(f"\nComplex Cycle Scenario:")
        print(f"  V1 Entropy: {v1_entropy.item():.4f}")
        print(f"  V2 Path Cost: {v2_cost.item():.4f}")

        # V2 should show very high cost (hardest due to cycle)

    def test_v2_correctly_orders_difficulty(self):
        """
        Test that V2 correctly orders scenarios by difficulty.

        Expected: Linear Chain < Disjoint < Cycle
        """
        from proxy_v2_implementation import PathCostProxy

        v2_proxy = PathCostProxy()

        # Get costs for all scenarios
        gamma_linear, conn_linear = self.create_linear_chain_scenario()
        gamma_disjoint, conn_disjoint = self.create_disjoint_groups_scenario()
        gamma_cycle, conn_cycle = self.create_complex_cycle_scenario()

        cost_linear = v2_proxy(gamma_linear, conn_linear).item()
        cost_disjoint = v2_proxy(gamma_disjoint, conn_disjoint).item()
        cost_cycle = v2_proxy(gamma_cycle, conn_cycle).item()

        # Since we minimize negative path cost, higher difficulty = higher loss value
        # Therefore: cost_linear < cost_disjoint < cost_cycle
        self.assertLess(cost_linear, cost_disjoint,
                       "Linear chain should be easier than disjoint groups")
        self.assertLess(cost_disjoint, cost_cycle,
                       "Disjoint groups should be easier than cycle")

        print(f"\nDifficulty Ordering (V2 Path Cost):")
        print(f"  Linear Chain: {cost_linear:.4f} (easiest)")
        print(f"  Disjoint Groups: {cost_disjoint:.4f} (medium)")
        print(f"  Complex Cycle: {cost_cycle:.4f} (hardest)")

    def test_gradient_quality_comparison(self):
        """
        Test gradient quality: V2 should provide better optimization signals.

        We'll check gradient magnitude and direction for channel pruning decisions.
        """
        from proxy_v1_implementation import ChannelEntropyProxy
        from proxy_v2_implementation import PathCostProxy

        v1_proxy = ChannelEntropyProxy()
        v2_proxy = PathCostProxy()

        # Use a scenario where structure matters
        gamma, connections = self.create_complex_cycle_scenario()

        # Get V1 gradients
        gamma_v1 = gamma.clone().detach().requires_grad_(True)
        loss_v1 = v1_proxy(gamma_v1, connections)
        loss_v1.backward()
        grad_v1 = gamma_v1.grad.clone()

        # Get V2 gradients
        gamma_v2 = gamma.clone().detach().requires_grad_(True)
        loss_v2 = v2_proxy(gamma_v2, connections)
        loss_v2.backward()
        grad_v2 = gamma_v2.grad.clone()

        print(f"\nGradient Analysis:")
        print(f"  V1 gradient norm: {grad_v1.norm().item():.4f}")
        print(f"  V2 gradient norm: {grad_v2.norm().item():.4f}")
        print(f"  V1 gradient std: {grad_v1.std().item():.4f}")
        print(f"  V2 gradient std: {grad_v2.std().item():.4f}")

        # V2 should provide more informative gradients (higher variance)
        # as it understands structure better
        self.assertGreater(grad_v2.std().item(), grad_v1.std().item() * 0.5,
                          "V2 should provide differentiated gradients")

    def test_star_pattern_discrimination(self):
        """
        Test that V2 can distinguish star pattern from linear chain.

        Both might have similar entropy (V1), but very different path costs (V2).
        """
        from proxy_v1_implementation import ChannelEntropyProxy
        from proxy_v2_implementation import PathCostProxy

        v1_proxy = ChannelEntropyProxy()
        v2_proxy = PathCostProxy()

        # Star pattern: all consumers share a central channel
        gamma_star = self.create_mock_gamma(4, 'uniform')
        connections_star = torch.tensor([
            [1, 1, 0, 0],  # Consumer A
            [1, 0, 1, 0],  # Consumer B (shares channel 0 with A)
            [1, 0, 0, 1],  # Consumer C (shares channel 0 with A and B)
        ], dtype=torch.float32)

        # Linear chain for comparison
        gamma_linear, connections_linear = self.create_linear_chain_scenario()

        # Calculate metrics
        v1_star = v1_proxy(gamma_star, connections_star).item()
        v2_star = v2_proxy(gamma_star, connections_star).item()

        v1_linear = v1_proxy(gamma_linear, connections_linear).item()
        v2_linear = v2_proxy(gamma_linear, connections_linear).item()

        print(f"\nStar vs Linear Pattern:")
        print(f"  Star - V1: {v1_star:.4f}, V2: {v2_star:.4f}")
        print(f"  Linear - V1: {v1_linear:.4f}, V2: {v2_linear:.4f}")

        # V1 might show similar values, but V2 should distinguish
        v1_diff = abs(v1_star - v1_linear)
        v2_diff = abs(v2_star - v2_linear)

        self.assertGreater(v2_diff, v1_diff,
                          "V2 should better distinguish star from linear pattern")

    def test_sensitivity_to_channel_importance(self):
        """
        Test that both proxies respond appropriately to channel importance changes.
        """
        from proxy_v1_implementation import ChannelEntropyProxy
        from proxy_v2_implementation import PathCostProxy

        v1_proxy = ChannelEntropyProxy()
        v2_proxy = PathCostProxy()

        _, connections = self.create_linear_chain_scenario()

        # Test with different gamma patterns
        gamma_uniform = self.create_mock_gamma(4, 'uniform')
        gamma_sparse = self.create_mock_gamma(4, 'sparse')

        v1_uniform = v1_proxy(gamma_uniform, connections).item()
        v1_sparse = v1_proxy(gamma_sparse, connections).item()

        v2_uniform = v2_proxy(gamma_uniform, connections).item()
        v2_sparse = v2_proxy(gamma_sparse, connections).item()

        print(f"\nSensitivity to Channel Importance:")
        print(f"  Uniform - V1: {v1_uniform:.4f}, V2: {v2_uniform:.4f}")
        print(f"  Sparse - V1: {v1_sparse:.4f}, V2: {v2_sparse:.4f}")

        # Both should show different values for different importance patterns
        self.assertNotAlmostEqual(v1_uniform, v1_sparse, places=3)
        self.assertNotAlmostEqual(v2_uniform, v2_sparse, places=3)


class TestProxyIntegration(unittest.TestCase):
    """Test integration with actual pruning pipeline."""

    def test_integration_with_learnable_masks(self):
        """Test that proxies work with actual learnable mask infrastructure."""
        # This test would integrate with the actual learnable mask system
        # For now, we'll skip as it requires the full infrastructure
        self.skipTest("Requires full infrastructure setup")

    def test_correlation_with_actual_upscale_cost(self):
        """Test correlation between proxy predictions and actual UPSCALE reorder cost."""
        # This would require running actual UPSCALE export and measuring cost
        # For now, we'll skip as it requires UPSCALE installation
        self.skipTest("Requires UPSCALE installation and measurement infrastructure")


if __name__ == '__main__':
    # Run tests with verbose output
    unittest.main(verbosity=2)