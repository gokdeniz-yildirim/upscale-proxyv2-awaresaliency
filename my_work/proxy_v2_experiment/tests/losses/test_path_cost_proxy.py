"""
Test suite for Path Cost Approximation proxy loss.

This module tests the differentiable approximation of UPSCALE's MRAP algorithm,
specifically focusing on soft node costs, soft edge costs, and path cost calculations.

Author: UPSCALE-Aware Pruning Research Team
Date: 2025
"""

import torch
import torch.nn as nn
import pytest
import numpy as np


class TestSoftNodeCost:
    """Tests for soft node cost calculation in MRAP approximation."""

    def test_soft_node_cost_all_ones(self):
        """Test that node cost equals number of channels when all gamma=1."""
        # Setup: 5 channels, all kept (gamma=1)
        gamma = torch.ones(5, requires_grad=True)
        consumer_connections = torch.tensor([
            [1, 1, 1, 0, 0],  # Consumer uses channels 0,1,2
        ], dtype=torch.float32)

        # Import and calculate
        import sys
        import os
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        from src.losses.path_cost_proxy_loss import calculate_soft_node_cost

        # Consumer 0 uses 3 channels
        node_cost = calculate_soft_node_cost(gamma, consumer_connections[0])

        # With gamma=1 for all, cost should be 3.0
        assert torch.allclose(node_cost, torch.tensor(3.0)), \
            f"Expected node cost 3.0, got {node_cost.item()}"

    def test_soft_node_cost_partial_pruning(self):
        """Test node cost with partial pruning (some gamma < 1)."""
        # Setup: 5 channels, partial pruning
        gamma = torch.tensor([1.0, 0.8, 0.5, 0.2, 0.0], requires_grad=True)
        consumer_connections = torch.tensor([
            [1, 1, 1, 1, 0],  # Consumer uses channels 0,1,2,3
        ], dtype=torch.float32)

        from proxy_v2_experiment.src.losses.path_cost_proxy_loss import calculate_soft_node_cost

        # Consumer 0 uses channels 0-3 with gamma values 1.0, 0.8, 0.5, 0.2
        node_cost = calculate_soft_node_cost(gamma, consumer_connections[0])

        expected_cost = 1.0 + 0.8 + 0.5 + 0.2  # Sum of gamma values
        assert torch.allclose(node_cost, torch.tensor(expected_cost), atol=1e-5), \
            f"Expected node cost {expected_cost}, got {node_cost.item()}"

    def test_soft_node_cost_gradient_flow(self):
        """Test that gradients flow through soft node cost calculation."""
        gamma = torch.tensor([0.9, 0.7, 0.5], requires_grad=True)
        consumer_connections = torch.tensor([
            [1, 1, 0],  # Consumer uses channels 0,1
        ], dtype=torch.float32)

        from proxy_v2_experiment.src.losses.path_cost_proxy_loss import calculate_soft_node_cost

        node_cost = calculate_soft_node_cost(gamma, consumer_connections[0])

        # Compute gradients
        node_cost.backward()

        # Check gradients exist and are correct
        assert gamma.grad is not None, "Gradients should flow through gamma"

        # Gradient should be 1.0 for used channels, 0.0 for unused
        expected_grad = torch.tensor([1.0, 1.0, 0.0])
        assert torch.allclose(gamma.grad, expected_grad), \
            f"Expected gradients {expected_grad}, got {gamma.grad}"

    def test_soft_node_cost_empty_consumer(self):
        """Test node cost when consumer uses no channels."""
        gamma = torch.ones(5, requires_grad=True)
        consumer_connections = torch.zeros(5, dtype=torch.float32)

        from proxy_v2_experiment.src.losses.path_cost_proxy_loss import calculate_soft_node_cost

        node_cost = calculate_soft_node_cost(gamma, consumer_connections)

        assert torch.allclose(node_cost, torch.tensor(0.0)), \
            f"Expected node cost 0.0 for empty consumer, got {node_cost.item()}"


class TestSoftEdgeCost:
    """Tests for soft edge cost calculation in MRAP approximation."""

    def test_soft_edge_cost_no_sharing(self):
        """Test edge cost when nodes share no channels."""
        gamma = torch.ones(5, requires_grad=True)
        consumer_i_connections = torch.tensor([1, 1, 0, 0, 0], dtype=torch.float32)
        consumer_j_connections = torch.tensor([0, 0, 0, 1, 1], dtype=torch.float32)

        from proxy_v2_experiment.src.losses.path_cost_proxy_loss import calculate_soft_edge_cost

        # No shared channels between consumers
        edge_cost = calculate_soft_edge_cost(gamma, consumer_i_connections, consumer_j_connections)

        # No sharing means edge cost = 0 (no negative penalty)
        assert torch.allclose(edge_cost, torch.tensor(0.0)), \
            f"Expected edge cost 0.0 for no sharing, got {edge_cost.item()}"

    def test_soft_edge_cost_full_sharing(self):
        """Test edge cost when nodes share all channels."""
        gamma = torch.ones(3, requires_grad=True)
        consumer_i_connections = torch.tensor([1, 1, 1], dtype=torch.float32)
        consumer_j_connections = torch.tensor([1, 1, 1], dtype=torch.float32)

        from proxy_v2_experiment.src.losses.path_cost_proxy_loss import calculate_soft_edge_cost

        # All channels shared between consumers
        edge_cost = calculate_soft_edge_cost(gamma, consumer_i_connections, consumer_j_connections)

        # Full sharing with gamma=1 means edge cost = -3.0
        assert torch.allclose(edge_cost, torch.tensor(-3.0)), \
            f"Expected edge cost -3.0 for full sharing, got {edge_cost.item()}"

    def test_soft_edge_cost_partial_sharing_with_pruning(self):
        """Test edge cost with partial sharing and pruning."""
        gamma = torch.tensor([1.0, 0.8, 0.5, 0.2, 0.0], requires_grad=True)
        consumer_i_connections = torch.tensor([1, 1, 1, 0, 0], dtype=torch.float32)
        consumer_j_connections = torch.tensor([0, 1, 1, 1, 0], dtype=torch.float32)

        from proxy_v2_experiment.src.losses.path_cost_proxy_loss import calculate_soft_edge_cost

        # Channels 1,2 are shared
        edge_cost = calculate_soft_edge_cost(gamma, consumer_i_connections, consumer_j_connections)

        # Shared channels: 1 (gamma=0.8), 2 (gamma=0.5)
        expected_cost = -(0.8 + 0.5)
        assert torch.allclose(edge_cost, torch.tensor(expected_cost), atol=1e-5), \
            f"Expected edge cost {expected_cost}, got {edge_cost.item()}"

    def test_soft_edge_cost_gradient_flow(self):
        """Test gradient flow through edge cost calculation."""
        gamma = torch.tensor([0.9, 0.7, 0.5], requires_grad=True)
        consumer_i_connections = torch.tensor([1, 1, 0], dtype=torch.float32)
        consumer_j_connections = torch.tensor([0, 1, 1], dtype=torch.float32)

        from proxy_v2_experiment.src.losses.path_cost_proxy_loss import calculate_soft_edge_cost

        # Channel 1 is shared
        edge_cost = calculate_soft_edge_cost(gamma, consumer_i_connections, consumer_j_connections)

        # Compute gradients
        edge_cost.backward()

        # Check gradients
        assert gamma.grad is not None, "Gradients should flow through gamma"

        # Gradient should be -1.0 for shared channel, 0.0 for others
        expected_grad = torch.tensor([0.0, -1.0, 0.0])
        assert torch.allclose(gamma.grad, expected_grad), \
            f"Expected gradients {expected_grad}, got {gamma.grad}"


class TestPathCostApproximation:
    """Tests for complete path cost approximation."""

    def test_path_cost_simple_linear_graph(self):
        """Test path cost for simple linear consumer graph."""
        # Setup: 3 consumers in linear chain
        gamma = torch.ones(6, requires_grad=True)
        consumer_connections = torch.tensor([
            [1, 1, 0, 0, 0, 0],  # Consumer 0: channels 0,1
            [0, 1, 1, 0, 0, 0],  # Consumer 1: channels 1,2 (shares 1 with C0)
            [0, 0, 0, 1, 1, 1],  # Consumer 2: channels 3,4,5 (no sharing)
        ], dtype=torch.float32)

        from proxy_v2_experiment.src.losses.path_cost_proxy_loss import PathCostProxyLoss

        loss_fn = PathCostProxyLoss()
        loss = loss_fn(gamma, consumer_connections)

        # Verify loss is scalar
        assert loss.dim() == 0, "Loss should be scalar"

        # Verify gradients flow
        loss.backward()
        assert gamma.grad is not None, "Gradients should flow through gamma"

    def test_path_cost_with_temperature(self):
        """Test path cost with temperature parameter for Gumbel-Softmax."""
        gamma = torch.rand(10, requires_grad=True)
        consumer_connections = torch.rand(5, 10)  # 5 consumers, 10 channels

        from proxy_v2_experiment.src.losses.path_cost_proxy_loss import PathCostProxyLoss

        # Test with different temperatures
        loss_fn_low_temp = PathCostProxyLoss(temperature=0.5)
        loss_fn_high_temp = PathCostProxyLoss(temperature=2.0)

        loss_low = loss_fn_low_temp(gamma, consumer_connections)
        loss_high = loss_fn_high_temp(gamma, consumer_connections)

        # Both should produce valid losses
        assert loss_low.dim() == 0, "Loss should be scalar"
        assert loss_high.dim() == 0, "Loss should be scalar"

        # Losses should differ due to temperature
        assert not torch.allclose(loss_low, loss_high), \
            "Different temperatures should produce different losses"

    def test_path_cost_batch_processing(self):
        """Test that path cost can handle batch of layers."""
        # Batch of 3 layers with different gamma and connections
        gamma_list = [
            torch.rand(8, requires_grad=True),
            torch.rand(12, requires_grad=True),
            torch.rand(6, requires_grad=True),
        ]
        connections_list = [
            torch.rand(4, 8),   # 4 consumers, 8 channels
            torch.rand(6, 12),  # 6 consumers, 12 channels
            torch.rand(3, 6),   # 3 consumers, 6 channels
        ]

        from proxy_v2_experiment.src.losses.path_cost_proxy_loss import PathCostProxyLoss

        loss_fn = PathCostProxyLoss()

        total_loss = 0
        for gamma, connections in zip(gamma_list, connections_list):
            total_loss += loss_fn(gamma, connections)

        # Verify total loss
        assert total_loss.dim() == 0, "Total loss should be scalar"

        # Verify gradients flow to all gamma tensors
        total_loss.backward()
        for gamma in gamma_list:
            assert gamma.grad is not None, "Gradients should flow to all gamma tensors"


class TestIntegration:
    """Integration tests for path cost proxy loss."""

    def test_loss_decreases_with_better_arrangement(self):
        """Test that loss decreases when channel arrangement improves."""
        from proxy_v2_experiment.src.losses.path_cost_proxy_loss import PathCostProxyLoss

        # Scenario 1: Poor arrangement (scattered channels)
        gamma_poor = torch.tensor([0.1, 0.9, 0.1, 0.9, 0.1], requires_grad=True)

        # Scenario 2: Good arrangement (contiguous channels)
        gamma_good = torch.tensor([0.9, 0.9, 0.1, 0.1, 0.1], requires_grad=True)

        # Same consumer connections
        consumer_connections = torch.tensor([
            [1, 1, 0, 0, 0],  # Consumer 0: channels 0,1
            [0, 1, 1, 0, 0],  # Consumer 1: channels 1,2
        ], dtype=torch.float32)

        loss_fn = PathCostProxyLoss()

        loss_poor = loss_fn(gamma_poor.clone(), consumer_connections)
        loss_good = loss_fn(gamma_good.clone(), consumer_connections)

        # Good arrangement should have lower loss (higher path cost)
        assert loss_good < loss_poor, \
            f"Good arrangement loss {loss_good.item()} should be < poor arrangement loss {loss_poor.item()}"

    def test_integration_with_existing_system(self):
        """Test that new proxy integrates with existing hybrid importance system."""
        # This test will verify integration once implemented
        pytest.skip("Integration test pending implementation")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])