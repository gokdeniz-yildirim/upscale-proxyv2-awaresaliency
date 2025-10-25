"""
Test runner for Proxy V2 experiment.
"""

import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn as nn

def test_soft_node_cost():
    """Test soft node cost calculation."""
    from src.losses.path_cost_proxy_loss import calculate_soft_node_cost

    print("Testing soft node cost calculation...")

    # Test 1: All ones
    gamma = torch.ones(5, requires_grad=True)
    consumer_connections = torch.tensor([1, 1, 1, 0, 0], dtype=torch.float32)
    node_cost = calculate_soft_node_cost(gamma, consumer_connections)
    assert torch.allclose(node_cost, torch.tensor(3.0)), f"Test 1 failed: {node_cost.item()}"
    print("  ✓ Test 1 passed: All ones case")

    # Test 2: Partial pruning
    gamma = torch.tensor([1.0, 0.8, 0.5, 0.2, 0.0], requires_grad=True)
    consumer_connections = torch.tensor([1, 1, 1, 1, 0], dtype=torch.float32)
    node_cost = calculate_soft_node_cost(gamma, consumer_connections)
    expected = 1.0 + 0.8 + 0.5 + 0.2
    assert torch.allclose(node_cost, torch.tensor(expected), atol=1e-5), f"Test 2 failed: {node_cost.item()}"
    print("  ✓ Test 2 passed: Partial pruning case")

    # Test 3: Gradient flow
    gamma = torch.tensor([0.9, 0.7, 0.5], requires_grad=True)
    consumer_connections = torch.tensor([1, 1, 0], dtype=torch.float32)
    node_cost = calculate_soft_node_cost(gamma, consumer_connections)
    node_cost.backward()
    expected_grad = torch.tensor([1.0, 1.0, 0.0])
    assert torch.allclose(gamma.grad, expected_grad), f"Test 3 failed: {gamma.grad}"
    print("  ✓ Test 3 passed: Gradient flow")

    print("✅ All soft node cost tests passed!\n")


def test_soft_edge_cost():
    """Test soft edge cost calculation."""
    from src.losses.path_cost_proxy_loss import calculate_soft_edge_cost

    print("Testing soft edge cost calculation...")

    # Test 1: No sharing
    gamma = torch.ones(5, requires_grad=True)
    consumer_i = torch.tensor([1, 1, 0, 0, 0], dtype=torch.float32)
    consumer_j = torch.tensor([0, 0, 0, 1, 1], dtype=torch.float32)
    edge_cost = calculate_soft_edge_cost(gamma, consumer_i, consumer_j)
    assert torch.allclose(edge_cost, torch.tensor(0.0)), f"Test 1 failed: {edge_cost.item()}"
    print("  ✓ Test 1 passed: No sharing case")

    # Test 2: Full sharing
    gamma = torch.ones(3, requires_grad=True)
    consumer_i = torch.tensor([1, 1, 1], dtype=torch.float32)
    consumer_j = torch.tensor([1, 1, 1], dtype=torch.float32)
    edge_cost = calculate_soft_edge_cost(gamma, consumer_i, consumer_j)
    assert torch.allclose(edge_cost, torch.tensor(-3.0)), f"Test 2 failed: {edge_cost.item()}"
    print("  ✓ Test 2 passed: Full sharing case")

    # Test 3: Partial sharing with pruning
    gamma = torch.tensor([1.0, 0.8, 0.5, 0.2, 0.0], requires_grad=True)
    consumer_i = torch.tensor([1, 1, 1, 0, 0], dtype=torch.float32)
    consumer_j = torch.tensor([0, 1, 1, 1, 0], dtype=torch.float32)
    edge_cost = calculate_soft_edge_cost(gamma, consumer_i, consumer_j)
    expected = -(0.8 + 0.5)
    assert torch.allclose(edge_cost, torch.tensor(expected), atol=1e-5), f"Test 3 failed: {edge_cost.item()}"
    print("  ✓ Test 3 passed: Partial sharing with pruning")

    print("✅ All soft edge cost tests passed!\n")


def test_path_cost_loss():
    """Test PathCostProxyLoss."""
    from src.losses.path_cost_proxy_loss import PathCostProxyLoss

    print("Testing PathCostProxyLoss...")

    # Test 1: Simple linear graph
    gamma = torch.ones(6, requires_grad=True)
    consumer_connections = torch.tensor([
        [1, 1, 0, 0, 0, 0],  # Consumer 0
        [0, 1, 1, 0, 0, 0],  # Consumer 1 (shares ch1)
        [0, 0, 0, 1, 1, 1],  # Consumer 2 (no sharing)
    ], dtype=torch.float32)

    loss_fn = PathCostProxyLoss()
    loss = loss_fn(gamma, consumer_connections)

    # Check it's scalar
    assert loss.dim() == 0, f"Loss should be scalar, got shape {loss.shape}"
    print("  ✓ Test 1 passed: Simple linear graph")

    # Test 2: Gradient flow
    loss.backward()
    assert gamma.grad is not None, "Gradients should flow"
    print("  ✓ Test 2 passed: Gradient flow")

    # Test 3: Different temperatures
    loss_fn_low = PathCostProxyLoss(temperature=0.5)
    loss_fn_high = PathCostProxyLoss(temperature=2.0)

    gamma = torch.rand(10, requires_grad=True)
    connections = torch.rand(5, 10)

    loss_low = loss_fn_low(gamma, connections)
    loss_high = loss_fn_high(gamma, connections)

    assert loss_low.dim() == 0, "Loss should be scalar"
    assert loss_high.dim() == 0, "Loss should be scalar"
    print("  ✓ Test 3 passed: Different temperatures")

    print("✅ All PathCostProxyLoss tests passed!\n")


def test_integration():
    """Test that better arrangement produces lower loss."""
    from src.losses.path_cost_proxy_loss import PathCostProxyLoss

    print("Testing integration...")

    # Poor arrangement: scattered channels
    gamma_poor = torch.tensor([0.1, 0.9, 0.1, 0.9, 0.1], requires_grad=True)
    # Good arrangement: contiguous channels
    gamma_good = torch.tensor([0.9, 0.9, 0.1, 0.1, 0.1], requires_grad=True)

    consumer_connections = torch.tensor([
        [1, 1, 0, 0, 0],  # Consumer 0
        [0, 1, 1, 0, 0],  # Consumer 1
    ], dtype=torch.float32)

    loss_fn = PathCostProxyLoss()

    loss_poor = loss_fn(gamma_poor.clone(), consumer_connections)
    loss_good = loss_fn(gamma_good.clone(), consumer_connections)

    # Good arrangement should have lower loss
    print(f"  Poor arrangement loss: {loss_poor.item():.4f}")
    print(f"  Good arrangement loss: {loss_good.item():.4f}")
    assert loss_good < loss_poor, "Good arrangement should have lower loss"
    print("  ✓ Integration test passed: Better arrangement has lower loss")

    print("✅ All integration tests passed!\n")


def main():
    """Run all tests."""
    print("="*60)
    print("Running Proxy V2 Tests")
    print("="*60)
    print()

    try:
        test_soft_node_cost()
        test_soft_edge_cost()
        test_path_cost_loss()
        test_integration()

        print("="*60)
        print("🎉 ALL TESTS PASSED SUCCESSFULLY!")
        print("="*60)

    except AssertionError as e:
        print(f"\n❌ Test failed: {e}")
        return 1
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    exit(main())