#!/usr/bin/env python3
"""
Demonstration of Path Cost Approximation Proxy V2

This script demonstrates the improved proxy mechanism that directly
approximates UPSCALE's MRAP optimization objective.

Author: UPSCALE-Aware Pruning Research Team
Date: 2025
"""

import torch
import torch.nn as nn
import numpy as np
import sys
import os

# Add parent directory for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.losses.path_cost_proxy_loss import (
    PathCostProxyLoss,
    calculate_soft_node_cost,
    calculate_soft_edge_cost
)


def create_example_scenario():
    """Create example scenarios to demonstrate V2 proxy behavior."""

    print("="*70)
    print("PATH COST APPROXIMATION PROXY V2 DEMONSTRATION")
    print("="*70)
    print()

    # Scenario 1: Good channel arrangement (contiguous, minimal sharing conflicts)
    print("📊 Scenario 1: Good Channel Arrangement")
    print("-"*40)

    # Channels 0-3 are important (high gamma)
    gamma_good = torch.tensor([0.9, 0.9, 0.8, 0.8, 0.1, 0.1, 0.1, 0.1], requires_grad=True)

    # Consumers use contiguous blocks
    consumer_connections_good = torch.tensor([
        [1, 1, 0, 0, 0, 0, 0, 0],  # Consumer 0: channels 0,1
        [0, 1, 1, 0, 0, 0, 0, 0],  # Consumer 1: channels 1,2 (shares 1)
        [0, 0, 1, 1, 0, 0, 0, 0],  # Consumer 2: channels 2,3 (shares 2)
    ], dtype=torch.float32)

    analyze_scenario("Good Arrangement", gamma_good, consumer_connections_good)

    # Scenario 2: Poor channel arrangement (scattered, many conflicts)
    print("\n📊 Scenario 2: Poor Channel Arrangement")
    print("-"*40)

    # Important channels scattered
    gamma_poor = torch.tensor([0.9, 0.1, 0.8, 0.1, 0.9, 0.1, 0.8, 0.1], requires_grad=True)

    # Consumers use scattered channels
    consumer_connections_poor = torch.tensor([
        [1, 0, 1, 0, 0, 0, 0, 0],  # Consumer 0: channels 0,2 (scattered)
        [0, 0, 0, 0, 1, 0, 1, 0],  # Consumer 1: channels 4,6 (scattered)
        [1, 0, 0, 0, 1, 0, 0, 0],  # Consumer 2: channels 0,4 (scattered)
    ], dtype=torch.float32)

    analyze_scenario("Poor Arrangement", gamma_poor, consumer_connections_poor)

    # Scenario 3: Comparison with old proxy behavior
    print("\n📊 Scenario 3: Why V2 is Better Than Channel Entropy")
    print("-"*40)

    # All channels equally important
    gamma_equal = torch.tensor([0.5, 0.5, 0.5, 0.5, 0.5, 0.5], requires_grad=True)

    # High entropy but actually good for UPSCALE (linear chain)
    consumer_connections_chain = torch.tensor([
        [1, 1, 0, 0, 0, 0],  # Consumer 0: channels 0,1
        [0, 1, 1, 0, 0, 0],  # Consumer 1: channels 1,2
        [0, 0, 1, 1, 0, 0],  # Consumer 2: channels 2,3
        [0, 0, 0, 1, 1, 0],  # Consumer 3: channels 3,4
        [0, 0, 0, 0, 1, 1],  # Consumer 4: channels 4,5
    ], dtype=torch.float32)

    print("This scenario has high channel diversity (bad for entropy proxy)")
    print("but forms a perfect linear chain (optimal for UPSCALE MRAP)")
    analyze_scenario("Linear Chain", gamma_equal, consumer_connections_chain)


def analyze_scenario(name, gamma, consumer_connections):
    """Analyze a scenario with the V2 proxy."""

    num_consumers = consumer_connections.shape[0]
    num_channels = gamma.shape[0]

    print(f"\n🔍 Analyzing: {name}")
    print(f"   Consumers: {num_consumers}, Channels: {num_channels}")

    # Calculate individual components
    print("\n📊 Component Analysis:")

    # Node costs
    total_node_cost = 0
    for i in range(num_consumers):
        node_cost = calculate_soft_node_cost(gamma, consumer_connections[i])
        total_node_cost += node_cost.item()
        channels_used = (consumer_connections[i] > 0).sum().item()
        print(f"   Consumer {i}: Node cost = {node_cost.item():.3f} ({channels_used} channels)")

    # Edge costs (sample)
    print("\n🔗 Sample Edge Costs:")
    for i in range(min(num_consumers-1, 3)):  # Show first 3 edges
        edge_cost = calculate_soft_edge_cost(
            gamma,
            consumer_connections[i],
            consumer_connections[i+1]
        )
        shared = ((consumer_connections[i] > 0) & (consumer_connections[i+1] > 0)).sum().item()
        print(f"   Edge {i}→{i+1}: Cost = {edge_cost.item():.3f} ({shared} shared channels)")

    # Total path cost using V2 proxy
    proxy_loss_fn = PathCostProxyLoss(temperature=1.0)
    path_cost_loss = proxy_loss_fn(gamma, consumer_connections)

    # Remember: loss = -path_cost (we minimize loss, UPSCALE maximizes path cost)
    actual_path_cost = -path_cost_loss.item()

    print(f"\n📈 Results:")
    print(f"   Total Node Cost:     {total_node_cost:.3f}")
    print(f"   Approximate Path Cost: {actual_path_cost:.3f}")
    print(f"   V2 Proxy Loss:       {path_cost_loss.item():.3f}")

    # Gradient analysis
    if gamma.requires_grad:
        gamma.grad = None
        path_cost_loss.backward()
        grad_magnitude = gamma.grad.abs().mean().item()
        print(f"   Gradient Magnitude:  {grad_magnitude:.6f}")

        # Which channels have highest gradient (most important for efficiency)?
        top_grads = gamma.grad.abs().topk(min(3, num_channels))
        print(f"   Top gradient channels: {top_grads.indices.tolist()} "
              f"(grads: {[f'{g:.3f}' for g in top_grads.values.tolist()]})")

    return path_cost_loss.item()


def compare_with_entropy():
    """Compare V2 proxy with channel intersection entropy behavior."""

    print("\n" + "="*70)
    print("COMPARISON: V2 PROXY vs CHANNEL ENTROPY")
    print("="*70)

    # Create a scenario that exposes the difference
    gamma = torch.tensor([0.8, 0.8, 0.8, 0.8, 0.2, 0.2], requires_grad=True)

    # Scenario A: Low entropy (all consumers use same channels) - Entropy thinks GOOD
    connections_a = torch.tensor([
        [1, 1, 1, 1, 0, 0],  # All consumers use channels 0-3
        [1, 1, 1, 1, 0, 0],
        [1, 1, 1, 1, 0, 0],
    ], dtype=torch.float32)

    # Scenario B: High entropy (diverse usage) but good MRAP - Entropy thinks BAD
    connections_b = torch.tensor([
        [1, 1, 0, 0, 0, 0],  # Linear chain with perfect reordering
        [0, 1, 1, 0, 0, 0],
        [0, 0, 1, 1, 0, 0],
    ], dtype=torch.float32)

    print("\n🔍 Scenario A: All consumers use same channels")
    print("   Entropy view: LOW entropy = GOOD (concentrated usage)")
    print("   MRAP view: No path structure, all overlap = BAD")

    proxy_loss_fn = PathCostProxyLoss()
    loss_a = proxy_loss_fn(gamma.clone(), connections_a)
    print(f"   V2 Proxy Loss: {loss_a.item():.4f}")

    print("\n🔍 Scenario B: Linear chain with minimal overlap")
    print("   Entropy view: HIGH entropy = BAD (diverse usage)")
    print("   MRAP view: Perfect linear path = GOOD")

    loss_b = proxy_loss_fn(gamma.clone(), connections_b)
    print(f"   V2 Proxy Loss: {loss_b.item():.4f}")

    print("\n📊 Verdict:")
    if loss_b < loss_a:
        print("   ✅ V2 Proxy correctly identifies linear chain as better!")
        print("   This aligns with UPSCALE's actual MRAP optimization.")
    else:
        print("   ❌ Unexpected result - check implementation")

    print("\n💡 Key Insight:")
    print("   Channel Entropy measures diversity of usage patterns.")
    print("   V2 Proxy measures actual path structure and reordering cost.")
    print("   V2 is more aligned with UPSCALE's true objective!")


def main():
    """Run all demonstrations."""

    # Set seed for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)

    print("\n" + "="*70)
    print("🚀 PATH COST APPROXIMATION PROXY V2")
    print("   Direct MRAP Optimization Approximation")
    print("="*70)
    print()

    # Run demonstrations
    create_example_scenario()
    compare_with_entropy()

    print("\n" + "="*70)
    print("✅ DEMONSTRATION COMPLETE")
    print("="*70)
    print("\nKey Advantages of V2 Proxy:")
    print("1. ✅ Directly models UPSCALE's graph optimization")
    print("2. ✅ Considers both node costs and edge costs")
    print("3. ✅ Better correlation with actual reordering costs")
    print("4. ✅ Differentiable approximation enables end-to-end training")
    print("\nThis V2 proxy is ready for integration into ablation experiments!")
    print()


if __name__ == "__main__":
    main()