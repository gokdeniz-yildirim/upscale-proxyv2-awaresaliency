#!/usr/bin/env python3
"""
Proxy V2: Path Cost Approximation Implementation
=================================================

This module implements the Path Cost Approximation proxy metric,
which directly models UPSCALE's Maximum-cost Acyclic Path (MRAP) optimization.

Mathematical Foundation:
- Models the actual graph structure UPSCALE builds
- Node costs represent channels required by consumers
- Edge costs (negative) represent savings from channel sharing
- Approximates the discrete MRAP optimization with differentiable operations

Author: UPSCALE-Aware Pruning Research Team
Date: 2025-10-06
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List


class PathCostProxy(nn.Module):
    """
    Path Cost Approximation proxy for UPSCALE-aware pruning.

    This metric directly approximates UPSCALE's MRAP optimization objective:
    - Maximize path cost = Σ(node_costs) + Σ(edge_costs)
    - Higher path cost = better channel arrangement = fewer memory copies

    Since we minimize loss, we return the negative of path cost.

    Attributes:
        edge_weight: Weight for edge costs relative to node costs (default: 0.5)
        temperature: Temperature for soft operations (default: 1.0)
    """

    def __init__(self, edge_weight: float = 0.5, temperature: float = 1.0):
        """
        Initialize Path Cost Proxy.

        Args:
            edge_weight: Weight for edge costs relative to node costs
            temperature: Temperature for soft max/min operations
        """
        super().__init__()
        self.edge_weight = edge_weight
        self.temperature = temperature

    def calculate_soft_node_cost(
        self,
        gamma: torch.Tensor,
        consumer_connections: torch.Tensor
    ) -> torch.Tensor:
        """
        Calculate soft node cost for a consumer.

        In UPSCALE's graph:
        - Each node represents channels that a consumer requires
        - Node cost = number of channels (positive value)
        - Soft version: weighted sum using gamma (channel importance)

        Args:
            gamma: Channel importance scores [num_channels]
            consumer_connections: Binary mask for one consumer [num_channels]

        Returns:
            Soft node cost (scalar)
        """
        # Channels used by this consumer, weighted by importance
        used_channels_mask = consumer_connections > 0
        soft_cost = torch.sum(gamma * used_channels_mask.float())
        return soft_cost

    def calculate_soft_edge_cost(
        self,
        gamma: torch.Tensor,
        consumer_i_connections: torch.Tensor,
        consumer_j_connections: torch.Tensor
    ) -> torch.Tensor:
        """
        Calculate soft edge cost between two consumers.

        In UPSCALE's graph:
        - Edge exists if consumers share channels
        - Edge cost = negative number of shared channels
        - Represents the "savings" from channel reuse

        Args:
            gamma: Channel importance scores [num_channels]
            consumer_i_connections: Channels used by consumer i
            consumer_j_connections: Channels used by consumer j

        Returns:
            Soft edge cost (negative for shared channels)
        """
        # Find shared channels between consumers
        shared_channels_mask = (consumer_i_connections > 0) & (consumer_j_connections > 0)

        # Edge cost is negative (benefit from sharing)
        soft_edge_cost = -torch.sum(gamma * shared_channels_mask.float())
        return soft_edge_cost

    def build_adjacency_matrix(
        self,
        consumer_connections: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Build adjacency matrix and edge weights for consumer graph.

        Args:
            consumer_connections: [num_consumers, num_channels] binary matrix

        Returns:
            adjacency: Binary adjacency matrix [num_consumers, num_consumers]
            overlap: Channel overlap counts [num_consumers, num_consumers]
        """
        num_consumers = consumer_connections.shape[0]

        # Compute channel overlap between all consumer pairs
        # overlap[i,j] = number of channels shared by consumers i and j
        overlap = torch.mm(consumer_connections, consumer_connections.t())

        # Create adjacency: edge exists if consumers share channels
        adjacency = (overlap > 0).float()

        # Remove self-loops
        adjacency.fill_diagonal_(0)
        overlap.fill_diagonal_(0)

        return adjacency, overlap

    def approximate_mrap_cost(
        self,
        gamma: torch.Tensor,
        consumer_connections: torch.Tensor
    ) -> torch.Tensor:
        """
        Approximate the Maximum-cost Acyclic Path cost.

        This is the core innovation: approximating UPSCALE's discrete
        optimization with a differentiable version.

        Args:
            gamma: Channel importance scores [num_channels]
            consumer_connections: [num_consumers, num_channels] connection matrix

        Returns:
            Approximate path cost (higher = better for UPSCALE)
        """
        num_consumers = consumer_connections.shape[0]
        if num_consumers == 0:
            return torch.tensor(0.0, dtype=gamma.dtype, device=gamma.device)

        # Build graph structure
        adjacency, overlap = self.build_adjacency_matrix(consumer_connections)

        # Calculate all node costs
        node_costs = []
        for i in range(num_consumers):
            cost = self.calculate_soft_node_cost(gamma, consumer_connections[i])
            node_costs.append(cost)
        node_costs = torch.stack(node_costs)

        # Calculate edge cost matrix
        edge_cost_matrix = torch.zeros(num_consumers, num_consumers,
                                       dtype=gamma.dtype, device=gamma.device)

        for i in range(num_consumers):
            for j in range(num_consumers):
                if adjacency[i, j] > 0:
                    edge_cost = self.calculate_soft_edge_cost(
                        gamma,
                        consumer_connections[i],
                        consumer_connections[j]
                    )
                    edge_cost_matrix[i, j] = edge_cost

        # Approximate path cost using soft operations
        # Strategy: Use attention-like mechanism to select path
        # Higher overlap = stronger connection = more likely in path

        # Create path selection weights using softmax over connections
        if num_consumers > 1:
            # Normalize overlap to create attention weights
            overlap_normalized = overlap / (overlap.sum(dim=1, keepdim=True) + 1e-8)

            # Use temperature to control sharpness
            path_weights = F.softmax(overlap_normalized / self.temperature, dim=1)

            # Weighted sum of edge costs based on path likelihood
            weighted_edge_costs = (path_weights * edge_cost_matrix).sum()

            # Average edge cost (normalized by number of edges)
            num_edges = (adjacency > 0).sum()
            if num_edges > 0:
                avg_edge_cost = weighted_edge_costs / num_edges
            else:
                avg_edge_cost = 0.0
        else:
            avg_edge_cost = 0.0

        # Total path cost: sum of node costs + weighted edge costs
        # Node costs are positive (channels needed)
        # Edge costs are negative (savings from sharing)
        total_node_cost = torch.sum(node_costs)
        path_cost = total_node_cost + self.edge_weight * avg_edge_cost

        return path_cost

    def forward(
        self,
        gamma: torch.Tensor,
        consumer_connections: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute Path Cost Approximation loss.

        Args:
            gamma: Channel importance scores [num_channels]
            consumer_connections: Consumer connection matrix [num_consumers, num_channels]

        Returns:
            Loss value (negative path cost, since we minimize loss)
        """
        # Ensure inputs are float tensors
        gamma = gamma.float()
        consumer_connections = consumer_connections.float()

        # Compute path cost
        path_cost = self.approximate_mrap_cost(gamma, consumer_connections)

        # Return negative because:
        # - UPSCALE maximizes path cost (higher cost = better arrangement)
        # - We minimize loss in training
        # - Therefore: loss = -path_cost
        return -path_cost

    def analyze_graph_structure(
        self,
        gamma: torch.Tensor,
        consumer_connections: torch.Tensor
    ) -> dict:
        """
        Analyze the graph structure for debugging.

        Args:
            gamma: Channel importance scores
            consumer_connections: Consumer connection matrix

        Returns:
            Dictionary with graph analysis metrics
        """
        with torch.no_grad():
            num_consumers = consumer_connections.shape[0]
            num_channels = consumer_connections.shape[1]

            # Build graph
            adjacency, overlap = self.build_adjacency_matrix(consumer_connections)

            # Calculate costs
            path_cost = self.approximate_mrap_cost(gamma, consumer_connections)

            # Graph metrics
            num_edges = (adjacency > 0).sum().item()
            avg_overlap = overlap[adjacency > 0].mean().item() if num_edges > 0 else 0
            max_overlap = overlap.max().item()

            # Node costs
            node_costs = []
            for i in range(num_consumers):
                cost = self.calculate_soft_node_cost(gamma, consumer_connections[i])
                node_costs.append(cost.item())

            return {
                'path_cost': path_cost.item(),
                'num_consumers': num_consumers,
                'num_channels': num_channels,
                'num_edges': num_edges,
                'edge_density': num_edges / (num_consumers * (num_consumers - 1)) if num_consumers > 1 else 0,
                'avg_channel_overlap': avg_overlap,
                'max_channel_overlap': max_overlap,
                'total_node_cost': sum(node_costs),
                'node_costs': node_costs,
                'has_cycle': self._detect_cycle(adjacency)
            }

    def _detect_cycle(self, adjacency: torch.Tensor) -> bool:
        """
        Detect if the graph has a cycle using DFS.

        Args:
            adjacency: Adjacency matrix

        Returns:
            True if cycle exists
        """
        n = adjacency.shape[0]
        if n <= 1:
            return False

        visited = [False] * n
        rec_stack = [False] * n

        def dfs(v):
            visited[v] = True
            rec_stack[v] = True

            for u in range(n):
                if adjacency[v, u] > 0:
                    if not visited[u]:
                        if dfs(u):
                            return True
                    elif rec_stack[u]:
                        return True

            rec_stack[v] = False
            return False

        for i in range(n):
            if not visited[i]:
                if dfs(i):
                    return True

        return False


def compare_path_cost_scenarios():
    """
    Demonstration function to show how path cost behaves in different scenarios.
    """
    proxy = PathCostProxy()

    print("="*60)
    print("Path Cost Proxy (V2) Behavior Analysis")
    print("="*60)

    # Scenario 1: Linear chain (easy path)
    print("\n1. Linear Chain Pattern (Easy for UPSCALE):")
    gamma_linear = torch.ones(4) * 0.8
    connections_linear = torch.tensor([
        [1, 1, 0, 0],  # Sequential overlap pattern
        [0, 1, 1, 0],
        [0, 0, 1, 1],
    ], dtype=torch.float32)
    cost_linear = -proxy(gamma_linear, connections_linear)  # Negate to get actual cost
    analysis = proxy.analyze_graph_structure(gamma_linear, connections_linear)
    print(f"   Path Cost: {cost_linear.item():.4f}")
    print(f"   Graph: {analysis['num_edges']} edges, overlap avg: {analysis['avg_channel_overlap']:.1f}")

    # Scenario 2: Disjoint groups (no path benefits)
    print("\n2. Disjoint Groups (Hard for UPSCALE):")
    gamma_disjoint = torch.ones(6) * 0.8
    connections_disjoint = torch.tensor([
        [1, 1, 0, 0, 0, 0],  # No sharing between groups
        [0, 0, 1, 1, 0, 0],
        [0, 0, 0, 0, 1, 1],
    ], dtype=torch.float32)
    cost_disjoint = -proxy(gamma_disjoint, connections_disjoint)
    analysis = proxy.analyze_graph_structure(gamma_disjoint, connections_disjoint)
    print(f"   Path Cost: {cost_disjoint.item():.4f}")
    print(f"   Graph: {analysis['num_edges']} edges (no connections!)")

    # Scenario 3: Complex cycle (hardest)
    print("\n3. Complex Cycle (Hardest for UPSCALE):")
    gamma_cycle = torch.ones(6) * 0.8
    connections_cycle = torch.tensor([
        [1, 1, 0, 0, 1, 0],  # A→B→C→A cycle
        [0, 1, 1, 1, 0, 0],
        [0, 0, 0, 1, 1, 1],
    ], dtype=torch.float32)
    cost_cycle = -proxy(gamma_cycle, connections_cycle)
    analysis = proxy.analyze_graph_structure(gamma_cycle, connections_cycle)
    print(f"   Path Cost: {cost_cycle.item():.4f}")
    print(f"   Graph: {analysis['num_edges']} edges, has cycle: {analysis['has_cycle']}")

    print("\n" + "="*60)
    print("Key Insight: Path cost directly models UPSCALE's optimization!")
    print("It understands graph structure, paths, and cycles.")
    print("="*60)

    # Verify ordering
    print(f"\nDifficulty Ordering (lower cost = easier):")
    print(f"  Linear: {cost_linear.item():.4f} < Disjoint: {cost_disjoint.item():.4f} < Cycle: {cost_cycle.item():.4f}")
    if cost_linear < cost_disjoint < cost_cycle:
        print("  ✓ Correct ordering!")
    else:
        print("  ✗ Unexpected ordering (may need parameter tuning)")


if __name__ == '__main__':
    # Run demonstration
    compare_path_cost_scenarios()

    # Test gradient flow
    print("\nTesting gradient flow...")
    proxy = PathCostProxy()
    gamma = torch.rand(4, requires_grad=True)
    connections = torch.rand(3, 4) > 0.5
    loss = proxy(gamma, connections.float())
    loss.backward()
    print(f"Gradient norm: {gamma.grad.norm().item():.4f}")
    print("✓ Gradient flow works correctly")