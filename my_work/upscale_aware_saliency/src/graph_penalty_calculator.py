#!/usr/bin/env python3
"""
Graph Penalty Calculator for UPSCALE-Aware Saliency
====================================================

This module implements the graph penalty components that capture
structural problems in UPSCALE's reordering optimization.

Components:
1. Cycle Penalty: Identifies channels involved in consumer cycles
2. Divergence Penalty: Measures spread of consumers using a channel
3. Bottleneck Penalty: Identifies critical path channels

Author: UPSCALE-Aware Pruning Research Team
Date: 2025-10-06
"""

import torch
import torch.nn as nn
from typing import List, Set, Tuple, Optional
import numpy as np


class CyclePenaltyCalculator(nn.Module):
    """
    Computes cycle penalty for each channel.

    Channels that participate in consumer dependency cycles
    make MRAP optimization harder.
    """

    def __init__(self, epsilon: float = 1e-8):
        super().__init__()
        self.epsilon = epsilon

    def detect_cycles(self, adjacency: torch.Tensor) -> List[List[int]]:
        """
        Detect all cycles in the consumer dependency graph using DFS.

        Args:
            adjacency: Adjacency matrix [num_consumers, num_consumers]

        Returns:
            List of cycles, each cycle is a list of consumer indices
        """
        n = adjacency.shape[0]
        if n <= 1:
            return []

        cycles = []
        visited = [False] * n
        rec_stack = [False] * n
        path = []

        def dfs(v, start):
            visited[v] = True
            rec_stack[v] = True
            path.append(v)

            for u in range(n):
                if adjacency[v, u] > 0:
                    if not visited[u]:
                        dfs(u, start)
                    elif rec_stack[u] and u == start and len(path) > 2:
                        # Found a cycle back to start
                        cycles.append(path.copy())

            path.pop()
            rec_stack[v] = False

        # Try starting from each unvisited node
        for i in range(n):
            visited = [False] * n
            rec_stack = [False] * n
            path = []
            dfs(i, i)

        # Remove duplicate cycles
        unique_cycles = []
        for cycle in cycles:
            # Normalize cycle representation (start from smallest index)
            min_idx = cycle.index(min(cycle))
            normalized = cycle[min_idx:] + cycle[:min_idx]
            if normalized not in unique_cycles:
                unique_cycles.append(normalized)

        return unique_cycles

    def compute(
        self,
        gamma: torch.Tensor,
        consumer_connections: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute cycle penalty for each channel.

        Args:
            gamma: Channel importance scores [num_channels]
            consumer_connections: [num_consumers, num_channels]

        Returns:
            Cycle penalties [num_channels], values in [0, 1]
        """
        num_channels = gamma.shape[0]
        num_consumers = consumer_connections.shape[0]

        if num_consumers <= 1:
            return torch.zeros_like(gamma)

        # Build adjacency matrix
        adjacency = self._build_adjacency(consumer_connections)

        # Detect cycles
        cycles = self.detect_cycles(adjacency)

        if not cycles:
            return torch.zeros_like(gamma)

        # For each channel, count how many cycles it participates in
        channel_cycle_counts = torch.zeros(num_channels)

        for cycle in cycles:
            # Find channels shared by consumers in this cycle
            for i in range(len(cycle)):
                consumer_i = cycle[i]
                consumer_j = cycle[(i + 1) % len(cycle)]

                # Channels shared between consecutive consumers in cycle
                shared_channels = (
                    (consumer_connections[consumer_i] > 0) &
                    (consumer_connections[consumer_j] > 0)
                )

                channel_cycle_counts[shared_channels] += 1

        # Normalize to [0, 1]
        max_count = channel_cycle_counts.max()
        if max_count > 0:
            penalties = channel_cycle_counts / max_count
        else:
            penalties = torch.zeros_like(gamma)

        # Weight by channel importance
        penalties = penalties * gamma

        return penalties

    def _build_adjacency(self, connections: torch.Tensor) -> torch.Tensor:
        """Build adjacency matrix from consumer connections."""
        num_consumers = connections.shape[0]
        adjacency = torch.zeros(num_consumers, num_consumers)

        for i in range(num_consumers):
            for j in range(num_consumers):
                if i != j:
                    # Check if consumers share any channels
                    shared = torch.sum(
                        (connections[i] > 0) & (connections[j] > 0)
                    )
                    if shared > 0:
                        adjacency[i, j] = 1

        return adjacency


class DivergencePenaltyCalculator(nn.Module):
    """
    Computes divergence penalty for each channel.

    Channels used by "distant" consumers in the graph cause fragmentation.
    """

    def __init__(self, epsilon: float = 1e-8):
        super().__init__()
        self.epsilon = epsilon

    def compute_shortest_paths(self, adjacency: torch.Tensor) -> torch.Tensor:
        """
        Compute shortest paths between all pairs using Floyd-Warshall.

        Args:
            adjacency: Adjacency matrix

        Returns:
            Distance matrix [num_consumers, num_consumers]
        """
        n = adjacency.shape[0]
        dist = torch.full((n, n), float('inf'))

        # Initialize distances
        for i in range(n):
            dist[i, i] = 0
            for j in range(n):
                if adjacency[i, j] > 0:
                    dist[i, j] = 1

        # Floyd-Warshall algorithm
        for k in range(n):
            for i in range(n):
                for j in range(n):
                    if dist[i, k] + dist[k, j] < dist[i, j]:
                        dist[i, j] = dist[i, k] + dist[k, j]

        return dist

    def compute(
        self,
        gamma: torch.Tensor,
        consumer_connections: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute divergence penalty for each channel.

        Args:
            gamma: Channel importance scores [num_channels]
            consumer_connections: [num_consumers, num_channels]

        Returns:
            Divergence penalties [num_channels], values in [0, 1]
        """
        num_channels = gamma.shape[0]
        num_consumers = consumer_connections.shape[0]

        if num_consumers <= 1:
            return torch.zeros_like(gamma)

        # Build adjacency and compute distances
        adjacency = self._build_adjacency(consumer_connections)
        distances = self.compute_shortest_paths(adjacency)

        # For each channel, compute average distance between its consumers
        penalties = torch.zeros(num_channels)

        for ch in range(num_channels):
            # Find consumers using this channel
            consumers_using = torch.where(consumer_connections[:, ch] > 0)[0]

            if len(consumers_using) <= 1:
                penalties[ch] = 0
                continue

            # Compute average pairwise distance
            total_dist = 0
            count = 0

            for i, c1 in enumerate(consumers_using):
                for c2 in consumers_using[i+1:]:
                    dist = distances[c1, c2]
                    if dist != float('inf'):
                        total_dist += dist
                        count += 1

            if count > 0:
                avg_dist = total_dist / count
                # Normalize by maximum possible distance
                max_dist = num_consumers - 1
                penalties[ch] = avg_dist / max_dist if max_dist > 0 else 0

        # Weight by channel importance
        penalties = penalties * gamma

        return penalties

    def _build_adjacency(self, connections: torch.Tensor) -> torch.Tensor:
        """Build adjacency matrix from consumer connections."""
        num_consumers = connections.shape[0]
        adjacency = torch.zeros(num_consumers, num_consumers)

        for i in range(num_consumers):
            for j in range(num_consumers):
                if i != j:
                    shared = torch.sum(
                        (connections[i] > 0) & (connections[j] > 0)
                    )
                    if shared > 0:
                        adjacency[i, j] = 1

        return adjacency


class BottleneckPenaltyCalculator(nn.Module):
    """
    Computes bottleneck penalty for each channel.

    Channels that are bottlenecks in the MRAP path are structurally critical.
    """

    def __init__(self, epsilon: float = 1e-8):
        super().__init__()
        self.epsilon = epsilon

    def simulate_mrap_cost(
        self,
        gamma: torch.Tensor,
        connections: torch.Tensor,
        exclude_channel: Optional[int] = None
    ) -> float:
        """
        Simulate simplified MRAP cost.

        Args:
            gamma: Channel importance
            connections: Consumer connections
            exclude_channel: Channel to exclude (simulate removal)

        Returns:
            Approximate MRAP cost
        """
        num_consumers = connections.shape[0]
        if num_consumers == 0:
            return 0.0

        # Modify gamma if excluding a channel
        gamma_mod = gamma.clone()
        if exclude_channel is not None:
            gamma_mod[exclude_channel] = 0

        # Calculate node costs
        node_costs = []
        for i in range(num_consumers):
            mask = connections[i] > 0
            cost = torch.sum(gamma_mod * mask.float())
            node_costs.append(cost)

        # Calculate edge benefits (negative costs)
        edge_benefits = 0
        edge_count = 0

        for i in range(num_consumers):
            for j in range(i+1, num_consumers):
                shared_mask = (connections[i] > 0) & (connections[j] > 0)
                benefit = torch.sum(gamma_mod * shared_mask.float())
                if benefit > 0:
                    edge_benefits += benefit
                    edge_count += 1

        # Approximate path cost
        total_node_cost = sum(node_costs)
        avg_edge_benefit = edge_benefits / max(edge_count, 1)

        # Path cost = nodes - edges (higher is better for UPSCALE)
        path_cost = total_node_cost - 0.5 * avg_edge_benefit

        return path_cost.item()

    def compute(
        self,
        gamma: torch.Tensor,
        consumer_connections: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute bottleneck penalty for each channel.

        Args:
            gamma: Channel importance scores [num_channels]
            consumer_connections: [num_consumers, num_channels]

        Returns:
            Bottleneck penalties [num_channels], values in [0, 1]
        """
        num_channels = gamma.shape[0]

        # Baseline cost with all channels
        baseline_cost = self.simulate_mrap_cost(gamma, consumer_connections)

        if baseline_cost == 0:
            return torch.zeros_like(gamma)

        penalties = torch.zeros(num_channels)

        # For each channel, measure impact of removal
        for ch in range(num_channels):
            # Skip if channel not used
            if torch.sum(consumer_connections[:, ch]) == 0:
                penalties[ch] = 0
                continue

            # Cost without this channel
            cost_without = self.simulate_mrap_cost(
                gamma, consumer_connections, exclude_channel=ch
            )

            # Penalty is relative change in cost
            if baseline_cost != 0:
                penalties[ch] = abs(baseline_cost - cost_without) / baseline_cost
            else:
                penalties[ch] = 0

        # Normalize to [0, 1]
        max_penalty = penalties.max()
        if max_penalty > 0:
            penalties = penalties / max_penalty

        return penalties


class GraphPenaltyCalculator(nn.Module):
    """
    Combined graph penalty calculator.

    Combines cycle, divergence, and bottleneck penalties
    into a single graph penalty score.
    """

    def __init__(
        self,
        w_cycle: float = 0.4,
        w_divergence: float = 0.3,
        w_bottleneck: float = 0.3
    ):
        """
        Initialize with component weights.

        Args:
            w_cycle: Weight for cycle penalty
            w_divergence: Weight for divergence penalty
            w_bottleneck: Weight for bottleneck penalty
        """
        super().__init__()

        # Normalize weights
        total = w_cycle + w_divergence + w_bottleneck
        self.w_cycle = w_cycle / total
        self.w_divergence = w_divergence / total
        self.w_bottleneck = w_bottleneck / total

        # Initialize components
        self.cycle_calc = CyclePenaltyCalculator()
        self.divergence_calc = DivergencePenaltyCalculator()
        self.bottleneck_calc = BottleneckPenaltyCalculator()

    def compute(
        self,
        gamma: torch.Tensor,
        consumer_connections: torch.Tensor,
        return_components: bool = False
    ) -> torch.Tensor:
        """
        Compute combined graph penalty.

        Args:
            gamma: Channel importance scores
            consumer_connections: Consumer connection matrix
            return_components: If True, return dict with components

        Returns:
            Combined penalties [num_channels] in [0, 1]
            Or dict if return_components=True
        """
        # Compute individual penalties
        cycle_penalties = self.cycle_calc.compute(gamma, consumer_connections)
        divergence_penalties = self.divergence_calc.compute(gamma, consumer_connections)
        bottleneck_penalties = self.bottleneck_calc.compute(gamma, consumer_connections)

        # Combine with weights
        combined = (
            self.w_cycle * cycle_penalties +
            self.w_divergence * divergence_penalties +
            self.w_bottleneck * bottleneck_penalties
        )

        # Ensure in [0, 1] range
        combined = torch.clamp(combined, 0, 1)

        if return_components:
            return {
                'combined': combined,
                'cycle': cycle_penalties,
                'divergence': divergence_penalties,
                'bottleneck': bottleneck_penalties
            }

        return combined