"""
Path Cost Approximation Proxy Loss for UPSCALE-Aware Pruning.

This module implements a differentiable approximation of UPSCALE's Maximum-cost
Acyclic Path (MRAP) algorithm. Instead of the indirect Channel Intersection Entropy,
this directly approximates the graph-based optimization that UPSCALE performs.

Key concepts:
- Soft Node Cost: Differentiable version of node cost (sum of channel importances)
- Soft Edge Cost: Differentiable version of edge cost (negative shared channels)
- Path Cost: Approximation of MRAP objective using differentiable operations

Author: UPSCALE-Aware Pruning Research Team
Date: 2025
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Tuple


def calculate_soft_node_cost(
    gamma: torch.Tensor,
    consumer_connections: torch.Tensor
) -> torch.Tensor:
    """
    Calculate soft node cost for a consumer in the MRAP graph.

    In UPSCALE's graph formulation:
    - Each node represents channels that a consumer wants
    - Node cost = number of channels (positive value)
    - Soft version: weighted sum using gamma (channel importance)

    Args:
        gamma: Channel importance scores [num_channels], values in [0,1]
        consumer_connections: Binary mask indicating which channels this consumer uses [num_channels]

    Returns:
        Soft node cost (scalar tensor)
    """
    # Channels used by this consumer, weighted by their importance
    used_channels_mask = consumer_connections > 0
    soft_cost = torch.sum(gamma * used_channels_mask.float())

    return soft_cost


def calculate_soft_edge_cost(
    gamma: torch.Tensor,
    consumer_i_connections: torch.Tensor,
    consumer_j_connections: torch.Tensor
) -> torch.Tensor:
    """
    Calculate soft edge cost between two consumers in the MRAP graph.

    In UPSCALE's graph formulation:
    - Edge exists if consumers share channels
    - Edge cost = negative number of shared channels
    - This represents the "savings" from channel reuse

    Args:
        gamma: Channel importance scores [num_channels]
        consumer_i_connections: Channels used by consumer i [num_channels]
        consumer_j_connections: Channels used by consumer j [num_channels]

    Returns:
        Soft edge cost (negative value for shared channels)
    """
    # Find shared channels between consumers
    shared_channels_mask = (consumer_i_connections > 0) & (consumer_j_connections > 0)

    # Edge cost is negative (penalty/reward for sharing)
    soft_edge_cost = -torch.sum(gamma * shared_channels_mask.float())

    return soft_edge_cost


def gumbel_softmax_path_selection(
    edge_costs: torch.Tensor,
    temperature: float = 1.0,
    hard: bool = False
) -> torch.Tensor:
    """
    Use Gumbel-Softmax to make differentiable path selection decisions.

    This approximates the discrete decision of whether to include an edge
    in the path or not.

    Args:
        edge_costs: Tensor of edge costs for possible paths
        temperature: Temperature for Gumbel-Softmax (lower = more discrete)
        hard: If True, use straight-through estimator

    Returns:
        Soft selection probabilities
    """
    # Add small noise for numerical stability
    eps = 1e-10

    # Gumbel noise
    if edge_costs.requires_grad:  # Only add noise during training
        u = torch.rand_like(edge_costs)
        gumbel_noise = -torch.log(-torch.log(u + eps) + eps)
        logits = edge_costs + gumbel_noise
    else:
        logits = edge_costs

    # Softmax with temperature
    probs = F.softmax(logits / temperature, dim=-1)

    if hard:
        # Straight-through estimator: forward pass uses hard selection,
        # backward pass uses soft gradient
        index = probs.argmax(dim=-1)
        hard_probs = torch.zeros_like(probs)
        hard_probs.scatter_(-1, index.unsqueeze(-1), 1.0)
        probs = hard_probs - probs.detach() + probs

    return probs


class PathCostProxyLoss(nn.Module):
    """
    Path Cost Approximation loss for UPSCALE-aware pruning.

    This loss function approximates UPSCALE's MRAP optimization objective:
    - Maximize path cost = Σ(node_costs) + Σ(edge_costs)
    - Higher path cost = better channel arrangement = fewer memory copies

    Since we minimize loss, we return the negative of path cost.
    """

    def __init__(
        self,
        temperature: float = 1.0,
        use_gumbel: bool = True,
        edge_weight: float = 0.5
    ):
        """
        Initialize PathCostProxyLoss.

        Args:
            temperature: Temperature for Gumbel-Softmax (lower = more discrete)
            use_gumbel: Whether to use Gumbel-Softmax for path selection
            edge_weight: Weight for edge costs relative to node costs
        """
        super().__init__()
        self.temperature = temperature
        self.use_gumbel = use_gumbel
        self.edge_weight = edge_weight

    def build_adjacency_matrix(
        self,
        consumer_connections: torch.Tensor
    ) -> torch.Tensor:
        """
        Build adjacency matrix for consumer graph.

        Args:
            consumer_connections: [num_consumers, num_channels] binary matrix

        Returns:
            Adjacency matrix [num_consumers, num_consumers]
        """
        num_consumers = consumer_connections.shape[0]

        # Compute channel overlap between all consumer pairs
        # overlap[i,j] = number of channels shared by consumers i and j
        overlap = torch.mm(consumer_connections, consumer_connections.t())

        # Create adjacency: edge exists if consumers share channels
        adjacency = (overlap > 0).float()

        # Remove self-loops
        adjacency.fill_diagonal_(0)

        return adjacency

    def compute_path_cost(
        self,
        gamma: torch.Tensor,
        consumer_connections: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute approximate path cost for the consumer graph.

        This is the core of the proxy: approximating UPSCALE's discrete
        MRAP optimization with a differentiable version.

        Args:
            gamma: Channel importance scores [num_channels]
            consumer_connections: [num_consumers, num_channels] connection matrix

        Returns:
            Approximate path cost (scalar)
        """
        num_consumers = consumer_connections.shape[0]
        if num_consumers == 0:
            return torch.tensor(0.0, dtype=gamma.dtype, device=gamma.device)

        # Build adjacency matrix
        adjacency = self.build_adjacency_matrix(consumer_connections)

        # Calculate all node costs
        node_costs = []
        for i in range(num_consumers):
            cost = calculate_soft_node_cost(gamma, consumer_connections[i])
            node_costs.append(cost)
        node_costs = torch.stack(node_costs)

        # Calculate all edge costs
        total_edge_cost = 0.0
        edge_count = 0

        for i in range(num_consumers):
            for j in range(num_consumers):
                if adjacency[i, j] > 0:
                    edge_cost = calculate_soft_edge_cost(
                        gamma,
                        consumer_connections[i],
                        consumer_connections[j]
                    )

                    if self.use_gumbel and num_consumers > 1:
                        # Use Gumbel-Softmax to decide whether to include edge
                        # Create options: [use_edge, dont_use_edge]
                        edge_options = torch.stack([
                            edge_cost,
                            torch.tensor(0.0, dtype=edge_cost.dtype, device=edge_cost.device)
                        ])
                        selection_probs = gumbel_softmax_path_selection(
                            edge_options.unsqueeze(0),
                            temperature=self.temperature
                        ).squeeze(0)
                        edge_contribution = selection_probs[0] * edge_cost
                    else:
                        # Simple weighted version without Gumbel-Softmax
                        edge_contribution = edge_cost * self.edge_weight

                    total_edge_cost += edge_contribution
                    edge_count += 1

        # Normalize edge cost by number of edges to prevent scale issues
        if edge_count > 0:
            total_edge_cost = total_edge_cost / edge_count

        # Total path cost: sum of node costs + weighted edge costs
        # Node costs are positive (channels in path)
        # Edge costs are negative (shared channels reduce memory copies)
        path_cost = torch.sum(node_costs) + total_edge_cost

        return path_cost

    def forward(
        self,
        gamma: torch.Tensor,
        consumer_connections: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute Path Cost Approximation loss.

        Args:
            gamma: Channel importance scores [num_channels] or list of such tensors
            consumer_connections: Consumer connection matrix [num_consumers, num_channels]
                                 or list of such matrices

        Returns:
            Loss value (negative path cost, since we want to maximize path cost)
        """
        # Handle batch processing (list of layers)
        if isinstance(gamma, list):
            total_loss = 0.0
            for g, conn in zip(gamma, consumer_connections):
                path_cost = self.compute_path_cost(g, conn)
                total_loss += -path_cost  # Negative because we minimize loss
            return total_loss / len(gamma)  # Average over layers
        else:
            # Single layer
            path_cost = self.compute_path_cost(gamma, consumer_connections)

            # Return negative because:
            # - UPSCALE maximizes path cost
            # - We minimize loss
            # - Therefore: loss = -path_cost
            return -path_cost


class HybridPathCostLoss(nn.Module):
    """
    Hybrid loss combining task accuracy with Path Cost Approximation.

    This replaces the Channel Intersection Entropy with a more accurate
    approximation of UPSCALE's actual optimization objective.
    """

    def __init__(
        self,
        temperature: float = 1.0,
        sparsity_weight: float = 1e-4,
        path_cost_weight: float = 1e-3
    ):
        """
        Initialize HybridPathCostLoss.

        Args:
            temperature: Temperature for Gumbel-Softmax
            sparsity_weight: Weight for sparsity regularization
            path_cost_weight: Weight for path cost approximation
        """
        super().__init__()
        self.path_cost_loss = PathCostProxyLoss(temperature=temperature)
        self.sparsity_weight = sparsity_weight
        self.path_cost_weight = path_cost_weight

    def forward(
        self,
        task_loss: torch.Tensor,
        gamma_list: List[torch.Tensor],
        connections_list: List[torch.Tensor]
    ) -> torch.Tensor:
        """
        Compute hybrid loss.

        Args:
            task_loss: Task-specific loss (e.g., cross-entropy)
            gamma_list: List of gamma tensors for each layer
            connections_list: List of consumer connection matrices

        Returns:
            Total hybrid loss
        """
        # Sparsity regularization: encourage channel pruning
        sparsity_loss = sum(torch.mean(gamma) for gamma in gamma_list) / len(gamma_list)

        # Path cost approximation: optimize for UPSCALE efficiency
        path_cost_loss = self.path_cost_loss(gamma_list, connections_list)

        # Combine losses
        total_loss = (
            task_loss +
            self.sparsity_weight * sparsity_loss +
            self.path_cost_weight * path_cost_loss
        )

        return total_loss