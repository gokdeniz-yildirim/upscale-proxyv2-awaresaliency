"""
UPSCALE-Aware Proxy Loss Functions
===================================

This module implements differentiable proxy metrics to estimate UPSCALE export costs
during the pruning process, enabling end-to-end optimization.

Based on "UPSCALE-Odaklı Budama: Türevlenebilir Proxy Yaklaşımı ile Uçtan Uca Optimizasyon"

Key Components:
1. Channel Intersection Entropy - Measures entropy of channel usage patterns
2. Contiguity Score - Measures how channels form contiguous groups

Mathematical Foundation:
L_total(W, M) = L_task(f(x, W; M)) + λ_s * C_sparsity(M) + λ_l * C_latency(M)

Where:
- L_task: Main task loss (e.g., cross-entropy)
- C_sparsity: Sparsity regularization
- C_latency: Estimated latency cost (proxy metric)
- λ_s, λ_l: Balance hyperparameters
"""

import torch
import torch.nn as nn
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List, Tuple
import logging

logger = logging.getLogger(__name__)


@dataclass
class ProxyLossConfig:
    """
    Configuration for proxy loss metrics.

    This dataclass centralizes all configuration parameters for the proxy loss
    calculator, making it easier to manage and extend the configuration.

    Attributes:
        epsilon: Small value for numerical stability (default: 1e-8)
        tau: Threshold parameter for sigmoid in contiguity score (default: 0.5)
        sigma: Sigmoid sharpness for contiguity score (default: 0.1)
        alpha: Exponent for contiguity group size reward (default: 1.5)
        entropy_weight: Weight for entropy loss in combined loss (default: 1.0)
        contiguity_weight: Weight for contiguity loss in combined loss (default: 1.0)
        use_advanced_contiguity: Use advanced group-based contiguity formula (default: False)
        contiguity_alpha: Exponent for group size in advanced formula (default: 1.5)
    """
    epsilon: float = 1e-8
    tau: float = 0.5
    sigma: float = 0.1
    alpha: float = 1.5
    entropy_weight: float = 1.0
    contiguity_weight: float = 1.0
    use_advanced_contiguity: bool = False
    contiguity_alpha: float = 1.5

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary for logging."""
        return {
            'epsilon': self.epsilon,
            'tau': self.tau,
            'sigma': self.sigma,
            'alpha': self.alpha,
            'entropy_weight': self.entropy_weight,
            'contiguity_weight': self.contiguity_weight,
            'use_advanced_contiguity': self.use_advanced_contiguity,
            'contiguity_alpha': self.contiguity_alpha
        }


class ProxyLossCalculator:
    """
    Unified calculator for UPSCALE-aware proxy loss metrics.

    This class consolidates all proxy metrics for estimating UPSCALE export costs,
    providing a clean interface for computing differentiable losses that guide
    pruning decisions toward better export efficiency.

    The calculator supports:
    1. Channel Intersection Entropy: Measures channel usage pattern diversity
    2. Contiguity Score: Measures channel grouping quality (future implementation)

    Example:
        >>> config = ProxyLossConfig(epsilon=1e-8)
        >>> calculator = ProxyLossCalculator(config)
        >>> gamma = torch.tensor([1.0, 1.0, 1.0, 1.0], requires_grad=True)
        >>> connections = torch.tensor([[1, 1, 0, 0], [0, 1, 1, 0]], dtype=torch.float32)
        >>> loss = calculator.compute(gamma, connections)
    """

    def __init__(self, config: Optional[ProxyLossConfig] = None):
        """
        Initialize the ProxyLossCalculator with configuration.

        Args:
            config: ProxyLossConfig instance. If None, uses default configuration.
        """
        self.config = config or ProxyLossConfig()
        logger.debug(f"ProxyLossCalculator initialized with config: {self.config.to_dict()}")

    def compute(self,
                gamma: torch.Tensor,
                consumer_connections: torch.Tensor,
                return_components: bool = False) -> torch.Tensor:
        """
        Compute the total proxy loss for UPSCALE-aware pruning.

        This is the main entry point for calculating proxy losses. It combines
        all individual metrics into a weighted total loss.

        Args:
            gamma: Channel importance scores, shape (num_channels,)
            consumer_connections: Binary matrix indicating channel-consumer relationships
                                 Shape: (num_consumers, num_channels)
                                 consumer_connections[j, i] = 1 if consumer j uses channel i
            return_components: If True, returns dictionary with individual components

        Returns:
            If return_components is False: Total proxy loss (scalar tensor)
            If return_components is True: Dict with 'total', 'entropy', and 'contiguity' losses
        """
        # Calculate individual loss components
        entropy_loss = self._calculate_entropy(gamma, consumer_connections)

        # TODO: Implement contiguity score
        contiguity_loss = self._calculate_contiguity(gamma)

        # Combine losses with weights
        total_loss = (
            self.config.entropy_weight * entropy_loss +
            self.config.contiguity_weight * contiguity_loss
        )

        if return_components:
            return {
                'total': total_loss,
                'entropy': entropy_loss,
                'contiguity': contiguity_loss
            }

        return total_loss

    def _calculate_entropy(self,
                          gamma: torch.Tensor,
                          consumer_connections: torch.Tensor) -> torch.Tensor:
        """
        Calculate Channel Intersection Entropy (private method).

        This metric measures the entropy of channel usage patterns across consumers.
        Lower entropy indicates consumers use similar channels (easier UPSCALE reordering),
        while higher entropy indicates diverse usage (harder reordering).

        Mathematical formulation:
        1. w_i = Σ_j consumer_connections[j, i] (channel usage weights)
        2. p_i(γ) = (γ_i * w_i) / Σ_k (γ_k * w_k) (soft usage probabilities)
        3. L_entropy(γ) = -Σ_i p_i(γ) · log(p_i(γ) + ε) (Shannon entropy)

        Args:
            gamma: Channel importance scores, shape (num_channels,)
            consumer_connections: Binary matrix of channel-consumer relationships

        Returns:
            Entropy value (scalar tensor)
        """
        # Calculate channel usage weights (how many consumers use each channel)
        channel_usage_weights = torch.sum(consumer_connections, dim=0)

        # Calculate "soft" channel usage (modulated by importance scores)
        soft_channel_usage = gamma * channel_usage_weights

        # Calculate probability distribution
        total_soft_usage = torch.sum(soft_channel_usage) + self.config.epsilon
        probabilities = soft_channel_usage / total_soft_usage

        # Calculate Shannon entropy (only for positive probabilities)
        positive_probs = probabilities[probabilities > 0]

        if positive_probs.numel() > 0:
            entropy = -torch.sum(
                positive_probs * torch.log(positive_probs + self.config.epsilon)
            )
        else:
            # If no positive probabilities, entropy is 0
            entropy = torch.tensor(0.0, dtype=gamma.dtype, device=gamma.device)

        return entropy

    def _calculate_contiguity(self, gamma: torch.Tensor) -> torch.Tensor:
        """
        Calculate Contiguity Score (private method).

        This metric measures how well active channels form contiguous groups.
        Higher scores indicate better grouping (more efficient for UPSCALE).

        Mathematical formulation:
        Simple version: L_contiguity(γ) = -Σ_i a_i(γ) · a_{i+1}(γ)
        Advanced version: L_contiguity(γ) = -Σ_g (size_g(γ))^α

        Args:
            gamma: Channel importance scores, shape (num_channels,)

        Returns:
            Contiguity loss (scalar tensor)
        """
        # Calculate soft activation probabilities
        # a_i(γ) = sigmoid((γ_i - τ) / σ)
        activation_probs = torch.sigmoid((gamma - self.config.tau) / self.config.sigma)

        if self.config.use_advanced_contiguity:
            # Advanced formulation: reward larger contiguous groups
            # Find contiguous groups of active channels
            groups = self._find_contiguous_groups(activation_probs)

            # Calculate loss as negative sum of group_size^alpha
            contiguity_score = torch.tensor(0.0, dtype=gamma.dtype, device=gamma.device)
            for group_size in groups:
                if group_size > 0:
                    contiguity_score = contiguity_score - torch.pow(
                        torch.tensor(group_size, dtype=gamma.dtype, device=gamma.device),
                        self.config.contiguity_alpha
                    )

            return contiguity_score
        else:
            # Simple formulation: sum of adjacent products
            # Calculate products of adjacent channel activations
            adjacent_products = activation_probs[:-1] * activation_probs[1:]

            # Return negative sum (contiguity loss)
            # L_contiguity = -Σ_i a_i(γ) · a_{i+1}(γ)
            contiguity_score = -torch.sum(adjacent_products)

            return contiguity_score

    def _find_contiguous_groups(self, activation_probs: torch.Tensor, threshold: float = 0.5) -> List[int]:
        """
        Find contiguous groups of active channels.

        Args:
            activation_probs: Soft activation probabilities for each channel
            threshold: Threshold for considering a channel as active

        Returns:
            List of group sizes
        """
        # Convert soft probabilities to binary active/inactive
        active_channels = (activation_probs > threshold).float()

        groups = []
        current_group_size = 0

        for i in range(len(active_channels)):
            if active_channels[i] > 0:
                current_group_size += 1
            else:
                if current_group_size > 0:
                    groups.append(current_group_size)
                    current_group_size = 0

        # Don't forget the last group if it extends to the end
        if current_group_size > 0:
            groups.append(current_group_size)

        return groups

    def channel_intersection_entropy(self,
                                    gamma: torch.Tensor,
                                    consumer_connections: torch.Tensor) -> torch.Tensor:
        """
        Public interface for channel intersection entropy calculation.

        This method is provided for backward compatibility and direct access
        to the entropy metric when needed.

        Args:
            gamma: Channel importance scores
            consumer_connections: Channel-consumer relationship matrix

        Returns:
            Entropy value (scalar tensor)
        """
        return self._calculate_entropy(gamma, consumer_connections)

    def contiguity_score(self, gamma: torch.Tensor) -> torch.Tensor:
        """
        Public interface for contiguity score calculation.

        This method is provided for backward compatibility and direct access
        to the contiguity metric when needed.

        Args:
            gamma: Channel importance scores

        Returns:
            Contiguity score (scalar tensor)
        """
        return self._calculate_contiguity(gamma)


class ChannelImportanceExtractor:
    """
    Extracts channel importance scores from a pruned model.

    This class analyzes the model to determine which channels are active
    (non-zero) and their relative importance for proxy metric calculation.
    """

    @staticmethod
    def extract_gamma(model: nn.Module) -> Dict[str, torch.Tensor]:
        """
        Extract channel importance scores (gamma) from model weights.

        Args:
            model: PyTorch model with potentially pruned channels

        Returns:
            Dictionary mapping layer names to gamma tensors
        """
        gamma_dict = {}

        for name, module in model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                # Extract importance based on weight magnitudes
                weight = module.weight.data
                if isinstance(module, nn.Conv2d):
                    # For Conv2d: importance per output channel
                    gamma = weight.norm(dim=(1, 2, 3))
                else:
                    # For Linear: importance per output neuron
                    gamma = weight.norm(dim=1)

                gamma_dict[name] = gamma

        return gamma_dict


# ConsumerAnalyzer removed - use the full implementation from models.graph_analyzer module