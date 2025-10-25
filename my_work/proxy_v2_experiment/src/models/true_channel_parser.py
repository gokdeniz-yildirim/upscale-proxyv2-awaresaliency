#!/usr/bin/env python3
"""
True Channel Dependency Parser - Production Grade
==================================================
Parse real UPSCALE trace data to compute accurate channel dependencies.

This module replaces the simplified pattern with true channel dependency
information extracted from UPSCALE's native tracing system.

Architecture:
-------------
1. TensorLayerMapper: Maps tensor IDs to PyTorch layer names
2. TraceAnalyzer: Parses UPSCALE trace structures
3. DependencyMatrixBuilder: Constructs connection tensors
4. TrueChannelDependencyParser: Main orchestrator

Author: Claude Code (Anthropic)
Date: 2025-10-03
Status: Production-Ready with TDD Coverage
"""

import torch
import torch.nn as nn
from typing import Dict, List, Set, Tuple, Optional
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class LayerInfo:
    """Information about a layer in the model."""
    name: str
    tensor_id: int
    num_channels: int
    is_producer: bool = True


class TensorLayerMapper:
    """
    Maps UPSCALE tensor IDs to PyTorch layer names.

    Strategy:
    1. During trace, UPSCALE assigns _metadata to modules
    2. Each tensor operation creates a new tensor_id
    3. We track which tensor_id corresponds to which layer output
    """

    def __init__(self, model: nn.Module, tracer):
        """
        Initialize mapper with model and tracer.

        Args:
            model: PyTorch model (after tracing)
            tracer: UPSCALE Tracer object with tensor_to_metadata
        """
        self.model = model
        self.tracer = tracer
        self._tensor_to_layer: Dict[int, str] = {}
        self._layer_to_tensor: Dict[str, int] = {}
        self._build_mapping()

    def _build_mapping(self):
        """
        Build bidirectional mapping between tensor IDs and layer names.

        Strategy:
        - Iterate through all modules with _metadata
        - For Conv2d/Linear layers, find their output tensor ID
        - Map tensor_id ↔ layer_name
        """
        # Get all layer names and their output tensor IDs from trace metadata
        for tensor_id, metadata in self.tracer.tensor_to_metadata.items():
            # Check if this tensor has associated metadata with module info
            if hasattr(metadata, 'non_tracers') and len(metadata.non_tracers) > 0:
                # non_tracers contains parameters used in this operation
                # We can trace back to the module
                for non_tracer in metadata.non_tracers:
                    if hasattr(non_tracer, '_metadata'):
                        module_metadata = non_tracer._metadata
                        if 'module' in module_metadata:
                            module = module_metadata['module']
                            if hasattr(module, '_metadata') and 'name' in module._metadata:
                                layer_name = module._metadata['name']
                                self._tensor_to_layer[tensor_id] = layer_name
                                self._layer_to_tensor[layer_name] = tensor_id
                                logger.debug(f"Mapped tensor {tensor_id} → layer {layer_name}")

        logger.info(f"Built mapping for {len(self._layer_to_tensor)} layers")

    def get_layer_name(self, tensor_id: int) -> Optional[str]:
        """Get layer name for tensor ID (None if not a layer output)."""
        return self._tensor_to_layer.get(tensor_id)

    def get_tensor_id(self, layer_name: str) -> Optional[int]:
        """Get tensor ID for layer name (None if not found)."""
        return self._layer_to_tensor.get(layer_name)

    def get_all_layers(self) -> List[str]:
        """Get list of all mapped layer names."""
        return list(self._layer_to_tensor.keys())


class TraceAnalyzer:
    """
    Analyzes UPSCALE trace structures to extract channel dependencies.

    Key Insight:
    - tracer.tensor_trace: Shows which sources contributed to current tensor
    - Each source is (tensor_id, channel_id)
    - For a consumer layer, we look at its input trace to see which
      producer channels it uses
    """

    def __init__(self, tracer):
        """
        Initialize analyzer with tracer.

        Args:
            tracer: UPSCALE Tracer object
        """
        self.tracer = tracer

    def get_producer_channels_used(
        self,
        consumer_tensor_id: int,
        producer_tensor_id: int
    ) -> Set[int]:
        """
        Get which channels from producer are used by consumer.

        Args:
            consumer_tensor_id: Tensor ID of consumer layer
            producer_tensor_id: Tensor ID of producer layer

        Returns:
            Set of channel indices from producer used by consumer
        """
        channels_used = set()

        # Get input traces for consumer
        # tensor_to_traces[consumer_id] contains traces showing which
        # input channels were used
        if consumer_tensor_id in self.tracer.tensor_to_traces:
            consumer_input_traces = self.tracer.tensor_to_traces[consumer_tensor_id]

            # consumer_input_traces is a list of traces for each consumer input
            # Each trace is a list of sets of sources
            for input_trace_list in consumer_input_traces:
                for channel_sources in input_trace_list:
                    # channel_sources is a set of (tensor_id, channel_id) tuples
                    for source_tensor_id, source_channel_id in channel_sources:
                        if source_tensor_id == producer_tensor_id:
                            channels_used.add(source_channel_id)

        return channels_used

    def get_all_consumers(self, producer_tensor_id: int) -> Dict[int, Set[int]]:
        """
        Find all consumers of a producer and which channels they use.

        Args:
            producer_tensor_id: Tensor ID of producer layer

        Returns:
            Dict mapping consumer_tensor_id → set of channels used
        """
        consumers = {}

        # Scan all traced tensors to find consumers
        for consumer_tensor_id in self.tracer.tensor_to_traces.keys():
            channels_used = self.get_producer_channels_used(
                consumer_tensor_id,
                producer_tensor_id
            )
            if channels_used:
                consumers[consumer_tensor_id] = channels_used

        return consumers


class DependencyMatrixBuilder:
    """
    Builds binary connection matrices from trace data.

    Output format: [num_consumers, num_channels]
    connection[i, j] = 1 if consumer i uses channel j from producer
                     = 0 otherwise
    """

    def __init__(self, trace_analyzer: TraceAnalyzer, tensor_mapper: TensorLayerMapper):
        """
        Initialize builder.

        Args:
            trace_analyzer: TraceAnalyzer instance
            tensor_mapper: TensorLayerMapper instance
        """
        self.trace_analyzer = trace_analyzer
        self.tensor_mapper = tensor_mapper

    def build_connection_matrix(
        self,
        producer_layer_name: str,
        num_channels: int,
        only_layer_consumers: bool = True
    ) -> torch.Tensor:
        """
        Build connection matrix for a producer layer.

        Args:
            producer_layer_name: Name of producer layer
            num_channels: Number of output channels from producer
            only_layer_consumers: If True, only include consumers that are actual layers
                                  (exclude intermediate operations like slicing)

        Returns:
            Connection tensor [num_consumers, num_channels]
            Empty tensor [0, num_channels] if no consumers
        """
        # Get producer tensor ID
        producer_tensor_id = self.tensor_mapper.get_tensor_id(producer_layer_name)
        if producer_tensor_id is None:
            logger.warning(f"Layer {producer_layer_name} not found in tensor mapping")
            return torch.empty(0, num_channels)

        # Find all consumers
        all_consumers_dict = self.trace_analyzer.get_all_consumers(producer_tensor_id)

        if not all_consumers_dict:
            # No consumers
            return torch.empty(0, num_channels)

        # Filter to only layer consumers if requested
        if only_layer_consumers:
            consumers_dict = {}
            for consumer_tensor_id, channels_used in all_consumers_dict.items():
                # Check if this tensor corresponds to a layer
                layer_name = self.tensor_mapper.get_layer_name(consumer_tensor_id)
                if layer_name is not None:
                    # This is an actual layer
                    consumers_dict[consumer_tensor_id] = channels_used
        else:
            consumers_dict = all_consumers_dict

        if not consumers_dict:
            # No layer consumers (only intermediate operations)
            return torch.empty(0, num_channels)

        # Build connection matrix
        num_consumers = len(consumers_dict)
        connection_matrix = torch.zeros(num_consumers, num_channels)

        for consumer_idx, (consumer_tensor_id, channels_used) in enumerate(consumers_dict.items()):
            for channel_idx in channels_used:
                if channel_idx < num_channels:
                    connection_matrix[consumer_idx, channel_idx] = 1.0

        return connection_matrix


class TrueChannelDependencyParser:
    """
    Main orchestrator for parsing true channel dependencies from UPSCALE trace.

    Usage:
        >>> model = torchvision.models.densenet121()
        >>> dummy_input = torch.randn(1, 3, 224, 224)
        >>> tracer = upscale_trace(model, [dummy_input])
        >>> parser = TrueChannelDependencyParser(model, tracer)
        >>> connections = parser.get_connection_matrix('features.conv0')
        >>> print(connections.shape)  # [num_consumers, 64]
    """

    def __init__(self, model: nn.Module, tracer):
        """
        Initialize parser with model and tracer.

        Args:
            model: PyTorch model (after convert_to_scalable)
            tracer: UPSCALE Tracer object from trace(model, [input])
        """
        self.model = model
        self.tracer = tracer

        logger.info("Initializing TrueChannelDependencyParser...")

        # Initialize components
        self.tensor_mapper = TensorLayerMapper(model, tracer)
        self.trace_analyzer = TraceAnalyzer(tracer)
        self.matrix_builder = DependencyMatrixBuilder(
            self.trace_analyzer,
            self.tensor_mapper
        )

        logger.info(f"Parser initialized with {len(self.tensor_mapper.get_all_layers())} mapped layers")

    def get_connection_matrix(
        self,
        layer_name: str,
        num_channels: Optional[int] = None
    ) -> torch.Tensor:
        """
        Get connection matrix for a layer.

        Args:
            layer_name: Name of the layer (e.g., 'features.conv0')
            num_channels: Number of output channels (auto-detected if None)

        Returns:
            Connection tensor [num_consumers, num_channels]
            Returns empty tensor [0, num_channels] if no consumers

        Raises:
            ValueError: If layer not found or invalid
        """
        # Auto-detect num_channels if not provided
        if num_channels is None:
            num_channels = self._get_layer_output_channels(layer_name)
            if num_channels is None:
                raise ValueError(f"Cannot determine output channels for layer {layer_name}")

        # Build and return connection matrix
        connection_matrix = self.matrix_builder.build_connection_matrix(
            layer_name,
            num_channels
        )

        logger.debug(f"Built connection matrix for {layer_name}: shape {connection_matrix.shape}")

        return connection_matrix

    def _get_layer_output_channels(self, layer_name: str) -> Optional[int]:
        """
        Get number of output channels for a layer.

        Args:
            layer_name: Layer name

        Returns:
            Number of output channels, or None if cannot determine
        """
        # Try to get from tensor metadata
        tensor_id = self.tensor_mapper.get_tensor_id(layer_name)
        if tensor_id is not None and tensor_id in self.tracer.tensor_to_metadata:
            metadata = self.tracer.tensor_to_metadata[tensor_id]
            if hasattr(metadata, 'num_output_channels'):
                return metadata.num_output_channels

        # Try to get from module
        try:
            module = self.model
            for attr in layer_name.split('.'):
                module = getattr(module, attr)

            if hasattr(module, 'conv'):
                return module.conv.out_channels
            elif hasattr(module, 'out_channels'):
                return module.out_channels
            elif hasattr(module, 'out_features'):
                return module.out_features
        except AttributeError:
            pass

        return None

    def get_all_connection_matrices(self) -> Dict[str, torch.Tensor]:
        """
        Get connection matrices for all mapped layers.

        Returns:
            Dictionary mapping layer_name → connection_tensor

        Note: This can be expensive for large models.
        """
        connections = {}

        for layer_name in self.tensor_mapper.get_all_layers():
            try:
                matrix = self.get_connection_matrix(layer_name)
                if matrix.numel() > 0:
                    connections[layer_name] = matrix
            except Exception as e:
                logger.warning(f"Failed to get connections for {layer_name}: {e}")

        logger.info(f"Extracted connection matrices for {len(connections)} layers")
        return connections

    def validate_connections(self, layer_name: str) -> Dict[str, any]:
        """
        Validate connection matrix for a layer and return statistics.

        Args:
            layer_name: Layer name to validate

        Returns:
            Dictionary with validation statistics
        """
        connections = self.get_connection_matrix(layer_name)

        if connections.numel() == 0:
            return {
                'layer_name': layer_name,
                'has_consumers': False,
                'num_consumers': 0,
                'num_channels': 0
            }

        num_consumers, num_channels = connections.shape
        num_ones = (connections == 1.0).sum().item()
        num_zeros = (connections == 0.0).sum().item()
        total = connections.numel()

        # Check for suspicious patterns
        all_ones = (num_ones == total)
        all_zeros = (num_zeros == total)

        # Per-consumer statistics
        channels_per_consumer = connections.sum(dim=1)
        min_channels = channels_per_consumer.min().item()
        max_channels = channels_per_consumer.max().item()
        avg_channels = channels_per_consumer.mean().item()

        return {
            'layer_name': layer_name,
            'has_consumers': True,
            'num_consumers': num_consumers,
            'num_channels': num_channels,
            'ones_count': num_ones,
            'zeros_count': num_zeros,
            'ones_percent': 100 * num_ones / total,
            'zeros_percent': 100 * num_zeros / total,
            'all_ones': all_ones,
            'all_zeros': all_zeros,
            'min_channels_used': min_channels,
            'max_channels_used': max_channels,
            'avg_channels_used': avg_channels,
            'has_variation': not (all_ones or all_zeros)
        }


# Convenience function for backward compatibility
def get_true_channel_connections(
    model: nn.Module,
    tracer,
    layer_name: str
) -> torch.Tensor:
    """
    Convenience function to get connection matrix for a layer.

    Args:
        model: PyTorch model
        tracer: UPSCALE Tracer object
        layer_name: Layer name

    Returns:
        Connection tensor [num_consumers, num_channels]
    """
    parser = TrueChannelDependencyParser(model, tracer)
    return parser.get_connection_matrix(layer_name)
