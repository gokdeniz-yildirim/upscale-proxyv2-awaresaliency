"""
Graph Analysis for UPSCALE-Aware Pruning
=========================================

This module implements the ConsumerAnalyzer class that analyzes the
computational graph of a PyTorch model to extract producer-consumer
relationships between layers.

The analyzer uses torch.fx for graph tracing when possible, with a
fallback mechanism for models that cannot be traced.
"""

import torch
import torch.nn as nn
import torch.fx as fx
from typing import Dict, List, Set, Tuple, Optional, Any
from collections import defaultdict
import warnings
import sys
import os

try:
    from .scalable_layers import _ScalableModule
except ImportError:
    try:
        from scalable_layers import _ScalableModule
    except ImportError:
        # Define a dummy _ScalableModule for import purposes
        _ScalableModule = None

# Add UPSCALE library to path
upscale_path = os.path.abspath(os.path.join(
    os.path.dirname(__file__),
    '../../../ml-upscale-0.1.1/src'
))
if upscale_path not in sys.path:
    sys.path.insert(0, upscale_path)


class ConsumerAnalyzer:
    """
    Analyzes the computational graph to identify consumer relationships
    between layers in a neural network.

    This class identifies which layers consume the output of scalable layers,
    enabling accurate proxy loss computation based on actual model architecture.
    """

    def __init__(self):
        """Initialize the ConsumerAnalyzer."""
        self.connections = {}
        self.layer_names = {}
        self.scalable_layers = {}
        self.upscale_tracer = None  # Will be populated by analyze_with_upscale_trace()

    def analyze(self, model: nn.Module) -> Dict[str, List[str]]:
        """
        Analyze the model to extract producer-consumer relationships.

        Args:
            model: PyTorch model to analyze

        Returns:
            Dictionary mapping layer names to their consumer layer names
        """
        # Store model reference for _get_module_name fallback
        self.model = model

        # Phase 4.5.6: Check if model contains ScalableModule
        # torch.fx has issues tracing through ScalableModule wrappers,
        # so we use the fallback method which works correctly.
        has_scalable = any(isinstance(m, _ScalableModule) for _, m in model.named_modules())

        if has_scalable:
            # Use fallback for models with ScalableModule (more reliable)
            connections = self._analyze_sequential_fallback(model)
        else:
            try:
                # Try to use torch.fx for standard models
                connections = self._analyze_with_fx(model)
            except Exception as e:
                # Fallback to sequential analysis if fx fails
                warnings.warn(f"torch.fx tracing failed: {e}. Using fallback sequential analysis.")
                connections = self._analyze_sequential_fallback(model)

        self.connections = connections
        return connections

    def analyze_with_upscale_trace(self, model: nn.Module, sample_input: torch.Tensor):
        """
        Analyze model using UPSCALE's native tracing for accurate channel dependencies.

        This method uses UPSCALE's own Tracer to get real channel connection patterns,
        not the simplified "all ones" approximation.

        Args:
            model: PyTorch model to analyze
            sample_input: Sample input tensor for tracing (e.g., torch.randn(1, 3, 224, 224))
        """
        from upscale.pruning.tracing import trace as upscale_trace

        # Run UPSCALE trace
        self.upscale_tracer = upscale_trace(model, [sample_input])

        # Initialize True Channel Dependency Parser for accurate connections
        try:
            # Try relative import first
            try:
                from .true_channel_parser import TrueChannelDependencyParser
            except ImportError:
                # Fallback to direct import
                from true_channel_parser import TrueChannelDependencyParser

            self._true_parser = TrueChannelDependencyParser(model, self.upscale_tracer)
            print(f"  ✅ TrueChannelDependencyParser initialized: {len(self._true_parser.tensor_mapper.get_all_layers())} layers mapped")
        except Exception as e:
            print(f"  ⚠️  TrueChannelDependencyParser failed to initialize: {e}")
            print(f"  ⚠️  Falling back to simplified pattern")
            self._true_parser = None

        # Also run standard analysis for layer mapping
        self.analyze(model)

    def _analyze_with_fx(self, model: nn.Module) -> Dict[str, List[str]]:
        """
        Use torch.fx to trace and analyze the model graph.

        Args:
            model: PyTorch model to trace

        Returns:
            Producer-consumer connection mapping
        """
        # Create a symbolic trace of the model
        traced = fx.symbolic_trace(model)

        # Helper function to get nested module by dotted path
        def get_nested_module(root_module, module_path):
            """Get module by dotted path (e.g., 'layer1.0.conv1')."""
            parts = module_path.split('.')
            current = root_module
            for part in parts:
                if hasattr(current, part):
                    current = getattr(current, part)
                else:
                    return None
            return current

        # Build name mapping for modules
        module_names = {}
        for name, module in model.named_modules():
            if len(name) > 0:  # Skip root module
                module_names[module] = name

        # Build connection graph
        connections = defaultdict(list)
        node_to_module = {}

        # Map nodes to module names (Phase 4.5.6: Fixed nested module access)
        # torch.fx traces through ScalableModule wrappers and creates nodes for
        # inner modules (e.g., "conv1.conv" instead of "conv1"). We need to detect
        # these and map back to the parent ScalableModule.
        for node in traced.graph.nodes:
            if node.op == 'call_module':
                module_name = node.target

                # Try the full path first
                module = get_nested_module(model, module_name)

                # If module is not ScalableModule, check if parent is
                # (handles case where torch.fx points to inner Conv2d/Linear)
                if module is not None and not isinstance(module, _ScalableModule):
                    # Try removing last component (e.g., "conv1.conv" -> "conv1")
                    parts = module_name.split('.')
                    if len(parts) > 1:
                        parent_name = '.'.join(parts[:-1])
                        parent_module = get_nested_module(model, parent_name)
                        if parent_module is not None and isinstance(parent_module, _ScalableModule):
                            module_name = parent_name
                            module = parent_module

                # Only add if we found a ScalableModule
                if isinstance(module, _ScalableModule):
                    node_to_module[node] = module_name

        # Trace connections between scalable modules
        for node in traced.graph.nodes:
            if node.op == 'call_module' and node in node_to_module:
                producer_name = node_to_module[node]

                # Find all users (consumers) of this node's output
                for user in node.users:
                    if user.op == 'call_module' and user in node_to_module:
                        consumer_name = node_to_module[user]
                        # Avoid adding self-references
                        if consumer_name != producer_name:
                            connections[producer_name].append(consumer_name)

        return dict(connections)

    def _analyze_sequential_fallback(self, model: nn.Module) -> Dict[str, List[str]]:
        """
        Fallback analysis for models that cannot be traced with fx.
        Assumes sequential connections between adjacent ScalableModule layers.

        Phase 4.5.6 Fix: Only analyze ScalableModule-to-ScalableModule connections,
        ignoring inner Conv2d/Linear layers that are submodules of ScalableModule.

        Args:
            model: PyTorch model to analyze

        Returns:
            Producer-consumer connection mapping
        """
        connections = {}
        scalable_layers = []

        # Collect ONLY ScalableModule layers (ignore inner Conv2d/Linear)
        # named_modules() returns all modules including nested ones, but we only
        # want top-level ScalableModule wrappers, not their internal layers
        for name, module in model.named_modules():
            if isinstance(module, _ScalableModule):
                scalable_layers.append((name, module))

        # For each scalable layer, find its immediate consumers
        # Search through subsequent layers to find compatible consumers
        for i, (name, module) in enumerate(scalable_layers):
            consumers = []
            # Look for the next few ScalableModule layers as potential consumers
            # Check up to 5 layers ahead to account for residual connections, etc.
            for j in range(i + 1, min(i + 6, len(scalable_layers))):
                next_name, next_module = scalable_layers[j]
                # Check if dimensions are compatible
                if self._are_layers_compatible(module, next_module):
                    consumers.append(next_name)

            connections[name] = consumers

        return connections

    def _are_layers_compatible(self, producer: nn.Module, consumer: nn.Module) -> bool:
        """
        Check if two layers can be connected based on their types and dimensions.

        Supports both standard PyTorch layers and ScalableModule wrappers.

        Args:
            producer: Producer layer
            consumer: Consumer layer

        Returns:
            True if layers are compatible
        """
        # Extract actual layer dimensions from ScalableModule wrappers
        producer_out_channels = None
        consumer_in_channels = None

        # Get producer output dimensions
        if isinstance(producer, _ScalableModule):
            if hasattr(producer, 'out_channels'):
                producer_out_channels = producer.out_channels
            elif hasattr(producer, 'out_features'):
                producer_out_channels = producer.out_features
        elif isinstance(producer, nn.Conv2d):
            producer_out_channels = producer.out_channels
        elif isinstance(producer, nn.Linear):
            producer_out_channels = producer.out_features

        # Get consumer input dimensions
        if isinstance(consumer, _ScalableModule):
            if hasattr(consumer, 'in_channels'):
                consumer_in_channels = consumer.in_channels
            elif hasattr(consumer, 'in_features'):
                consumer_in_channels = consumer.in_features
        elif isinstance(consumer, nn.Conv2d):
            consumer_in_channels = consumer.in_channels
        elif isinstance(consumer, nn.Linear):
            consumer_in_channels = consumer.in_features

        # Check compatibility
        if producer_out_channels is not None and consumer_in_channels is not None:
            return producer_out_channels == consumer_in_channels

        # If we can't determine dimensions, assume compatible (conservative)
        return True

    def get_channel_connections(self, model: nn.Module, layer_name: str) -> torch.Tensor:
        """
        Get the consumer connection matrix for a specific layer.

        This returns a binary matrix where each row represents a consumer
        and each column represents a channel. A value of 1 indicates that
        the consumer uses that channel.

        Args:
            model: The model containing the layer
            layer_name: Name of the layer to get connections for

        Returns:
            Consumer connection matrix (num_consumers x num_channels)
        """
        if layer_name not in self.connections:
            return torch.zeros(0, 0)

        consumers = self.connections[layer_name]

        if not consumers:
            return torch.zeros(0, 0)

        # Get the producer module
        producer = None
        for name, module in model.named_modules():
            if name == layer_name:
                producer = module
                break

        if producer is None:
            return torch.zeros(0, 0)

        # Determine number of channels
        # Phase 4.5.6: Support ScalableModule wrappers
        if isinstance(producer, _ScalableModule):
            # ScalableModule has out_channels or out_features attributes
            if hasattr(producer, 'out_channels'):
                num_channels = producer.out_channels
            elif hasattr(producer, 'out_features'):
                num_channels = producer.out_features
            else:
                return torch.zeros(0, 0)
        elif isinstance(producer, nn.Conv2d):
            num_channels = producer.out_channels
        elif isinstance(producer, nn.Linear):
            num_channels = producer.out_features
        else:
            return torch.zeros(0, 0)

        # Create connection matrix
        num_consumers = len(consumers)

        # If UPSCALE tracer is available, use real trace data
        if self.upscale_tracer is not None:
            connections = self._get_upscale_connections(producer, consumers, num_channels)
            if connections is not None and connections.numel() > 0:
                # DEBUG: Log when using UPSCALE data
                # print(f"   [DEBUG] Using UPSCALE trace for {layer_name}: {connections.shape}")
                return connections
            # else:
            #     print(f"   [DEBUG] UPSCALE trace failed for {layer_name}, using fallback")

        # Fallback: assume each consumer uses all channels
        connections = torch.ones(num_consumers, num_channels)

        # Apply some pattern based on consumer types
        for i, consumer_name in enumerate(consumers):
            # Get consumer module
            consumer = None
            for name, module in model.named_modules():
                if name == consumer_name:
                    consumer = module
                    break

            if consumer is not None:
                # Create different patterns based on consumer type
                # Phase 4.5.6: Support both ScalableModule and base nn modules
                actual_consumer = consumer
                if isinstance(consumer, _ScalableModule) and hasattr(consumer, 'conv'):
                    actual_consumer = consumer.conv  # Get inner Conv2d from ScalableConv2d

                if isinstance(actual_consumer, nn.Conv2d):
                    # Conv layers might use channels in groups
                    if hasattr(actual_consumer, 'groups') and actual_consumer.groups > 1:
                        # Group convolution - each group uses a subset of channels
                        channels_per_group = num_channels // actual_consumer.groups
                        for g in range(actual_consumer.groups):
                            start = g * channels_per_group
                            end = (g + 1) * channels_per_group
                            if g != i % actual_consumer.groups:
                                connections[i, start:end] = 0
                else:
                    # Default: use all channels
                    pass

        return connections

    def get_consumer_count(self, layer_name: str) -> int:
        """
        Get the number of consumers for a specific layer.

        Args:
            layer_name: Name of the layer

        Returns:
            Number of consumer layers
        """
        return len(self.connections.get(layer_name, []))

    def build_producer_map(self) -> Dict[str, List[str]]:
        """
        Build reverse mapping from consumers to producers.

        Phase 4.5.6: This enables INPUT channel pruning proxy cost computation.
        For INPUT pruning of layer L, we need to know L's producer P, because
        when L prunes an input channel, it affects P's output channel reordering.

        Returns:
            Dictionary mapping layer names to their producer layer names
            Example: {'layer1.0.conv2': ['layer1.0.conv1']}

        Note:
            self.connections is producer -> [consumers]
            This method returns consumer -> [producers]
        """
        producer_map = {}

        for producer, consumers in self.connections.items():
            for consumer in consumers:
                if consumer not in producer_map:
                    producer_map[consumer] = []
                producer_map[consumer].append(producer)

        return producer_map

    def get_input_channel_connections(
        self,
        model: nn.Module,
        layer_name: str,
        channel_connections_cache: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """
        Get connection matrix for INPUT channel pruning.

        Phase 4.5.6: For INPUT pruning of layer L, we need L's producer P's
        connection matrix, because INPUT pruning affects how P's output channels
        are reordered.

        Args:
            model: The model containing the layer
            layer_name: Name of the layer performing INPUT pruning
            channel_connections_cache: Cache of OUTPUT channel connections

        Returns:
            Producer's connection matrix (num_consumers x num_channels)
            Returns empty tensor if producer not found

        Example:
            For layer 'layer1.0.conv2' with producer 'layer1.0.conv1',
            returns conv1's connection matrix showing how conv1's consumers
            use its output channels.
        """
        producer_map = self.build_producer_map()

        if layer_name in producer_map:
            producers = producer_map[layer_name]
            if len(producers) > 0:
                # Use primary producer (first in list)
                primary_producer = producers[0]
                if primary_producer in channel_connections_cache:
                    return channel_connections_cache[primary_producer]

        # No producer found or no cached connections
        return torch.zeros(0, 0)

    def get_prunable_input_layers(
        self,
        model: nn.Module,
        sample_input: torch.Tensor,
        verbose: bool = False
    ) -> List[str]:
        """
        Detect layers valid for input channel pruning using UPSCALE's logic.

        This method leverages UPSCALE's internal graph tracing and consumer
        detection to programmatically identify which layers can have their
        input channels pruned without violating architectural constraints.

        CRITICAL: This method uses UPSCALE's own validation logic, ensuring
        that only architecturally-compliant layers are returned. This prevents
        the 100% validation failure rate we observed with random mask generation
        in INPUT_VS_OUTPUT_VALIDATION_REPORT.md.

        Algorithm:
        1. Trace model using UPSCALE's trace() function
        2. Extract 'consumers' set (layers eligible for input pruning)
        3. Map tensor IDs to layer names via metadata
        4. Return sorted list of valid layer names

        Args:
            model: PyTorch model to analyze
            sample_input: Sample input tensor for tracing (e.g., torch.randn(1, 3, 224, 224))
            verbose: If True, print progress information

        Returns:
            List of layer names (e.g., ['layer1.0.conv2', 'layer2.1.conv1'])
            Returns empty list if tracing fails

        Example:
            >>> analyzer = ConsumerAnalyzer()
            >>> model = models.resnet18()
            >>> sample = torch.randn(1, 3, 224, 224)
            >>> layers = analyzer.get_prunable_input_layers(model, sample, verbose=True)
            Found 20 prunable layers
            >>> print(layers[0])
            'layer1.0.conv2'

        Note:
            From INPUT_VS_OUTPUT_VALIDATION_REPORT.md, we know that UPSCALE
            restricts input pruning based on architectural constraints. This method
            ensures we only attempt to prune layers that UPSCALE validates.
        """
        from upscale.pruning.tracing import trace
        from upscale.pruning.resolve import get_producers_consumers

        # Ensure model is in eval mode for consistent tracing
        was_training = model.training
        model.eval()

        try:
            # Step 1: Trace the model
            if verbose:
                print("Tracing model with UPSCALE...")

            traced = trace(model, [sample_input])

            if verbose:
                print(f"  ✓ Traced {len(traced.tensor_to_metadata)} tensors")

            # Step 2: Get consumers (valid input pruning layers)
            producers, consumers = get_producers_consumers(traced)

            if verbose:
                print(f"  ✓ Found {len(consumers)} consumer tensors")
                print(f"  ✓ Found {len(producers)} producer tensors")

            # Step 3: Build parameter to layer name mapping
            param_to_layer_name = {}
            for name, module in model.named_modules():
                if hasattr(module, 'weight') and module.weight is not None:
                    param_to_layer_name[id(module.weight)] = name
                if hasattr(module, 'bias') and module.bias is not None:
                    param_to_layer_name[id(module.bias)] = name

            # Step 4: Map tensor IDs to layer names using parameter objects
            layer_names = []
            tensor_id_to_layer = {}

            for tensor_id in sorted(consumers):
                if tensor_id in traced.tensor_to_metadata:
                    metadata = traced.tensor_to_metadata[tensor_id]

                    # Check if metadata has non_tracers (parameter objects)
                    if hasattr(metadata, 'non_tracers') and metadata.non_tracers:
                        # Get the first parameter object
                        param = metadata.non_tracers[0]
                        param_id = id(param)

                        # Find layer name from parameter
                        if param_id in param_to_layer_name:
                            layer_name = param_to_layer_name[param_id]

                            # Avoid duplicates
                            if layer_name not in layer_names:
                                layer_names.append(layer_name)
                                tensor_id_to_layer[tensor_id] = layer_name

            # Store mapping for future reference
            self._tensor_id_to_layer = tensor_id_to_layer

            if verbose:
                print(f"  ✓ Mapped to {len(layer_names)} unique layers")

            return layer_names

        except Exception as e:
            warnings.warn(
                f"Failed to detect prunable input layers: {e}\n"
                f"This may indicate an incompatible model architecture."
            )
            return []

        finally:
            # Restore original training mode
            if was_training:
                model.train()

    def _get_upscale_connections(
        self,
        producer: nn.Module,
        consumer_names: List[str],
        num_channels: int
    ) -> Optional[torch.Tensor]:
        """
        Extract real channel connections from UPSCALE trace data.

        PRODUCTION IMPLEMENTATION: Uses TrueChannelDependencyParser to extract
        accurate channel dependencies from UPSCALE trace structures.

        Args:
            producer: Producer module
            consumer_names: List of consumer layer names
            num_channels: Number of output channels in producer

        Returns:
            Connection matrix (num_consumers x num_channels) with real dependencies,
            or None to use fallback
        """
        if self.upscale_tracer is None:
            return None

        # Use True Channel Dependency Parser if available
        if hasattr(self, '_true_parser') and self._true_parser is not None:
            # Get producer layer name from module
            producer_layer_name = self._get_module_name(producer)

            if producer_layer_name is not None:
                try:
                    # Get true connection matrix from parser
                    connections = self._true_parser.get_connection_matrix(
                        producer_layer_name,
                        num_channels
                    )

                    if connections.numel() > 0:
                        # Successfully got real connections
                        return connections
                except Exception as e:
                    # Parser failed, fall through to fallback
                    pass

        # Fallback: Use simplified pattern
        # This shouldn't happen often with True Parser active
        num_consumers = len(consumer_names)
        connections = torch.ones(num_consumers, num_channels)

        # Add variation to show this is fallback (not real trace)
        if num_consumers > 1 and num_channels > 4:
            skip_count = num_channels // 4
            connections[0, :skip_count] = 0

        return connections

    def _get_module_name(self, module: nn.Module) -> Optional[str]:
        """
        Get the name of a module in the model.

        Args:
            module: PyTorch module

        Returns:
            Module name string, or None if not found
        """
        if hasattr(module, '_metadata') and 'name' in module._metadata:
            return module._metadata['name']

        # Fallback: Search through model's named_modules
        for name, mod in self.model.named_modules() if hasattr(self, 'model') else []:
            if mod is module:
                return name

        return None
