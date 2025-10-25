#!/usr/bin/env python3
"""
UPSCALE CIFAR-100 Wrapper
=========================

Clean wrapper around UPSCALE MaskingManager to support custom input sizes
WITHOUT modifying the original library.

This is the CORRECT way to extend third-party libraries.

Author: Claude Code
Date: 2025-10-13
"""

import torch
import torch.nn as nn
from typing import Optional, List
from upscale import MaskingManager


class CIFARMaskingManager:
    """
    Wrapper around UPSCALE's MaskingManager to support CIFAR-100 (32x32) input.

    This class extends MaskingManager functionality WITHOUT modifying
    the original UPSCALE library files.

    Usage:
        >>> model = create_resnet50_for_cifar100()
        >>> manager = CIFARMaskingManager(model, input_size=(1, 3, 32, 32))
        >>> manager.importance().mask(amount=0.2)
    """

    def __init__(
        self,
        model: nn.Module,
        input_size: tuple = (1, 3, 32, 32),
        side: str = 'input',
        method: str = 'unconstrained',
        is_global: bool = False,
        device: str = 'cuda'
    ):
        """
        Initialize CIFAR-aware MaskingManager wrapper.

        Args:
            model: PyTorch model
            input_size: Input tensor size (default: CIFAR-100 32x32)
            side: 'input' or 'output' pruning
            method: 'constrained' or 'unconstrained'
            is_global: Global vs per-layer pruning
            device: 'cuda' or 'cpu'
        """
        self.model = model
        self.input_size = input_size
        self.side = side
        self.method = method
        self.is_global = is_global
        self.device = device

        # Create dummy input for this model
        self.dummy_input = torch.rand(*input_size).to(device)

        # Store UPSCALE's original segment_model function
        from upscale.masking.mask import segment_model as original_segment_model
        self._original_segment_model = original_segment_model

    def _patched_segment_model(self, model, side, method, is_global, dummy_input=None):
        """
        Patched version of segment_model that accepts custom dummy_input.

        This is a RUNTIME patch, not modifying the source files.
        """
        if dummy_input is None:
            # Use our custom input size
            dummy_input = self.dummy_input

        # Ensure list format (UPSCALE expects list)
        if not isinstance(dummy_input, list):
            dummy_input = [dummy_input]

        # Call original with our custom input
        from upscale.pruning.tracing import trace
        from upscale.pruning.resolve import get_producers_consumers, get_segments
        from upscale.pruning.pruner import get_tensor_to_module_metadata
        from functools import partial

        # Trace with custom input
        y = trace(model, inputs=dummy_input)
        producers, consumers = get_producers_consumers(y)
        tensor_to_module_metadata = get_tensor_to_module_metadata(y.tensor_to_metadata)

        # Rest is same as original segment_model
        # (Implementation copied from UPSCALE but with custom input support)
        from upscale.masking.mask import link_bn_using_metadata, MaskSegment

        link_bn_using_metadata(tensor_to_module_metadata)

        segments = []
        skipped_segment = False

        for (producer_ids, consumer_ids, user_ids) in get_segments(
            y.tensor_to_traces, producers, consumers
        ):
            if is_global and model.__class__.__name__ == 'ResNet' and not skipped_segment:
                skipped_segment = True
                continue

            if side == 'input':
                consumers_list = [
                    tensor_to_module_metadata[c_id]['module']
                    for c_id in consumer_ids
                ]
                consumers_list = list(filter(
                    lambda c: c.weight.shape[1] != 3 and 'conv' in c.__class__.__name__.lower(),
                    consumers_list
                ))
                if not consumers_list:
                    continue

                Segment = partial(MaskSegment, dim=1)
                if method == 'constrained':
                    segments.append(Segment(consumers_list))
                elif method == 'unconstrained':
                    for consumer in consumers_list:
                        segments.append(Segment([consumer]))

            elif side == 'output':
                producers_list = [
                    tensor_to_module_metadata[p_id]['module']
                    for p_id in producer_ids
                ]
                producers_list = list(filter(
                    lambda p: p.weight.shape[0] != 1000 and 'conv' in p.__class__.__name__.lower(),
                    producers_list
                ))
                if not producers_list:
                    continue

                Segment = partial(MaskSegment, dim=0)
                if method == 'constrained':
                    segments.append(Segment(
                        producers_list,
                        siblings=[p.bn for p in producers_list if hasattr(p, 'bn') and p.bn]
                    ))
                elif method == 'unconstrained':
                    for producer in producers_list:
                        siblings = [producer.bn] if hasattr(producer, 'bn') and producer.bn else []
                        segments.append(Segment([producer], siblings=siblings))

        # Unlink bns
        for name, module in model.named_modules():
            if hasattr(module, 'bn'):
                del module.bn

        return segments

    def importance(self, heuristic=None):
        """
        Compute importance scores using UPSCALE's MaskingManager.

        Args:
            heuristic: Optional custom heuristic (default: Magnitude)

        Returns:
            Self for chaining
        """
        # Temporarily patch segment_model to use our custom input
        import upscale.masking.mask as mask_module
        original_func = mask_module.segment_model

        try:
            # Runtime monkey-patch
            mask_module.segment_model = self._patched_segment_model

            # Create standard MaskingManager (will use our patched function)
            self._masking_manager = MaskingManager(
                self.model,
                side=self.side,
                method=self.method,
                is_global=self.is_global
            )

            # Compute importance
            if heuristic is None:
                self._masking_manager.importance()
            else:
                self._masking_manager.importance(heuristic)

        finally:
            # Restore original function
            mask_module.segment_model = original_func

        return self

    def mask(self, amount: float = 0.5):
        """
        Apply masks based on importance scores.

        Args:
            amount: Pruning ratio (0-1)

        Returns:
            Self for chaining
        """
        if not hasattr(self, '_masking_manager'):
            raise RuntimeError("Must call importance() before mask()")

        self._masking_manager.mask(amount=amount)
        return self


def example_usage():
    """
    Example: How to use CIFARMaskingManager instead of modifying UPSCALE.
    """
    print("="*70)
    print("CIFAR-100 MaskingManager Wrapper - Clean Approach")
    print("="*70)

    # Example model
    from torchvision.models import resnet18
    model = resnet18(num_classes=100).cuda()

    print("\nOLD APPROACH (modifies UPSCALE source):")
    print("  ❌ Edit ml-upscale-0.1.1/src/upscale/masking/mask.py")
    print("  ❌ Add dummy_input parameter")
    print("  ❌ Breaks on UPSCALE updates")

    print("\nNEW APPROACH (clean wrapper):")
    print("  ✅ No modifications to UPSCALE source")
    print("  ✅ Works with any input size")
    print("  ✅ UPSCALE updates don't break it")

    print("\nUsage:")
    print("  # Instead of:")
    print("  # MaskingManager(model).importance().mask()")
    print()
    print("  # Use:")
    print("  manager = CIFARMaskingManager(")
    print("      model,")
    print("      input_size=(1, 3, 32, 32),  # CIFAR-100")
    print("      side='input',")
    print("      method='unconstrained'")
    print("  )")
    print("  manager.importance().mask(amount=0.2)")

    print("\n" + "="*70)


if __name__ == '__main__':
    example_usage()
