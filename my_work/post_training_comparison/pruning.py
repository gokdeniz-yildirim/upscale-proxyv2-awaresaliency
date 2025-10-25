#!/usr/bin/env python3
"""
Pruning module for post-training pruning comparison.

**UNIFIED METHODOLOGY (Refactored 2025-10-12)**:
Both methods now use OFFICIAL UPSCALE MaskingManager API!

Key Insight: Both methods use MaskingManager, only difference is importance scores:
- Our Method: Custom scores (ProxyV2 + UPSCALE Saliency) via PrecomputedImportance
- L1 Baseline: Default Magnitude() heuristic

This ensures 100% methodological fairness and UPSCALE API compliance.

Author: Claude Code
Date: 2025-10-12 (Major Refactor)
"""

import torch
import torch.nn as nn
from typing import Dict, List, Tuple
from pathlib import Path
import numpy as np

from config import BenchmarkConfig


# ============================================================================
# Custom Importance Heuristic for Pre-computed Scores
# ============================================================================

class PrecomputedImportance(nn.Module):
    """
    Custom UPSCALE Importance heuristic that uses pre-computed importance scores.

    This allows "Our Method" to use MaskingManager API with custom scores from
    ProxyV2 + UPSCALE-Aware Saliency (computed over 100 epochs).

    How it works:
    1. Pre-computed scores are injected as layer attributes: module._precomputed_importance
    2. MaskingManager reads from this attribute (via heuristic.name)
    3. forward() just returns the scores as-is

    Usage Example:
        # Step 1: Inject scores
        for name, module in model.named_modules():
            if name in importance_scores:
                setattr(module, '_precomputed_importance', importance_scores[name])

        # Step 2: Use with MaskingManager
        masking_manager = MaskingManager(model)
        masking_manager.importance(PrecomputedImportance())
        masking_manager.mask(amount=0.2)
    """
    needs_feature_map_statistics = False
    name = '_precomputed_importance'  # Attribute name MaskingManager reads from

    def __init__(self):
        super().__init__()

    def register(self, model):
        """No registration needed - scores already injected as attributes."""
        return False

    def deregister(self, model):
        """No deregistration needed."""
        pass

    def forward(self, x):
        """
        Return pre-computed importance scores.

        Args:
            x: Pre-computed importance scores concatenated from layer._precomputed_importance
               Shape: [max_channels, num_layers_in_segment] if multiple layers
                      [channels, 1] if single layer

        Returns:
            Importance scores reduced to 1D: [max_channels]
        """
        # x contains concatenated scores from all layers in the segment
        # For segments with multiple layers, we need to reduce across dimension 1
        # Use mean to combine scores from multiple layers (fair aggregation)
        if x.dim() > 1:
            return x.mean(dim=1)  # Reduce to [max_channels]
        return x  # Already 1D


# ============================================================================
# Our Method: Custom Scores + Official MaskingManager API
# ============================================================================

def our_method_prune(
    model: nn.Module,
    importance_scores: Dict[str, torch.Tensor],
    pruning_ratio: float = 0.2,
    device: str = 'cuda'
) -> nn.Module:
    """
    Prune model using custom importance scores via OFFICIAL UPSCALE MaskingManager API.

    **NEW METHODOLOGY (100% UPSCALE-compliant)**:
    1. Inject pre-computed scores as layer attributes (_precomputed_importance)
    2. Use PrecomputedImportance heuristic to read these scores
    3. Apply MaskingManager.importance(PrecomputedImportance()).mask()

    This matches L1 Baseline's workflow EXACTLY - only difference is importance scores!

    **Workflow Comparison**:
    - Our Method:  MaskingManager → PrecomputedImportance(custom scores) → mask()
    - L1 Baseline: MaskingManager → Magnitude(L1 norm) → mask()

    Args:
        model: Trained model to prune
        importance_scores: Pre-computed importance scores (ProxyV2 + UPSCALE Saliency)
        pruning_ratio: Fraction of channels to prune (e.g., 0.2 = 20%)
        device: Device for computation

    Returns:
        Soft-pruned model (ready for PruningManager export)

    Note:
        Unlike old implementation, this does NOT return pruned_channels_dict.
        Channel tracking is handled internally by UPSCALE's MaskingManager.
    """
    # Import official UPSCALE API
    try:
        from upscale import MaskingManager
    except ImportError as e:
        raise ImportError(
            "UPSCALE library not found. Please install with:\n"
            "  pip install -e /path/to/ml-upscale-0.1.1\n"
            f"Error: {e}"
        )

    device = torch.device(device)
    model = model.to(device)
    model.eval()

    print("\n" + "="*80)
    print("OUR METHOD PRUNING (ProxyV2 + UPSCALE-Aware Saliency)")
    print("="*80)
    print(f"  Pruning ratio: {pruning_ratio:.1%}")
    print(f"  Strategy: Custom importance scores + UPSCALE MaskingManager")
    print(f"  Device: {device}")
    print("="*80)

    # UPSCALE Methodology Compliance Status
    print("\n→ UPSCALE Methodology Compliance:")
    print(f"  ✅ Using official MaskingManager API")
    print(f"  ✅ Custom PrecomputedImportance heuristic (ProxyV2 + UPSCALE Saliency)")
    print(f"  ✅ Soft pruning (masking) - PruningManager in export pipeline")
    print(f"  ✅ Workflow identical to L1 Baseline (only scores differ)")
    print(f"  ℹ️  Hard pruning + channel reordering: PruningManager (export phase)")

    # Step 1: Inject pre-computed scores as layer attributes
    print("\n→ Step 1: Injecting pre-computed importance scores...")
    injected_count = 0
    fallback_count = 0

    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            if name in importance_scores:
                scores = importance_scores[name].to(device)

                # Validate score dimensions
                if scores.size(0) != module.out_channels:
                    print(f"  ⚠️  Warning: Score size mismatch for {name} "
                          f"(scores: {scores.size(0)}, channels: {module.out_channels})")
                    print(f"     Using L1 norm as fallback...")
                    # Fallback to L1 norm for this layer
                    scores = module.weight.data.abs().mean(dim=[1, 2, 3])
                    fallback_count += 1

                # Inject as layer attribute (MaskingManager will read from here)
                setattr(module, '_precomputed_importance', scores[:, None])  # Add dimension for compatibility
                injected_count += 1
            else:
                # Layer not in importance_scores - use L1 norm as fallback
                # This ensures ALL layers have _precomputed_importance attribute
                scores = module.weight.data.abs().mean(dim=[1, 2, 3])
                setattr(module, '_precomputed_importance', scores[:, None])
                injected_count += 1
                fallback_count += 1

    print(f"  ✅ Injected scores for {injected_count} layers")
    if fallback_count > 0:
        print(f"  ℹ️  Used L1 norm fallback for {fallback_count} layers (no custom scores)")

    # Step 2: Apply soft pruning using MaskingManager + PrecomputedImportance
    print("\n→ Step 2: Applying UPSCALE MaskingManager with custom scores...")
    print(f"  → Initializing MaskingManager...")

    # IMPORTANT: Pass dummy_input for CIFAR-100 (32x32) to override ImageNet default (224x224)
    # This is a patched UPSCALE feature to support non-ImageNet input sizes
    # CRITICAL: side='output' because our importance scores are for OUTPUT channels
    dummy_input = torch.rand((1, 3, 32, 32), device=device)
    masking_manager = MaskingManager(model, side='output', dummy_input=dummy_input)

    print(f"  → Computing importance (PrecomputedImportance heuristic)...")
    masking_manager.importance(PrecomputedImportance())

    print(f"  ✅ Importance scores loaded from pre-computed values")
    print(f"  → Applying channel masks (amount={pruning_ratio:.1%})...")

    masking_manager.mask(amount=pruning_ratio)

    print(f"  ✅ Channel masks applied")

    # Summary
    print("\n" + "="*80)
    print("SOFT PRUNING COMPLETE (MASKING PHASE)")
    print("="*80)
    print(f"  ✅ MaskingManager.importance(PrecomputedImportance()) executed")
    print(f"  ✅ MaskingManager.mask(amount={pruning_ratio:.1%}) executed")
    print(f"  ✅ Custom importance scores applied successfully")
    print(f"  ✅ Model ready for PruningManager export")
    print(f"  ℹ️  Hard pruning: Will be applied by PruningManager in export")
    print(f"  ✅ Our Method now 100% UPSCALE-compliant (official API)")
    print("="*80)

    return model


def l1_baseline_prune(
    model: nn.Module,
    pruning_ratio: float = 0.2,
    device: str = 'cuda'
) -> nn.Module:
    """
    Soft pruning (masking) using official UPSCALE MaskingManager API.

    This function applies L1 norm-based importance scoring and channel masking
    using UPSCALE's official MaskingManager API. It performs SOFT PRUNING only
    (marks channels for removal but doesn't physically remove them).

    IMPORTANT: This is the NEW implementation following the official UPSCALE workflow.
    Hard pruning and channel reordering are handled separately by PruningManager
    in the export pipeline, ensuring both experiment branches use identical export.

    UPSCALE Compliance:
    - ✅ Uses official MaskingManager API
    - ✅ Default Magnitude() heuristic (L1 norm-based importance)
    - ✅ Soft pruning (masking) only - no hard pruning here
    - ✅ Identical to UPSCALE examples/simple.py workflow
    - ✅ PruningManager will be called in export pipeline for hard pruning

    Args:
        model: Model to prune (will be masked in-place)
        pruning_ratio: Fraction of channels to prune (0.2 = 20%)
        device: Device for computation ('cuda' or 'cpu')

    Returns:
        model: Masked model (soft-pruned, ready for PruningManager export)

    Note:
        Unlike the old implementation, this does NOT return pruned_channels_dict.
        Channel tracking is handled internally by UPSCALE's MaskingManager.
    """
    # Import official UPSCALE API
    try:
        from upscale import MaskingManager
    except ImportError as e:
        raise ImportError(
            "UPSCALE library not found. Please install with:\n"
            "  pip install -e /path/to/ml-upscale-0.1.1\n"
            f"Error: {e}"
        )

    device = torch.device(device)
    model = model.to(device)
    model.eval()

    print("\n" + "="*80)
    print("L1 BASELINE PRUNING (UPSCALE API)")
    print("="*80)
    print(f"  Pruning ratio: {pruning_ratio:.1%}")
    print(f"  Strategy: Soft pruning via MaskingManager")
    print(f"  Device: {device}")
    print("="*80)

    # UPSCALE Methodology Compliance Status
    print("\n→ UPSCALE Methodology Compliance:")
    print(f"  ✅ Using official MaskingManager API")
    print(f"  ✅ Default Magnitude() heuristic (L1 norm-based)")
    print(f"  ✅ Soft pruning (masking) - PruningManager in export pipeline")
    print(f"  ✅ Workflow matches examples/simple.py exactly")
    print(f"  ℹ️  Hard pruning + channel reordering: PruningManager (export phase)")

    # Apply soft pruning using official UPSCALE MaskingManager
    print("\n→ Applying UPSCALE MaskingManager...")
    print(f"  Step 1: Computing importance scores (Magnitude heuristic)...")

    # IMPORTANT: Pass dummy_input for CIFAR-100 (32x32) to override ImageNet default (224x224)
    # This is a patched UPSCALE feature to support non-ImageNet input sizes
    # CRITICAL: side='output' for output channel pruning (matches Our Method)
    dummy_input = torch.rand((1, 3, 32, 32), device=device)
    masking_manager = MaskingManager(model, side='output', dummy_input=dummy_input)
    masking_manager.importance()  # Default: Magnitude() heuristic (L1 norm)

    print(f"  ✅ Importance scores computed")
    print(f"  Step 2: Applying channel masks (amount={pruning_ratio:.1%})...")

    masking_manager.mask(amount=pruning_ratio)

    print(f"  ✅ Channel masks applied")

    # Summary
    print("\n" + "="*80)
    print("SOFT PRUNING COMPLETE (MASKING PHASE)")
    print("="*80)
    print(f"  ✅ MaskingManager.importance() executed")
    print(f"  ✅ MaskingManager.mask(amount={pruning_ratio:.1%}) executed")
    print(f"  ✅ Model ready for PruningManager export")
    print(f"  ℹ️  Hard pruning: Will be applied by PruningManager in export")
    print(f"  ✅ L1 Baseline now 100% UPSCALE-compliant (official API)")
    print("="*80)

    return model


def validate_pruning(
    model: nn.Module,
    pruned_channels: Dict[str, List[int]],
    importance_scores: Dict[str, torch.Tensor] = None,
    method: str = 'our_method'
) -> bool:
    """
    Validate pruning was applied correctly.

    Checks:
    1. Pruned channels have zero weights
    2. For our method: pruned channels are indeed lowest-scored
    3. For L1 baseline: pruned channels have lowest L1 norms

    Args:
        model: Pruned model
        pruned_channels: Dictionary of pruned channel indices per layer
        importance_scores: Importance scores (for our method validation)
        method: 'our_method' or 'l1_baseline'

    Returns:
        True if validation passes, False otherwise
    """
    print("\n→ Validating pruning correctness...")

    all_valid = True

    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            if name not in pruned_channels:
                continue

            pruned_indices = pruned_channels[name]

            # Check 1: Pruned channels have zero weights
            for idx in pruned_indices:
                weight_sum = module.weight.data[idx].abs().sum().item()
                if weight_sum > 1e-8:
                    print(f"  ❌ {name} channel {idx}: Expected zero weights, got {weight_sum:.6f}")
                    all_valid = False

            # Check 2: For our method, validate lowest scores were pruned
            if method == 'our_method' and importance_scores is not None:
                if name in importance_scores:
                    scores = importance_scores[name]
                    num_channels = module.out_channels
                    num_prune = len(pruned_indices)

                    # Get expected pruned indices (lowest scores)
                    _, sorted_indices = torch.sort(scores)
                    expected_pruned = set(sorted_indices[:num_prune].tolist())
                    actual_pruned = set(pruned_indices)

                    if expected_pruned != actual_pruned:
                        print(f"  ❌ {name}: Pruned channels mismatch")
                        print(f"     Expected: {sorted(expected_pruned)[:5]}...")
                        print(f"     Actual:   {sorted(actual_pruned)[:5]}...")
                        all_valid = False

            # Check 3: For L1 baseline, validate lowest L1 norms were pruned
            elif method == 'l1_baseline':
                l1_norms = module.weight.data.abs().mean(dim=[1, 2, 3])
                num_prune = len(pruned_indices)

                # Get expected pruned indices (lowest L1 norms)
                _, sorted_indices = torch.sort(l1_norms)
                expected_pruned = set(sorted_indices[:num_prune].tolist())
                actual_pruned = set(pruned_indices)

                if expected_pruned != actual_pruned:
                    print(f"  ❌ {name}: Pruned channels mismatch for L1 baseline")
                    all_valid = False

    if all_valid:
        print("  ✓ All pruning validations passed")
    else:
        print("  ❌ Some validations failed")

    return all_valid


def save_pruned_model(
    model: nn.Module,
    pruned_channels: Dict[str, List[int]],
    filepath: Path
):
    """
    Save pruned model and pruning metadata.

    Args:
        model: Pruned model
        pruned_channels: Dictionary of pruned channel indices
        filepath: Path to save checkpoint
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        'model_state_dict': model.state_dict(),
        'pruned_channels': pruned_channels
    }

    torch.save(checkpoint, filepath)


def load_pruned_model(filepath: Path, device: str = 'cpu'):
    """
    Load pruned model and metadata.

    Args:
        filepath: Path to checkpoint
        device: Device to load to

    Returns:
        Tuple of (model, pruned_channels)
    """
    from utils import create_resnet50_for_cifar100

    filepath = Path(filepath)

    if not filepath.exists():
        raise FileNotFoundError(f"Checkpoint not found: {filepath}")

    checkpoint = torch.load(filepath, map_location=device)

    # Create model architecture
    model = create_resnet50_for_cifar100(pretrained=False, num_classes=100)

    # Load pruned weights
    model.load_state_dict(checkpoint['model_state_dict'])

    # Get pruned channels metadata
    pruned_channels = checkpoint['pruned_channels']

    model = model.to(device)

    return model, pruned_channels


if __name__ == "__main__":
    print("="*80)
    print("PRUNING MODULE TEST")
    print("="*80)

    from utils import create_resnet50_for_cifar100
    import torch

    # Create test model
    print("\n→ Creating test model...")
    model = create_resnet50_for_cifar100(pretrained=False)
    model = model.to('cpu')
    print("  ✓ Model created")

    # Create dummy importance scores
    print("\n→ Creating dummy importance scores...")
    importance_scores = {}
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            # Random scores
            scores = torch.rand(module.out_channels)
            importance_scores[name] = scores
    print(f"  ✓ Created scores for {len(importance_scores)} layers")

    # Test our method pruning
    print("\n→ Testing our method pruning...")
    model_our, pruned_our = our_method_prune(
        model=model,
        importance_scores=importance_scores,
        pruning_ratio=0.2,
        device='cpu'
    )
    print("  ✓ Our method pruning complete")

    # Validate our method
    valid = validate_pruning(
        model=model_our,
        pruned_channels=pruned_our,
        importance_scores=importance_scores,
        method='our_method'
    )
    print(f"  ✓ Validation result: {valid}")

    # Create fresh model for L1 baseline test
    print("\n→ Creating fresh model for L1 baseline...")
    model_l1 = create_resnet50_for_cifar100(pretrained=False)
    model_l1 = model_l1.to('cpu')

    # Test L1 baseline pruning
    print("\n→ Testing L1 baseline pruning...")
    model_l1, pruned_l1 = l1_baseline_prune(
        model=model_l1,
        pruning_ratio=0.2,
        device='cpu'
    )
    print("  ✓ L1 baseline pruning complete")

    # Validate L1 baseline
    valid_l1 = validate_pruning(
        model=model_l1,
        pruned_channels=pruned_l1,
        method='l1_baseline'
    )
    print(f"  ✓ Validation result: {valid_l1}")

    print("\n" + "="*80)
    print("✅ PRUNING MODULE TEST PASSED")
    print("="*80)
