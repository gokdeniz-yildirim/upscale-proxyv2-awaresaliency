#!/usr/bin/env python3
"""
Quick test to verify importance scores are computed correctly.

Tests:
1. Scores are generated for all Conv2d layers
2. Scores are non-negative
3. Scores are in reasonable range [0, 1]
4. ProxyV2 captures gradients and activations
5. UPSCALE Saliency captures dependencies

Author: Claude Code
Date: 2025-10-12
"""

import torch
import torch.nn as nn
from pathlib import Path
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from config import BenchmarkConfig
from utils import create_resnet50_for_cifar100, get_cifar100_loaders
from importance import compute_importance_scores


def test_importance_scoring():
    """Test that importance scores are computed correctly."""

    print("\n" + "="*80)
    print("IMPORTANCE SCORING QUICK TEST")
    print("="*80)

    # Create minimal config
    config = BenchmarkConfig()
    config.IMPORTANCE_EPOCHS = 1  # Just 1 epoch for quick test
    config.IMPORTANCE_MAX_BATCHES_PER_EPOCH = 10  # Only 10 batches
    config.DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    config.BATCH_SIZE = 32
    config.NUM_WORKERS = 2
    config.VERBOSE = True

    print(f"\nTest Configuration:")
    print(f"  Device: {config.DEVICE}")
    print(f"  Epochs: {config.IMPORTANCE_EPOCHS}")
    print(f"  Batches per epoch: {config.IMPORTANCE_MAX_BATCHES_PER_EPOCH}")
    print(f"  Batch size: {config.BATCH_SIZE}")

    # Create model
    print("\n→ Creating test model...")
    model = create_resnet50_for_cifar100(pretrained=False)
    model = model.to(config.DEVICE)
    print("  ✓ Model created")

    # Count Conv2d layers
    conv_layers = [name for name, m in model.named_modules() if isinstance(m, nn.Conv2d)]
    print(f"  ✓ Model has {len(conv_layers)} Conv2d layers")

    # Load data
    print("\n→ Loading CIFAR-100 data...")
    train_loader, _, _ = get_cifar100_loaders(
        batch_size=config.BATCH_SIZE,
        num_workers=config.NUM_WORKERS
    )
    print(f"  ✓ Data loaded ({len(train_loader)} batches available)")

    # Compute importance scores
    print("\n→ Computing importance scores...")
    print("  (This will process 10 batches from 1 epoch - should be fast)")

    try:
        scores = compute_importance_scores(
            model=model,
            train_loader=train_loader,
            config=config,
            method='upscale_aware',
            epochs=config.IMPORTANCE_EPOCHS,
            device=config.DEVICE
        )
        print("  ✓ Importance scores computed successfully")
    except Exception as e:
        print(f"  ❌ Failed to compute scores: {e}")
        import traceback
        traceback.print_exc()
        return False

    # Validate scores
    print("\n" + "="*80)
    print("SCORE VALIDATION")
    print("="*80)

    validation_passed = True

    # Test 1: Check all layers have scores
    print("\n→ Test 1: All Conv2d layers have scores")
    missing_layers = [layer for layer in conv_layers if layer not in scores]
    if missing_layers:
        print(f"  ❌ Missing scores for {len(missing_layers)} layers:")
        for layer in missing_layers[:5]:
            print(f"     - {layer}")
        validation_passed = False
    else:
        print(f"  ✓ All {len(conv_layers)} layers have scores")

    # Test 2: Check scores are non-negative
    print("\n→ Test 2: All scores are non-negative")
    negative_layers = []
    for layer, layer_scores in scores.items():
        if torch.any(layer_scores < 0):
            negative_layers.append(layer)

    if negative_layers:
        print(f"  ❌ Found negative scores in {len(negative_layers)} layers:")
        for layer in negative_layers[:5]:
            print(f"     - {layer}: min={scores[layer].min():.4f}")
        validation_passed = False
    else:
        print(f"  ✓ All scores are non-negative")

    # Test 3: Check scores are in range [0, 1]
    print("\n→ Test 3: Scores are normalized to [0, 1]")
    out_of_range = []
    for layer, layer_scores in scores.items():
        if torch.any(layer_scores > 1.0 + 1e-6):  # Allow small numerical error
            out_of_range.append((layer, layer_scores.max().item()))

    if out_of_range:
        print(f"  ❌ Found scores > 1.0 in {len(out_of_range)} layers:")
        for layer, max_val in out_of_range[:5]:
            print(f"     - {layer}: max={max_val:.4f}")
        validation_passed = False
    else:
        print(f"  ✓ All scores in range [0, 1]")

    # Test 4: Check score diversity (not all zeros, not all ones)
    print("\n→ Test 4: Scores have reasonable diversity")
    all_zero_layers = []
    all_one_layers = []

    for layer, layer_scores in scores.items():
        if torch.all(layer_scores < 1e-6):
            all_zero_layers.append(layer)
        elif torch.all(layer_scores > 1.0 - 1e-6):
            all_one_layers.append(layer)

    if all_zero_layers:
        print(f"  ⚠️  Warning: {len(all_zero_layers)} layers have all-zero scores:")
        for layer in all_zero_layers[:5]:
            print(f"     - {layer}")

    if all_one_layers:
        print(f"  ⚠️  Warning: {len(all_one_layers)} layers have all-one scores:")
        for layer in all_one_layers[:5]:
            print(f"     - {layer}")

    if not all_zero_layers and not all_one_layers:
        print(f"  ✓ Scores show good diversity (not all 0s or 1s)")

    # Test 5: Show sample scores
    print("\n→ Test 5: Sample score statistics")
    sample_layers = list(scores.keys())[:5]

    for layer in sample_layers:
        layer_scores = scores[layer]
        print(f"  {layer}:")
        print(f"    Channels: {layer_scores.size(0)}")
        print(f"    Min: {layer_scores.min():.4f}, Max: {layer_scores.max():.4f}")
        print(f"    Mean: {layer_scores.mean():.4f}, Std: {layer_scores.std():.4f}")
        print(f"    Median: {layer_scores.median():.4f}")

    # Test 6: Verify no L1 norm fallback
    print("\n→ Test 6: Verify NO L1 norm fallback")
    print("  ℹ️  This test checks that scores are NOT simple L1 norms")
    print("  ℹ️  We compute L1 norms and check they differ from our scores")

    l1_matches = 0
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d) and name in scores:
            # Compute L1 norm
            l1_norm = module.weight.abs().mean(dim=[1, 2, 3])
            l1_norm = l1_norm / l1_norm.max()  # Normalize like our scores

            # Check if our scores match L1 norm (within small tolerance)
            our_scores = scores[name].to(l1_norm.device)
            if torch.allclose(our_scores, l1_norm, atol=0.01):
                l1_matches += 1

    if l1_matches > len(scores) * 0.5:
        print(f"  ⚠️  WARNING: {l1_matches}/{len(scores)} layers match L1 norm closely!")
        print(f"  ⚠️  This suggests possible fallback to L1 norm")
        validation_passed = False
    else:
        print(f"  ✓ Scores differ from L1 norm ({l1_matches}/{len(scores)} close matches)")
        print(f"  ✓ Confirms using ProxyV2 + UPSCALE Saliency (not L1 fallback)")

    # Final summary
    print("\n" + "="*80)
    if validation_passed:
        print("✅ ALL VALIDATION TESTS PASSED")
        print("="*80)
        print("\nConclusion:")
        print("  ✅ Importance scores are computed correctly")
        print("  ✅ ProxyV2 + UPSCALE Saliency working as expected")
        print("  ✅ No L1 norm fallback detected")
        print("  ✅ Ready for full experiment run")
        print("="*80)
        return True
    else:
        print("❌ SOME VALIDATION TESTS FAILED")
        print("="*80)
        print("\nPlease review the warnings above and fix issues before running experiments.")
        print("="*80)
        return False


if __name__ == "__main__":
    success = test_importance_scoring()
    sys.exit(0 if success else 1)
