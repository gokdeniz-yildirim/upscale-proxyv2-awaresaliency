#!/usr/bin/env python3
"""
Quick validation script to verify all modules work correctly.

Runs minimal tests (2 epochs training, 2 epochs importance) to validate
the entire workflow without waiting for full 50/100 epoch runs.

Author: Claude Code
Date: 2025-10-11
"""

import torch
from pathlib import Path

print("="*80)
print("QUICK VALIDATION TEST")
print("="*80)
print("Testing all modules with minimal epochs for speed...\n")

# ===========================================================================
# TEST 1: Configuration
# ===========================================================================
print("→ Test 1: Configuration module...")
from config import BenchmarkConfig

config = BenchmarkConfig()
config.EPOCHS = 2  # Reduced for testing
config.IMPORTANCE_EPOCHS = 2  # Reduced for testing
config.DEVICE = 'cpu'  # Use CPU for testing
config.BATCH_SIZE = 64
config.NUM_WORKERS = 2
config.VERBOSE = False  # Reduce output

assert config.PIN_MEMORY == False, "PIN_MEMORY should be False for CPU"
print("  ✓ Configuration OK")

# ===========================================================================
# TEST 2: Utils module
# ===========================================================================
print("\n→ Test 2: Utils module...")
from utils import (
    create_resnet50_for_cifar100,
    get_cifar100_loaders,
    count_parameters,
    save_model,
    load_model
)

model = create_resnet50_for_cifar100(pretrained=False)
assert model is not None, "Model creation failed"

params = count_parameters(model)
assert params > 20_000_000, f"ResNet50 should have >20M params, got {params:,}"

print(f"  ✓ Model created: {params:,} parameters")

train_loader, val_loader, test_loader = get_cifar100_loaders(
    batch_size=config.BATCH_SIZE,
    num_workers=config.NUM_WORKERS
)
assert len(train_loader) > 0, "Train loader is empty"
print(f"  ✓ Data loaders created: {len(train_loader)} train batches")

# ===========================================================================
# TEST 3: Training module (2 epochs)
# ===========================================================================
print("\n→ Test 3: Training module (2 epochs)...")
from training import train_base_model

trained_model, history = train_base_model(config)
assert 'train_accuracy' in history, "Training history missing train_accuracy"
assert len(history['train_accuracy']) == 2, f"Expected 2 epochs, got {len(history['train_accuracy'])}"
print(f"  ✓ Training complete: Final val acc = {history['val_accuracy'][-1]:.2f}%")

# ===========================================================================
# TEST 4: Importance module (2 epochs)
# ===========================================================================
print("\n→ Test 4: Importance scoring (2 epochs)...")
from importance import compute_importance_scores

importance_scores = compute_importance_scores(
    model=trained_model,
    train_loader=train_loader,
    config=config,
    method='upscale_aware',
    epochs=config.IMPORTANCE_EPOCHS,
    device=config.DEVICE
)

assert len(importance_scores) > 0, "No importance scores computed"
assert all(torch.all(s >= 0) for s in importance_scores.values()), "Negative scores found"
print(f"  ✓ Importance scores computed for {len(importance_scores)} layers")

# ===========================================================================
# TEST 5: Pruning module - Our Method
# ===========================================================================
print("\n→ Test 5: Pruning (Our Method)...")
from pruning import our_method_prune, validate_pruning

model_our, pruned_our = our_method_prune(
    model=trained_model,
    importance_scores=importance_scores,
    pruning_ratio=0.2,
    device=config.DEVICE
)

valid = validate_pruning(
    model=model_our,
    pruned_channels=pruned_our,
    importance_scores=importance_scores,
    method='our_method'
)
assert valid, "Our method pruning validation failed"
print(f"  ✓ Our method pruning valid: {len(pruned_our)} layers pruned")

# ===========================================================================
# TEST 6: Pruning module - L1 Baseline
# ===========================================================================
print("\n→ Test 6: Pruning (L1 Baseline)...")
from pruning import l1_baseline_prune

# Create fresh copy
from utils import create_resnet50_for_cifar100
model_l1 = create_resnet50_for_cifar100(pretrained=False)

model_l1, pruned_l1 = l1_baseline_prune(
    model=model_l1,
    pruning_ratio=0.2,
    device=config.DEVICE
)

valid_l1 = validate_pruning(
    model=model_l1,
    pruned_channels=pruned_l1,
    method='l1_baseline'
)
assert valid_l1, "L1 baseline pruning validation failed"
print(f"  ✓ L1 baseline pruning valid: {len(pruned_l1)} layers pruned")

# ===========================================================================
# TEST 7: Export module
# ===========================================================================
print("\n→ Test 7: UPSCALE export...")
from export import UnifiedExportManager

dummy_input = torch.rand((1, 3, 32, 32), device=config.DEVICE)

export_manager = UnifiedExportManager(
    use_upscale=True,
    use_jit=False,  # Skip JIT for speed
    jit_optimized=False
)

model_our_exported = export_manager.export(
    model=model_our,
    dummy_input=dummy_input
)
assert model_our_exported is not None, "Export failed"
print("  ✓ UPSCALE export successful")

# ===========================================================================
# TEST 8: Comparison module
# ===========================================================================
print("\n→ Test 8: Metrics collection...")
from comparison import collect_all_metrics, compare_methods

# Use smaller test set for speed
config.LATENCY_RUNS = 10
config.LATENCY_WARMUP = 2

our_metrics = collect_all_metrics(
    model=model_our_exported,
    test_loader=test_loader,
    dummy_input=dummy_input,
    config=config,
    method_name='our_method'
)

l1_metrics = collect_all_metrics(
    model=model_l1,  # Use non-exported for speed
    test_loader=test_loader,
    dummy_input=dummy_input,
    config=config,
    method_name='l1_baseline'
)

assert 'top1_accuracy' in our_metrics, "Missing accuracy metric"
assert 'mean_latency_ms' in our_metrics, "Missing latency metric"
assert 'total_parameters' in our_metrics, "Missing parameter metric"
print(f"  ✓ Metrics collected: {len(our_metrics)} metrics per method")

# Compare
comparison = compare_methods(our_metrics, l1_metrics)
assert 'improvements' in comparison, "Missing improvements in comparison"
print("  ✓ Comparison successful")

# ===========================================================================
# SUMMARY
# ===========================================================================
print("\n" + "="*80)
print("ALL VALIDATION TESTS PASSED ✅")
print("="*80)
print("\nModule Status:")
print("  ✓ config.py - Configuration system")
print("  ✓ utils.py - Model/data utilities")
print("  ✓ training.py - Base model training")
print("  ✓ importance.py - Importance scoring (ProxyV2 + UPSCALE Saliency)")
print("  ✓ pruning.py - Pruning methods (Our Method + L1 Baseline)")
print("  ✓ export.py - UPSCALE export")
print("  ✓ comparison.py - Metrics and comparison")
print("\nWorkflow Validation:")
print("  ✓ Train → Score → Prune → Export → Compare")
print("  ✓ All critical paths working correctly")
print("\nNote:")
print("  This was a quick validation with 2 epochs for speed.")
print("  Full experiment runs 50 epochs training + 100 epochs importance scoring.")
print("  Use run_comparison.py for full experiment.")
print("="*80)
