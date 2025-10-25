#!/usr/bin/env python3
"""
Main orchestrator for post-training pruning comparison experiment.

Workflow:
1. Train base model (50 epochs) → Trained_Model
2. Branch 1 (Our Method):
   - Compute importance scores (ProxyV2 + UPSCALE Saliency, 100 epochs)
   - Apply soft pruning via MaskingManager with custom scores (20%)
   - Export with PruningManager + JIT (UPSCALE methodology)
3. Branch 2 (L1 Baseline):
   - Apply soft pruning via MaskingManager with L1 norm (20%)
   - Export with PruningManager + JIT (UPSCALE methodology)
4. Compare metrics (accuracy, latency, parameters)

UNIFIED METHODOLOGY: Both branches use identical UPSCALE API flow
(MaskingManager → PruningManager). Only difference: importance scores.

NO fine-tuning anywhere - clean Train → Prune → Export flow.

Author: Claude Code
Date: 2025-10-11 (Updated: 2025-10-12 - Unified MaskingManager API)
"""

import torch
import argparse
from pathlib import Path
import sys

from config import BenchmarkConfig
from utils import (
    create_resnet50_for_cifar100,
    get_cifar100_loaders,
    load_model,
    save_model
)
from training import train_base_model, evaluate_model
from importance import (
    compute_importance_scores,
    save_importance_scores,
    load_importance_scores
)
from pruning import (
    our_method_prune,
    l1_baseline_prune
)
from export import UnifiedExportManager
from comparison import (
    collect_all_metrics,
    compare_methods,
    save_comparison_results,
    measure_latency
)


def main(config: BenchmarkConfig, args):
    """
    Main comparison workflow orchestrator.

    Args:
        config: Configuration object
        args: Command-line arguments
    """
    print("\n" + "="*80)
    print("POST-TRAINING PRUNING COMPARISON EXPERIMENT")
    print("="*80)
    print("Workflow:")
    print("  1. Train base model (50 epochs)")
    print("  2. Our Method: Score (100 epochs) → Prune (20%) → Export (UPSCALE)")
    print("  3. L1 Baseline: Prune (20%) → Export (UPSCALE)")
    print("  4. Compare metrics")
    print("="*80)
    print(f"  Model: {config.MODEL_NAME}")
    print(f"  Dataset: {config.DATASET}")
    print(f"  Device: {config.DEVICE}")
    print(f"  Pruning ratio: {config.PRUNING_RATIO:.1%}")
    print("="*80)

    # Create output directories
    checkpoint_dir = Path(config.CHECKPOINT_DIR)
    results_dir = Path(config.RESULTS_DIR)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # Get data loaders
    print("\n" + "="*80)
    print("PHASE 0: DATA LOADING")
    print("="*80)
    train_loader, val_loader, test_loader = get_cifar100_loaders(
        data_root=config.DATA_ROOT,
        batch_size=config.BATCH_SIZE,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY
    )
    print(f"✓ Train: {len(train_loader.dataset)} samples")
    print(f"✓ Val: {len(val_loader.dataset)} samples")
    print(f"✓ Test: {len(test_loader.dataset)} samples")

    # Dummy input for tracing
    dummy_input = torch.rand((1, 3, 32, 32), device=config.DEVICE)

    # =========================================================================
    # PHASE 1: TRAIN BASE MODEL (50 EPOCHS)
    # =========================================================================

    trained_model_path = checkpoint_dir / 'trained_model.pth'

    if args.skip_training and trained_model_path.exists():
        print("\n" + "="*80)
        print("PHASE 1: LOADING PRE-TRAINED MODEL")
        print("="*80)
        print(f"Loading from: {trained_model_path}")
        base_model = load_model(trained_model_path, device=config.DEVICE)
        print("✓ Pre-trained model loaded")
    else:
        print("\n" + "="*80)
        print("PHASE 1: TRAIN BASE MODEL (50 EPOCHS)")
        print("="*80)
        base_model, history = train_base_model(config)
        print(f"✓ Base model trained (Val Acc: {history['val_accuracy'][-1]:.2f}%)")

    # Evaluate base model
    print("\n→ Evaluating base model on test set...")
    base_metrics = evaluate_model(base_model, test_loader, device=config.DEVICE)
    print(f"  ✓ Test Accuracy: {base_metrics['test_accuracy_top1']:.2f}% "
          f"(Top-5: {base_metrics['test_accuracy_top5']:.2f}%)")

    # Measure base model latency (with JIT, per UPSCALE methodology)
    print("\n→ Measuring base model latency (JIT, UPSCALE methodology)...")
    base_latency_metrics = measure_latency(
        model=base_model,
        dummy_input=dummy_input,
        num_runs=config.LATENCY_RUNS,
        warmup_runs=config.LATENCY_WARMUP,
        device=config.DEVICE,
        use_jit=True  # UPSCALE methodology
    )
    base_metrics.update(base_latency_metrics)
    print(f"  ✓ JIT Latency: {base_latency_metrics['mean_latency_ms']:.2f} ms")

    # =========================================================================
    # BRANCH 1: OUR METHOD
    # =========================================================================

    print("\n" + "="*80)
    print("BRANCH 1: OUR METHOD (ProxyV2 + UPSCALE-Aware Saliency)")
    print("="*80)

    # Step 1a: Compute importance scores (100 epochs)
    importance_scores_path = checkpoint_dir / 'importance_scores.pth'

    if args.skip_importance and importance_scores_path.exists():
        print("\n→ Loading pre-computed importance scores...")
        importance_scores = load_importance_scores(importance_scores_path)
        print(f"  ✓ Loaded scores for {len(importance_scores)} layers")
    else:
        print("\nStep 1a: Compute Importance Scores (100 epochs)")
        print("-" * 80)

        # Create fresh copy of base model for importance scoring
        model_for_importance = load_model(trained_model_path, device=config.DEVICE)

        importance_scores = compute_importance_scores(
            model=model_for_importance,
            train_loader=train_loader,
            config=config,
            method=config.IMPORTANCE_METHOD,
            epochs=config.IMPORTANCE_EPOCHS,
            device=config.DEVICE
        )

        # Save importance scores
        save_importance_scores(importance_scores, importance_scores_path)
        print(f"  ✓ Importance scores saved to: {importance_scores_path}")

    # Step 1b: Apply soft pruning via UPSCALE MaskingManager (custom scores)
    print("\nStep 1b: Apply Soft Pruning (20%) via UPSCALE API with Custom Scores")
    print("-" * 80)
    print("  ℹ️  Using OFFICIAL MaskingManager API (same as L1 Baseline)")
    print("  ℹ️  Difference: Custom importance scores from ProxyV2 + UPSCALE-Aware Saliency")

    # Create fresh copy of base model for pruning
    model_our_method = load_model(trained_model_path, device=config.DEVICE)

    # Apply soft pruning using MaskingManager + PrecomputedImportance
    # NOTE: Now returns only model (masking is internal to UPSCALE)
    model_our_method = our_method_prune(
        model=model_our_method,
        importance_scores=importance_scores,
        pruning_ratio=config.PRUNING_RATIO,
        device=config.DEVICE
    )

    print(f"  ✓ Soft pruning complete - model ready for UPSCALE export")

    # Step 1c: Export with UPSCALE + JIT (unified methodology)
    print("\nStep 1c: Export with UPSCALE + JIT")
    print("-" * 80)
    print("  ℹ️  Using UNIFIED export pipeline (same as L1 Baseline)")

    export_manager_our = UnifiedExportManager(config)

    # Use export_with_jit - now that Our Method uses MaskingManager, it can use PruningManager
    model_our_exported, export_stats_our = export_manager_our.export_with_jit(
        model=model_our_method,
        dummy_input=dummy_input
    )

    # Save exported model
    exported_our_path = checkpoint_dir / 'our_method_exported.pth'
    torch.jit.save(model_our_exported, exported_our_path)
    print(f"  ✓ Exported model saved to: {exported_our_path}")
    print(f"  ✓ Export stats: {export_stats_our['original_channels']} → {export_stats_our['exported_channels']} channels")

    # =========================================================================
    # BRANCH 2: L1 BASELINE
    # =========================================================================

    print("\n" + "="*80)
    print("BRANCH 2: L1 BASELINE")
    print("="*80)

    # Step 2a: Apply L1-based soft pruning (UPSCALE MaskingManager)
    print("\nStep 2a: Apply L1-based Soft Pruning (20%) via UPSCALE API")
    print("-" * 80)

    # Create fresh copy of base model for L1 pruning
    model_l1_baseline = load_model(trained_model_path, device=config.DEVICE)

    # Apply soft pruning using official UPSCALE MaskingManager
    # Note: Returns only model (no pruned_channels), as masking is internal to UPSCALE
    model_l1_baseline = l1_baseline_prune(
        model=model_l1_baseline,
        pruning_ratio=config.PRUNING_RATIO,
        device=config.DEVICE
    )

    # Note: No validation or save at this stage
    # Soft-pruned model will go directly to export pipeline where PruningManager
    # will apply hard pruning + channel reordering
    print(f"  ✓ Soft pruning complete - model ready for UPSCALE export")

    # Step 2b: Export with UPSCALE + JIT
    print("\nStep 2b: Export with UPSCALE + JIT")
    print("-" * 80)

    export_manager_l1 = UnifiedExportManager(config)

    model_l1_exported, export_stats_l1 = export_manager_l1.export_with_jit(
        model=model_l1_baseline,
        dummy_input=dummy_input
    )

    # Save exported model
    exported_l1_path = checkpoint_dir / 'l1_baseline_exported.pth'
    torch.jit.save(model_l1_exported, exported_l1_path)
    print(f"  ✓ Exported model saved to: {exported_l1_path}")
    print(f"  ✓ Export stats: {export_stats_l1['original_channels']} → {export_stats_l1['exported_channels']} channels")

    # =========================================================================
    # PHASE 4: METRICS COLLECTION AND COMPARISON
    # =========================================================================

    print("\n" + "="*80)
    print("PHASE 4: METRICS COLLECTION AND COMPARISON")
    print("="*80)

    # Collect metrics for our method
    print("\n→ Our Method Metrics:")
    our_method_metrics = collect_all_metrics(
        model=model_our_exported,
        test_loader=test_loader,
        dummy_input=dummy_input,
        config=config,
        method_name='our_method'
    )

    # Collect metrics for L1 baseline
    print("\n→ L1 Baseline Metrics:")
    l1_baseline_metrics = collect_all_metrics(
        model=model_l1_exported,
        test_loader=test_loader,
        dummy_input=dummy_input,
        config=config,
        method_name='l1_baseline'
    )

    # Compare methods
    comparison = compare_methods(our_method_metrics, l1_baseline_metrics)

    # Save comparison results
    results_path = results_dir / 'comparison_results.json'
    save_comparison_results(comparison, results_path)

    # =========================================================================
    # SUMMARY
    # =========================================================================

    print("\n" + "="*80)
    print("EXPERIMENT COMPLETE")
    print("="*80)
    print("\nBase Model Performance (Trained, 50 epochs):")
    print(f"  Test Accuracy: {base_metrics['test_accuracy_top1']:.2f}%")
    print(f"  JIT Latency: {base_metrics['mean_latency_ms']:.2f} ms (UPSCALE methodology)")
    print("\nOur Method Performance:")
    print(f"  Test Accuracy: {our_method_metrics['top1_accuracy']:.2f}%")
    print(f"  Mean Latency: {our_method_metrics['mean_latency_ms']:.2f} ms")
    print(f"  Parameters: {our_method_metrics['total_parameters']:,}")
    print("\nL1 Baseline Performance:")
    print(f"  Test Accuracy: {l1_baseline_metrics['top1_accuracy']:.2f}%")
    print(f"  Mean Latency: {l1_baseline_metrics['mean_latency_ms']:.2f} ms")
    print(f"  Parameters: {l1_baseline_metrics['total_parameters']:,}")
    print("\nRelative Improvement:")
    print(f"  Accuracy: {comparison['improvements']['accuracy_delta']:+.2f}% "
          f"({comparison['improvements']['accuracy_delta_pct']:+.2f}%)")
    print(f"  Latency: {comparison['improvements']['latency_speedup']:.3f}x speedup "
          f"({comparison['improvements']['latency_reduction_pct']:+.2f}%)")
    print(f"  Parameters: {comparison['improvements']['params_reduction']:,} fewer "
          f"({comparison['improvements']['params_reduction_pct']:+.2f}%)")
    print("\nSaved Files:")
    print(f"  Results: {results_path}")
    print(f"  Our Method: {exported_our_path}")
    print(f"  L1 Baseline: {exported_l1_path}")
    print("="*80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Post-training pruning comparison experiment"
    )

    parser.add_argument(
        '--skip-training',
        action='store_true',
        help='Skip training phase if trained model exists'
    )

    parser.add_argument(
        '--skip-importance',
        action='store_true',
        help='Skip importance scoring if scores exist'
    )

    parser.add_argument(
        '--device',
        type=str,
        default=None,
        help='Device to use (cuda/cpu), overrides config'
    )

    parser.add_argument(
        '--batch-size',
        type=int,
        default=None,
        help='Batch size, overrides config'
    )

    parser.add_argument(
        '--epochs',
        type=int,
        default=None,
        help='Training epochs, overrides config'
    )

    parser.add_argument(
        '--importance-epochs',
        type=int,
        default=None,
        help='Importance scoring epochs, overrides config'
    )

    parser.add_argument(
        '--pruning-ratio',
        type=float,
        default=None,
        help='Pruning ratio (0.0-1.0), overrides config'
    )

    args = parser.parse_args()

    # Create configuration
    config = BenchmarkConfig()

    # Apply command-line overrides
    if args.device is not None:
        config.DEVICE = args.device

    if args.batch_size is not None:
        config.BATCH_SIZE = args.batch_size

    if args.epochs is not None:
        config.EPOCHS = args.epochs

    if args.importance_epochs is not None:
        config.IMPORTANCE_EPOCHS = args.importance_epochs

    if args.pruning_ratio is not None:
        config.PRUNING_RATIO = args.pruning_ratio

    # Run main workflow
    try:
        main(config, args)
        print("\n✅ Experiment completed successfully!")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Experiment failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
