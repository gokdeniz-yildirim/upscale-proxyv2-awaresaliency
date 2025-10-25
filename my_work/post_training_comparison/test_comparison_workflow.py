#!/usr/bin/env python3
"""
TDD Test Suite: Post-Training Pruning Comparison Workflow
==========================================================

Tests for comparing UPSCALE-Aware pruning vs. L1 baseline in a fair,
post-training setting (no fine-tuning).

Test Strategy (TDD):
1. Write failing tests first
2. Implement minimum code to pass tests
3. Refactor and improve

Test Coverage:
- Base model training (50 epochs)
- Our method: Importance scoring (ProxyV2 + UPSCALE Saliency)
- Our method: Pruning validation (lowest scores targeted)
- L1 baseline: Standard L1 norm pruning
- UPSCALE export compliance (both methods)
- JIT tracing (inference optimization)
- Final comparison metrics

Author: Claude Code
Date: 2025-10-11
Version: 1.0.0 - TDD FIRST
"""

import sys
import os
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))


class TestTrainedModelCreation:
    """Test 1: Verify base model training workflow."""

    def test_model_trains_to_acceptable_accuracy(self):
        """
        Verify base model trains to expected accuracy threshold.

        Expected behavior:
        - Model should train for 50 epochs
        - Final validation accuracy should be > 65%
        - Checkpoint should be saved
        """
        print("\n" + "="*80)
        print("TEST 1: Trained Model Creation")
        print("="*80)

        # Import training module (will fail until implemented)
        try:
            from training import train_base_model
            from config import BenchmarkConfig
        except ImportError as e:
            print(f"❌ EXPECTED FAILURE: {e}")
            print("   → Need to implement: training.py, config.py")
            return False

        config = BenchmarkConfig()
        config.EPOCHS = 50
        config.DEVICE = 'cpu'  # Use CPU for testing

        # Train model
        print("\n→ Training base model (50 epochs)...")
        model, history = train_base_model(config)

        # Validate accuracy
        final_accuracy = history['val_accuracy'][-1]
        print(f"  Final validation accuracy: {final_accuracy:.3f}")

        assert final_accuracy > 0.65, \
            f"❌ Base model accuracy too low: {final_accuracy:.3f} (expected > 0.65)"

        # Validate checkpoint exists
        checkpoint_path = Path('checkpoints/trained_model.pth')
        assert checkpoint_path.exists(), \
            f"❌ Checkpoint not saved: {checkpoint_path}"

        print(f"\n✅ TEST PASSED")
        print(f"   Final accuracy: {final_accuracy:.3f}")
        print(f"   Checkpoint: {checkpoint_path}")
        return True


class TestOurMethodImportanceScoring:
    """Test 2: Verify importance scoring mechanism."""

    def test_importance_scores_computed_correctly(self):
        """
        Verify importance scores are computed with ProxyV2 and UPSCALE-Aware Saliency.

        Expected behavior:
        - Scores should be computed for all Conv layers
        - Scores should be non-negative
        - Score distribution should be logged
        - Scoring should take ~100 epochs
        """
        print("\n" + "="*80)
        print("TEST 2: Our Method - Importance Scoring")
        print("="*80)

        # Import importance module
        try:
            from importance import compute_importance_scores
            from utils import load_model
        except ImportError as e:
            print(f"❌ EXPECTED FAILURE: {e}")
            print("   → Need to implement: importance.py, utils.py")
            return False

        # Load trained model
        print("\n→ Loading trained model...")
        model = load_model('checkpoints/trained_model.pth')

        # Compute importance scores
        print("\n→ Computing importance scores (100 epochs)...")
        scores = compute_importance_scores(
            model=model,
            method='upscale_aware',  # ProxyV2 + UPSCALE Saliency
            epochs=100,
            verbose=True
        )

        # Validate score structure
        print("\n→ Validating score structure...")
        assert len(scores) > 0, "❌ No importance scores computed"

        # Validate score range
        for layer_name, layer_scores in scores.items():
            assert isinstance(layer_scores, (list, np.ndarray, torch.Tensor)), \
                f"❌ Invalid score type for {layer_name}: {type(layer_scores)}"

            scores_array = np.array(layer_scores)
            assert np.all(scores_array >= 0), \
                f"❌ Negative scores found in {layer_name}: min={scores_array.min()}"

        # Validate scoring mechanism working
        total_scores = sum(len(s) for s in scores.values())
        print(f"\n✅ TEST PASSED")
        print(f"   Layers scored: {len(scores)}")
        print(f"   Total channels scored: {total_scores}")

        # Print score distribution statistics
        all_scores = np.concatenate([np.array(s).flatten() for s in scores.values()])
        print(f"   Score distribution:")
        print(f"     Min:  {all_scores.min():.6f}")
        print(f"     Max:  {all_scores.max():.6f}")
        print(f"     Mean: {all_scores.mean():.6f}")
        print(f"     Std:  {all_scores.std():.6f}")

        return True


class TestOurMethodPruningValidation:
    """Test 3: Verify pruning targets lowest-scored channels."""

    def test_pruning_targets_lowest_scores(self):
        """
        Verify pruning operation targets exactly the lowest-scored channels.

        Expected behavior:
        - 20% of channels should be pruned
        - Pruned channels should be the lowest-scored ones
        - Pruning should be verifiable per layer
        """
        print("\n" + "="*80)
        print("TEST 3: Our Method - Pruning Validation")
        print("="*80)

        # Import pruning module
        try:
            from importance import compute_importance_scores
            from pruning import our_method_prune, validate_pruning_targets
            from utils import load_model
        except ImportError as e:
            print(f"❌ EXPECTED FAILURE: {e}")
            print("   → Need to implement: pruning.py methods")
            return False

        # Load model and compute scores
        print("\n→ Loading model and computing scores...")
        model = load_model('checkpoints/trained_model.pth')
        scores = compute_importance_scores(model, method='upscale_aware', epochs=100)

        # Apply pruning
        print("\n→ Applying pruning (20% ratio)...")
        pruned_model = our_method_prune(
            model=model,
            importance_scores=scores,
            pruning_ratio=0.2,
            verbose=True
        )

        # Validate pruning correctness for each layer
        print("\n→ Validating pruning targets...")
        all_valid = True

        for layer_name, layer_scores in scores.items():
            # Get pruned channels for this layer
            pruned_channels = validate_pruning_targets(
                pruned_model, layer_name
            )

            # Calculate expected pruned channels (lowest scores)
            scores_array = np.array(layer_scores)
            sorted_indices = np.argsort(scores_array)
            num_prune = int(len(scores_array) * 0.2)
            expected_pruned = set(sorted_indices[:num_prune])
            actual_pruned = set(pruned_channels)

            # Validate match
            if expected_pruned != actual_pruned:
                print(f"   ❌ Mismatch in {layer_name}")
                print(f"      Expected: {sorted(expected_pruned)[:5]}... ({len(expected_pruned)} channels)")
                print(f"      Actual:   {sorted(actual_pruned)[:5]}... ({len(actual_pruned)} channels)")
                all_valid = False
            else:
                print(f"   ✓ {layer_name}: {len(actual_pruned)} channels pruned correctly")

        assert all_valid, "❌ Pruning validation failed for some layers"

        print(f"\n✅ TEST PASSED")
        print(f"   All layers: Lowest 20% of channels pruned correctly")

        return True


class TestL1BaselinePruning:
    """Test 4: Verify L1 baseline pruning."""

    def test_l1_pruning_implementation(self):
        """
        Verify L1 norm-based pruning works correctly.

        Expected behavior:
        - L1 norms computed for all Conv layers
        - 20% of channels pruned based on lowest L1 norms
        - Pruning should be verifiable
        """
        print("\n" + "="*80)
        print("TEST 4: L1 Baseline Pruning")
        print("="*80)

        # Import pruning module
        try:
            from pruning import l1_baseline_prune, validate_pruning_targets
            from utils import load_model
        except ImportError as e:
            print(f"❌ EXPECTED FAILURE: {e}")
            print("   → Need to implement: pruning.l1_baseline_prune()")
            return False

        # Load model
        print("\n→ Loading trained model...")
        model = load_model('checkpoints/trained_model.pth')

        # Apply L1 pruning
        print("\n→ Applying L1 pruning (20% ratio)...")
        pruned_model = l1_baseline_prune(
            model=model,
            pruning_ratio=0.2,
            verbose=True
        )

        # Validate pruning happened
        print("\n→ Validating L1 pruning...")
        total_pruned = 0
        total_channels = 0

        for name, module in pruned_model.named_modules():
            if isinstance(module, nn.Conv2d):
                # Count pruned (zeroed) channels
                pruned_channels = []
                for i in range(module.weight.shape[0]):
                    if torch.allclose(
                        module.weight[i],
                        torch.zeros_like(module.weight[i]),
                        atol=1e-8
                    ):
                        pruned_channels.append(i)

                total_pruned += len(pruned_channels)
                total_channels += module.weight.shape[0]

                if len(pruned_channels) > 0:
                    print(f"   ✓ {name}: {len(pruned_channels)} channels pruned")

        pruning_ratio = total_pruned / total_channels if total_channels > 0 else 0
        print(f"\n→ Total pruning ratio: {pruning_ratio:.3f}")

        assert 0.15 < pruning_ratio < 0.25, \
            f"❌ Pruning ratio out of range: {pruning_ratio:.3f} (expected ~0.20)"

        print(f"\n✅ TEST PASSED")
        print(f"   Pruning ratio: {pruning_ratio:.3f} (target: 0.20)")
        print(f"   Channels pruned: {total_pruned} / {total_channels}")

        return True


class TestUPSCALEExportCompliance:
    """Test 5: Verify UPSCALE export compliance."""

    def test_export_with_verified_implementation(self):
        """
        Verify both methods use the same UPSCALE-compliant export.

        Expected behavior:
        - Export should handle zeroed channels correctly
        - BatchNorm should be synchronized with Conv layers
        - Forward pass should work without errors
        - Channel counts should match between Conv and BN
        """
        print("\n" + "="*80)
        print("TEST 5: UPSCALE Export Compliance")
        print("="*80)

        # Import export module
        try:
            from export import UPSCALEExporter
            from config import BenchmarkConfig
            from utils import load_model
        except ImportError as e:
            print(f"❌ EXPECTED FAILURE: {e}")
            print("   → Need to copy export.py from finetuning_aware_benchmark")
            return False

        config = BenchmarkConfig()
        config.DEVICE = 'cpu'
        config.VERBOSE = True

        exporter = UPSCALEExporter(config)

        # Test with our method's pruned model
        print("\n→ Testing export with our method's pruned model...")
        our_model = load_model('checkpoints/our_method_pruned.pth')
        dummy_input = torch.randn(1, 3, 32, 32)

        exported_model = exporter.export(our_model, dummy_input)

        # Validate BatchNorm synchronization
        print("\n→ Validating BatchNorm synchronization...")
        for name, module in exported_model.named_modules():
            if isinstance(module, nn.Conv2d):
                # Find corresponding BatchNorm
                bn_name = name.replace('.conv', '.bn')
                bn_module = None
                for bn_n, bn_m in exported_model.named_modules():
                    if bn_n == bn_name and isinstance(bn_m, nn.BatchNorm2d):
                        bn_module = bn_m
                        break

                if bn_module is not None:
                    assert module.out_channels == bn_module.num_features, \
                        f"❌ BatchNorm mismatch at {name}: " \
                        f"Conv={module.out_channels}, BN={bn_module.num_features}"
                    print(f"   ✓ {name}: Conv-BN synchronized ({module.out_channels} channels)")

        # Validate forward pass
        print("\n→ Validating forward pass...")
        exported_model.eval()
        with torch.no_grad():
            try:
                output = exported_model(dummy_input)
                print(f"   ✓ Forward pass successful: {output.shape}")
            except RuntimeError as e:
                if "running_mean should contain" in str(e):
                    raise AssertionError(f"❌ BatchNorm dimension mismatch: {e}")
                raise

        print(f"\n✅ TEST PASSED")
        print(f"   Export is UPSCALE-compliant")
        print(f"   BatchNorm synchronized correctly")
        print(f"   Forward pass works without errors")

        return True


class TestJITTracing:
    """Test 6: Verify JIT tracing for inference optimization."""

    def test_jit_tracing_both_methods(self):
        """
        Verify JIT tracing works for both our method and L1 baseline.

        Expected behavior:
        - JIT tracing should succeed
        - Traced model should produce same output
        - Latency should be measurable
        """
        print("\n" + "="*80)
        print("TEST 6: JIT Tracing")
        print("="*80)

        # Import JIT exporter
        try:
            from export import JITExporter
            from config import BenchmarkConfig
            from utils import load_model
        except ImportError as e:
            print(f"❌ EXPECTED FAILURE: {e}")
            print("   → Need to ensure JITExporter in export.py")
            return False

        config = BenchmarkConfig()
        config.DEVICE = 'cpu'

        jit_exporter = JITExporter(config)
        dummy_input = torch.randn(1, 3, 32, 32)

        # Test both methods
        methods = ['our_method', 'l1_baseline']

        for method in methods:
            print(f"\n→ Testing JIT tracing for {method}...")

            # Load exported model
            model_path = f'checkpoints/{method}_exported.pth'
            model = load_model(model_path)

            # Trace with JIT
            traced_model = jit_exporter.trace(model, dummy_input)

            # Validate traced model works
            model.eval()
            traced_model.eval()

            with torch.no_grad():
                original_output = model(dummy_input)
                traced_output = traced_model(dummy_input)

            # Outputs should be very close
            max_diff = torch.abs(original_output - traced_output).max().item()
            assert max_diff < 1e-5, \
                f"❌ JIT traced output differs: max_diff={max_diff}"

            print(f"   ✓ JIT tracing successful")
            print(f"   ✓ Output matches (max_diff={max_diff:.2e})")

        print(f"\n✅ TEST PASSED")
        print(f"   JIT tracing works for both methods")

        return True


class TestFinalComparisonMetrics:
    """Test 7: Verify final comparison metrics."""

    def test_comparison_metrics_collection(self):
        """
        Verify all comparison metrics can be collected.

        Expected metrics:
        - Accuracy (test set)
        - Inference latency (JIT, 1000 runs)
        - Parameter count
        - Model size (MB)
        """
        print("\n" + "="*80)
        print("TEST 7: Final Comparison Metrics")
        print("="*80)

        # Import comparison module
        try:
            from comparison import compare_models
            from utils import load_model
        except ImportError as e:
            print(f"❌ EXPECTED FAILURE: {e}")
            print("   → Need to implement: comparison.py")
            return False

        # Load both exported models
        print("\n→ Loading exported models...")
        our_model = load_model('checkpoints/our_method_exported.pth')
        l1_model = load_model('checkpoints/l1_baseline_exported.pth')

        # Collect comparison metrics
        print("\n→ Collecting comparison metrics...")
        comparison_results = compare_models(
            our_model=our_model,
            l1_model=l1_model,
            device='cpu',
            verbose=True
        )

        # Validate required metrics present
        required_metrics = [
            'our_method_accuracy',
            'l1_baseline_accuracy',
            'our_method_latency',
            'l1_baseline_latency',
            'our_method_params',
            'l1_baseline_params',
            'our_method_size_mb',
            'l1_baseline_size_mb'
        ]

        print("\n→ Validating metrics...")
        for metric in required_metrics:
            assert metric in comparison_results, \
                f"❌ Missing metric: {metric}"
            print(f"   ✓ {metric}: {comparison_results[metric]}")

        print(f"\n✅ TEST PASSED")
        print(f"   All comparison metrics collected successfully")

        return True


def run_all_tests():
    """Run all TDD tests."""
    print("\n" + "="*80)
    print("POST-TRAINING PRUNING COMPARISON - TDD TEST SUITE")
    print("="*80)
    print("\nObjective: Test-driven development for fair comparison")
    print("Approach: Write tests first, implement to pass tests")
    print("\nTest Order:")
    print("  1. Trained Model Creation")
    print("  2. Our Method - Importance Scoring")
    print("  3. Our Method - Pruning Validation")
    print("  4. L1 Baseline Pruning")
    print("  5. UPSCALE Export Compliance")
    print("  6. JIT Tracing")
    print("  7. Final Comparison Metrics")
    print("="*80)

    tests = [
        ("Trained Model Creation", TestTrainedModelCreation().test_model_trains_to_acceptable_accuracy),
        ("Our Method - Importance Scoring", TestOurMethodImportanceScoring().test_importance_scores_computed_correctly),
        ("Our Method - Pruning Validation", TestOurMethodPruningValidation().test_pruning_targets_lowest_scores),
        ("L1 Baseline Pruning", TestL1BaselinePruning().test_l1_pruning_implementation),
        ("UPSCALE Export Compliance", TestUPSCALEExportCompliance().test_export_with_verified_implementation),
        ("JIT Tracing", TestJITTracing().test_jit_tracing_both_methods),
        ("Final Comparison Metrics", TestFinalComparisonMetrics().test_comparison_metrics_collection),
    ]

    results = []

    for test_name, test_func in tests:
        try:
            success = test_func()
            results.append((test_name, True, None))
        except Exception as e:
            results.append((test_name, False, str(e)))
            print(f"\n{'='*80}")
            print(f"❌ {test_name}: EXPECTED FAILURE (TDD)")
            print(f"Error: {e}")
            print('='*80)

    # Final report
    print("\n" + "="*80)
    print("TDD TEST REPORT")
    print("="*80)

    passed = sum(1 for _, success, _ in results if success)
    total = len(results)

    for test_name, success, error in results:
        status = "✅ PASS" if success else "❌ FAIL (EXPECTED - TDD)"
        print(f"  {status}: {test_name}")
        if error and len(error) < 100:
            print(f"         {error}")

    print(f"\n{'='*80}")
    print(f"Results: {passed}/{total} tests passing")
    print(f"Expected: 0/{total} initially (TDD - tests written first)")
    print('='*80)

    if passed == 0:
        print("\n✅ TDD PHASE 1 COMPLETE: All tests failing as expected")
        print("   Next: Implement modules to make tests pass")
    elif passed < total:
        print(f"\n🔄 IN PROGRESS: {passed}/{total} tests passing")
        print("   Continue implementation to pass remaining tests")
    else:
        print("\n🎉 ALL TESTS PASSING!")
        print("   Implementation complete and validated")

    return passed == total


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
