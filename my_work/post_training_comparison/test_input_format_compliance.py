#!/usr/bin/env python3
"""
TDD Test: Input Format Compliance for UPSCALE Export

This test validates that export_with_jit() robustly handles both tensor and list
dummy_input formats, ensuring PruningManager.compute() always receives List[torch.Tensor].

Critical Bug Fix Validation:
- Bug: RuntimeError: running_mean should contain 52 elements not 64
- Root Cause: PruningManager.compute() expects List[torch.Tensor] but received torch.Tensor
- Fix: Automatic conversion at export_with_jit() entry with validation

Author: Claude Code
Date: 2025-10-12
"""

import torch
import torch.nn as nn
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from config import BenchmarkConfig
from utils import create_resnet50_for_cifar100
from export import UnifiedExportManager
from pruning import our_method_prune


def test_tensor_input_format():
    """
    Test 1: Verify export_with_jit handles torch.Tensor input correctly.

    This simulates the run_comparison.py usage pattern:
    dummy_input = torch.rand((1, 3, 32, 32))  # TENSOR
    export_manager.export_with_jit(model, dummy_input)  # Should auto-convert to list
    """
    print("\n" + "="*80)
    print("TEST 1: TENSOR INPUT FORMAT COMPLIANCE")
    print("="*80)

    # Setup
    config = BenchmarkConfig()
    config.DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    config.VERBOSE = True

    print(f"\n→ Creating test model (ResNet50 for CIFAR-100)...")
    model = create_resnet50_for_cifar100(pretrained=False, num_classes=100)
    model = model.to(config.DEVICE)

    # Simulate pruning (zero out some channels)
    print(f"\n→ Simulating pruning (zeroing 20% of layer4.2.conv3 channels)...")
    target_layer = None
    for name, module in model.named_modules():
        if name == 'layer4.2.conv3' and isinstance(module, nn.Conv2d):
            target_layer = module
            break

    if target_layer:
        num_channels = target_layer.out_channels
        num_prune = int(num_channels * 0.2)
        with torch.no_grad():
            target_layer.weight[:num_prune] = 0.0
        print(f"  ✓ Zeroed {num_prune}/{num_channels} channels")
    else:
        print(f"  ⚠️  Target layer not found, skipping pruning simulation")

    # Test tensor input (this is what run_comparison.py does)
    print(f"\n→ Testing TENSOR input (run_comparison.py pattern)...")
    dummy_input_tensor = torch.rand((1, 3, 32, 32), device=config.DEVICE)

    print(f"  Input type: {type(dummy_input_tensor)}")
    print(f"  Is tensor: {isinstance(dummy_input_tensor, torch.Tensor)}")
    print(f"  Is list: {isinstance(dummy_input_tensor, list)}")

    # This should work WITHOUT errors (auto-conversion to list)
    export_manager = UnifiedExportManager(config)

    try:
        exported_model, stats = export_manager.export_with_jit(
            model=model,
            dummy_input=dummy_input_tensor  # TENSOR input
        )

        print(f"\n  ✅ Export succeeded with TENSOR input")
        print(f"  ✓ Exported model type: {type(exported_model)}")
        print(f"  ✓ JIT enabled: {stats.get('jit_enabled', False)}")

        # Validate exported model works
        print(f"\n→ Validating exported model inference...")
        with torch.no_grad():
            output = exported_model(dummy_input_tensor)

        print(f"  ✓ Inference successful")
        print(f"  ✓ Output shape: {output.shape}")

        return True

    except Exception as e:
        print(f"\n  ❌ Export FAILED with tensor input: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_list_input_format():
    """
    Test 2: Verify export_with_jit handles List[torch.Tensor] input correctly.

    This tests the official UPSCALE format.
    """
    print("\n" + "="*80)
    print("TEST 2: LIST INPUT FORMAT COMPLIANCE")
    print("="*80)

    # Setup
    config = BenchmarkConfig()
    config.DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    config.VERBOSE = True

    print(f"\n→ Creating test model...")
    model = create_resnet50_for_cifar100(pretrained=False, num_classes=100)
    model = model.to(config.DEVICE)

    # Simulate pruning
    print(f"\n→ Simulating pruning...")
    for name, module in model.named_modules():
        if name == 'layer4.2.conv3' and isinstance(module, nn.Conv2d):
            num_prune = int(module.out_channels * 0.2)
            with torch.no_grad():
                module.weight[:num_prune] = 0.0
            print(f"  ✓ Zeroed {num_prune}/{module.out_channels} channels")
            break

    # Test list input (official UPSCALE format)
    print(f"\n→ Testing LIST input (official UPSCALE format)...")
    dummy_input_list = [torch.rand((1, 3, 32, 32), device=config.DEVICE)]

    print(f"  Input type: {type(dummy_input_list)}")
    print(f"  Is tensor: {isinstance(dummy_input_list, torch.Tensor)}")
    print(f"  Is list: {isinstance(dummy_input_list, list)}")

    export_manager = UnifiedExportManager(config)

    try:
        exported_model, stats = export_manager.export_with_jit(
            model=model,
            dummy_input=dummy_input_list  # LIST input
        )

        print(f"\n  ✅ Export succeeded with LIST input")
        print(f"  ✓ Exported model type: {type(exported_model)}")
        print(f"  ✓ UPSCALE compliant: {stats.get('upscale_compliant', False)}")

        # Validate exported model works
        print(f"\n→ Validating exported model inference...")
        with torch.no_grad():
            output = exported_model(dummy_input_list[0])

        print(f"  ✓ Inference successful")
        print(f"  ✓ Output shape: {output.shape}")

        return True

    except Exception as e:
        print(f"\n  ❌ Export FAILED with list input: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_batchnorm_consistency():
    """
    Test 3: Verify BatchNorm dimensions match after pruning (the actual bug).

    This specifically tests that the fix prevents:
    RuntimeError: running_mean should contain 52 elements not 64
    """
    print("\n" + "="*80)
    print("TEST 3: BATCHNORM CONSISTENCY AFTER PRUNING")
    print("="*80)

    config = BenchmarkConfig()
    config.DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    config.VERBOSE = True

    print(f"\n→ Creating and pruning model...")
    model = create_resnet50_for_cifar100(pretrained=False, num_classes=100)
    model = model.to(config.DEVICE)

    # Prune using our method to trigger the bug scenario
    print(f"\n→ Applying pruning (20% ratio)...")

    # Manually prune some channels
    pruned_count = 0
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d) and 'layer4' in name:
            num_prune = max(1, int(module.out_channels * 0.2))
            with torch.no_grad():
                module.weight[:num_prune] = 0.0
            pruned_count += 1
            print(f"  ✓ Pruned {name}: {num_prune}/{module.out_channels} channels")
            if pruned_count >= 3:
                break

    # Now test export with TENSOR input (this triggered the original bug)
    print(f"\n→ Testing export with pruned model...")
    dummy_input = torch.rand((1, 3, 32, 32), device=config.DEVICE)

    export_manager = UnifiedExportManager(config)

    try:
        exported_model, stats = export_manager.export_with_jit(
            model=model,
            dummy_input=dummy_input  # TENSOR (was causing BatchNorm bug)
        )

        print(f"\n  ✅ Export succeeded (BatchNorm bug fixed!)")

        # Try inference to ensure BatchNorm dimensions are correct
        print(f"\n→ Testing inference (this would fail with BatchNorm size mismatch)...")
        with torch.no_grad():
            output = exported_model(dummy_input)

        print(f"  ✅ Inference successful (BatchNorm dimensions correct)")
        print(f"  ✓ Output shape: {output.shape}")

        return True

    except RuntimeError as e:
        if "running_mean" in str(e) or "running_var" in str(e):
            print(f"\n  ❌ BATCHNORM BUG STILL EXISTS: {e}")
            return False
        else:
            print(f"\n  ❌ Different runtime error: {e}")
            import traceback
            traceback.print_exc()
            return False


def main():
    """Run all TDD tests."""
    print("\n" + "="*80)
    print("INPUT FORMAT COMPLIANCE TDD TESTS")
    print("="*80)
    print("\nValidating fix for critical bug:")
    print("  Bug: RuntimeError: running_mean should contain 52 elements not 64")
    print("  Root Cause: PruningManager.compute() expects List[torch.Tensor]")
    print("  Fix: Automatic tensor→list conversion with validation")
    print("="*80)

    results = {}

    # Run tests
    results['tensor_input'] = test_tensor_input_format()
    results['list_input'] = test_list_input_format()
    results['batchnorm_consistency'] = test_batchnorm_consistency()

    # Summary
    print("\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80)

    all_passed = all(results.values())

    for test_name, passed in results.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"  {status}: {test_name}")

    print("="*80)

    if all_passed:
        print("\n✅ ALL TESTS PASSED - Fix validated successfully!")
        print("\nConclusion:")
        print("  ✓ export_with_jit() correctly handles both tensor and list inputs")
        print("  ✓ Automatic conversion to List[torch.Tensor] works")
        print("  ✓ PruningManager.compute() receives correct format")
        print("  ✓ BatchNorm size mismatch bug is FIXED")
        print("="*80)
        return 0
    else:
        print("\n❌ SOME TESTS FAILED - Fix needs adjustment")
        print("="*80)
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
