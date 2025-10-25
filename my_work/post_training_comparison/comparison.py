#!/usr/bin/env python3
"""
Comparison and metrics collection module.

Collects and compares metrics for pruned models:
- Accuracy (top-1, top-5)
- Latency (inference time)
- Model size (parameters, disk size)

Author: Claude Code
Date: 2025-10-11
"""

import torch
import torch.nn as nn
from typing import Dict, Any
from pathlib import Path
import time
import json
import numpy as np

from config import BenchmarkConfig
from utils import count_parameters, get_model_size_mb, AverageMeter, accuracy


def measure_accuracy(
    model: nn.Module,
    test_loader,
    device: str = 'cuda'
) -> Dict[str, float]:
    """
    Measure model accuracy on test set.

    Args:
        model: Model to evaluate
        test_loader: Test data loader
        device: Device for computation

    Returns:
        Dictionary with accuracy metrics
    """
    device = torch.device(device)
    model = model.to(device)
    model.eval()

    print("  → Measuring accuracy...")

    criterion = nn.CrossEntropyLoss()
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()

    with torch.no_grad():
        for batch_idx, (data, target) in enumerate(test_loader):
            data, target = data.to(device), target.to(device)

            # Forward pass
            output = model(data)
            loss = criterion(output, target)

            # Measure accuracy
            acc1, acc5 = accuracy(output, target, topk=(1, 5))

            # Update meters
            losses.update(loss.item(), data.size(0))
            top1.update(acc1.item(), data.size(0))
            top5.update(acc5.item(), data.size(0))

    print(f"    ✓ Top-1: {top1.avg:.2f}%, Top-5: {top5.avg:.2f}%")

    return {
        'test_loss': losses.avg,
        'top1_accuracy': top1.avg,
        'top5_accuracy': top5.avg
    }


def measure_latency(
    model: nn.Module,
    dummy_input: torch.Tensor,
    num_runs: int = 1000,
    warmup_runs: int = 100,
    device: str = 'cuda',
    use_jit: bool = True
) -> Dict[str, float]:
    """
    Measure inference latency with proper warmup, following UPSCALE methodology.

    IMPORTANT: This function uses JIT tracing by default to ensure consistency
    with UPSCALE's official latency measurement methodology (paper/utils.py).

    Reference: ml-upscale-0.1.1/paper/utils.py:39
    Official UPSCALE methodology:
        jit = torch.jit.trace(model, [x], strict=False).to(x.device)
        f = lambda: jit(x)

    Args:
        model: Model to benchmark
        dummy_input: Input tensor for inference
        num_runs: Number of inference runs for measurement
        warmup_runs: Number of warmup runs
        device: Device for computation
        use_jit: Whether to use JIT tracing (default: True, per UPSCALE methodology)

    Returns:
        Dictionary with latency statistics
    """
    device = torch.device(device)
    model = model.to(device)
    model.eval()

    dummy_input = dummy_input.to(device)

    print(f"  → Measuring latency ({num_runs} runs, {warmup_runs} warmup)...")

    # UPSCALE METHODOLOGY: JIT trace the model first
    if use_jit:
        print(f"    → JIT tracing model (UPSCALE methodology)...")
        try:
            jit_model = torch.jit.trace(model, [dummy_input], strict=False).to(device)
            print(f"    ✓ JIT trace successful")
            # Use JIT traced model for measurement
            model_to_measure = jit_model
        except Exception as e:
            print(f"    ⚠️  JIT trace failed ({e}), falling back to eager mode")
            model_to_measure = model
    else:
        model_to_measure = model

    # Warmup
    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = model_to_measure(dummy_input)

    # Synchronize before measurement (for CUDA)
    if device.type == 'cuda':
        torch.cuda.synchronize()

    # Measure latency
    latencies = []

    with torch.no_grad():
        for _ in range(num_runs):
            if device.type == 'cuda':
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)

                start.record()
                _ = model_to_measure(dummy_input)
                end.record()

                torch.cuda.synchronize()
                latency = start.elapsed_time(end)  # milliseconds
                latencies.append(latency)
            else:
                start = time.perf_counter()
                _ = model_to_measure(dummy_input)
                end = time.perf_counter()
                latency = (end - start) * 1000  # convert to milliseconds
                latencies.append(latency)

    latencies = np.array(latencies)

    results = {
        'mean_latency_ms': float(np.mean(latencies)),
        'median_latency_ms': float(np.median(latencies)),
        'std_latency_ms': float(np.std(latencies)),
        'min_latency_ms': float(np.min(latencies)),
        'max_latency_ms': float(np.max(latencies)),
        'p95_latency_ms': float(np.percentile(latencies, 95)),
        'p99_latency_ms': float(np.percentile(latencies, 99))
    }

    print(f"    ✓ Mean: {results['mean_latency_ms']:.2f} ms, "
          f"Median: {results['median_latency_ms']:.2f} ms, "
          f"P95: {results['p95_latency_ms']:.2f} ms")

    return results


def measure_model_size(model: nn.Module) -> Dict[str, Any]:
    """
    Measure model size metrics.

    Args:
        model: Model to measure

    Returns:
        Dictionary with size metrics
    """
    print("  → Measuring model size...")

    total_params = count_parameters(model)
    size_mb = get_model_size_mb(model)

    # Count parameters by type
    conv_params = sum(
        p.numel() for name, p in model.named_parameters()
        if 'conv' in name.lower() and p.requires_grad
    )

    bn_params = sum(
        p.numel() for name, p in model.named_parameters()
        if 'bn' in name.lower() or 'norm' in name.lower() and p.requires_grad
    )

    fc_params = sum(
        p.numel() for name, p in model.named_parameters()
        if 'fc' in name.lower() or 'linear' in name.lower() and p.requires_grad
    )

    results = {
        'total_parameters': total_params,
        'conv_parameters': conv_params,
        'bn_parameters': bn_params,
        'fc_parameters': fc_params,
        'model_size_mb': size_mb
    }

    print(f"    ✓ Total params: {total_params:,}, Size: {size_mb:.2f} MB")

    return results


def collect_all_metrics(
    model: nn.Module,
    test_loader,
    dummy_input: torch.Tensor,
    config: BenchmarkConfig,
    method_name: str
) -> Dict[str, Any]:
    """
    Collect all metrics for a model.

    Args:
        model: Model to evaluate
        test_loader: Test data loader
        dummy_input: Input for latency measurement
        config: Configuration
        method_name: Name of the method ('our_method' or 'l1_baseline')

    Returns:
        Dictionary with all metrics
    """
    print(f"\n{'='*80}")
    print(f"COLLECTING METRICS: {method_name.upper()}")
    print('='*80)

    metrics = {
        'method': method_name
    }

    # Accuracy
    accuracy_metrics = measure_accuracy(model, test_loader, device=config.DEVICE)
    metrics.update(accuracy_metrics)

    # Latency
    latency_metrics = measure_latency(
        model,
        dummy_input,
        num_runs=config.LATENCY_RUNS,
        warmup_runs=config.LATENCY_WARMUP,
        device=config.DEVICE
    )
    metrics.update(latency_metrics)

    # Model size
    size_metrics = measure_model_size(model)
    metrics.update(size_metrics)

    print('='*80)

    return metrics


def compare_methods(
    our_method_metrics: Dict[str, Any],
    l1_baseline_metrics: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Compare two methods and compute relative improvements.

    Args:
        our_method_metrics: Metrics for our method
        l1_baseline_metrics: Metrics for L1 baseline

    Returns:
        Comparison dictionary with relative improvements
    """
    print("\n" + "="*80)
    print("METHOD COMPARISON")
    print("="*80)

    comparison = {
        'our_method': our_method_metrics,
        'l1_baseline': l1_baseline_metrics,
        'improvements': {}
    }

    # Accuracy comparison (higher is better)
    acc_our = our_method_metrics['top1_accuracy']
    acc_l1 = l1_baseline_metrics['top1_accuracy']
    acc_improvement = acc_our - acc_l1
    acc_improvement_pct = (acc_improvement / acc_l1) * 100 if acc_l1 > 0 else 0

    comparison['improvements']['accuracy_delta'] = acc_improvement
    comparison['improvements']['accuracy_delta_pct'] = acc_improvement_pct

    print(f"\n📊 Accuracy (Top-1):")
    print(f"  Our Method:   {acc_our:.2f}%")
    print(f"  L1 Baseline:  {acc_l1:.2f}%")
    print(f"  Improvement:  {acc_improvement:+.2f}% ({acc_improvement_pct:+.2f}%)")

    # Latency comparison (lower is better)
    lat_our = our_method_metrics['mean_latency_ms']
    lat_l1 = l1_baseline_metrics['mean_latency_ms']
    lat_speedup = (lat_l1 / lat_our) if lat_our > 0 else 0
    lat_reduction = lat_l1 - lat_our
    lat_reduction_pct = (lat_reduction / lat_l1) * 100 if lat_l1 > 0 else 0

    comparison['improvements']['latency_speedup'] = lat_speedup
    comparison['improvements']['latency_reduction_ms'] = lat_reduction
    comparison['improvements']['latency_reduction_pct'] = lat_reduction_pct

    print(f"\n⚡ Latency (Mean):")
    print(f"  Our Method:   {lat_our:.2f} ms")
    print(f"  L1 Baseline:  {lat_l1:.2f} ms")
    print(f"  Speedup:      {lat_speedup:.3f}x ({lat_reduction_pct:+.2f}%)")

    # Parameters comparison (lower is better after pruning)
    params_our = our_method_metrics['total_parameters']
    params_l1 = l1_baseline_metrics['total_parameters']
    params_reduction = params_l1 - params_our
    params_reduction_pct = (params_reduction / params_l1) * 100 if params_l1 > 0 else 0

    comparison['improvements']['params_reduction'] = params_reduction
    comparison['improvements']['params_reduction_pct'] = params_reduction_pct

    print(f"\n📦 Model Size:")
    print(f"  Our Method:   {params_our:,} params ({our_method_metrics['model_size_mb']:.2f} MB)")
    print(f"  L1 Baseline:  {params_l1:,} params ({l1_baseline_metrics['model_size_mb']:.2f} MB)")
    print(f"  Reduction:    {params_reduction:,} params ({params_reduction_pct:+.2f}%)")

    # Summary
    print(f"\n{'='*80}")
    print("SUMMARY")
    print('='*80)

    if acc_improvement > 0 and lat_speedup > 1.0:
        print("✅ Our method is BETTER: Higher accuracy AND lower latency")
    elif acc_improvement > 0:
        print("⚠️  Our method has HIGHER accuracy but SIMILAR/HIGHER latency")
    elif lat_speedup > 1.0:
        print("⚠️  Our method has LOWER latency but SIMILAR/LOWER accuracy")
    else:
        print("❌ L1 baseline performs better on both metrics")

    print('='*80)

    return comparison


def save_comparison_results(
    comparison: Dict[str, Any],
    filepath: Path
):
    """
    Save comparison results to JSON file.

    Args:
        comparison: Comparison dictionary
        filepath: Path to save results
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    with open(filepath, 'w') as f:
        json.dump(comparison, f, indent=2)

    print(f"\n✓ Results saved to: {filepath}")


def load_comparison_results(filepath: Path) -> Dict[str, Any]:
    """
    Load comparison results from JSON file.

    Args:
        filepath: Path to results file

    Returns:
        Comparison dictionary
    """
    filepath = Path(filepath)

    if not filepath.exists():
        raise FileNotFoundError(f"Results file not found: {filepath}")

    with open(filepath, 'r') as f:
        comparison = json.load(f)

    return comparison


if __name__ == "__main__":
    print("="*80)
    print("COMPARISON MODULE TEST")
    print("="*80)

    from utils import create_resnet50_for_cifar100, get_cifar100_loaders
    from config import BenchmarkConfig

    # Create config
    config = BenchmarkConfig()
    config.DEVICE = 'cpu'
    config.BATCH_SIZE = 64
    config.NUM_WORKERS = 2
    config.LATENCY_RUNS = 100  # Reduced for testing
    config.LATENCY_WARMUP = 10

    # Create model
    print("\n→ Creating model...")
    model = create_resnet50_for_cifar100(pretrained=False)
    print("  ✓ Model created")

    # Get data
    print("\n→ Loading data...")
    _, _, test_loader = get_cifar100_loaders(
        batch_size=config.BATCH_SIZE,
        num_workers=config.NUM_WORKERS
    )
    print("  ✓ Data loaded")

    # Create dummy input
    dummy_input = torch.rand((1, 3, 32, 32))

    # Collect metrics
    print("\n→ Collecting metrics...")
    metrics = collect_all_metrics(
        model=model,
        test_loader=test_loader,
        dummy_input=dummy_input,
        config=config,
        method_name='test_method'
    )

    print("\n→ Validation:")
    print(f"  ✓ Metrics collected: {len(metrics)} items")
    print(f"  ✓ Top-1 accuracy: {metrics['top1_accuracy']:.2f}%")
    print(f"  ✓ Mean latency: {metrics['mean_latency_ms']:.2f} ms")
    print(f"  ✓ Total parameters: {metrics['total_parameters']:,}")

    print("\n" + "="*80)
    print("✅ COMPARISON MODULE TEST PASSED")
    print("="*80)
