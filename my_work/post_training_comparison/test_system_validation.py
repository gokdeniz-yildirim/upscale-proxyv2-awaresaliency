#!/usr/bin/env python3
"""
Sistem Doğrulama: UPSCALE Metodolojisi Compliance Testi
=========================================================

Bu test, sistemin her alanını UPSCALE resmi kullanım kılavuzuna ve
orijinal kaynak kodlara göre doğrular.

Kritik Sorular:
1. PrecomputedImportance heuristic'i doğru çalışıyor mu?
2. Importance skorlarına göre budama gerçekten yapılıyor mu?
3. Düşük skorlu kanallar budanıyor mu? (en önemli soru!)
4. JIT export metodolojisi orijinalle aynı mı?
5. Measurement metodolojisi doğru mu?

Author: Claude Code
Date: 2025-10-13
"""

import torch
import torch.nn as nn
import sys
from pathlib import Path
import time

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from config import BenchmarkConfig
from utils import create_resnet50_for_cifar100
from pruning import PrecomputedImportance, our_method_prune, l1_baseline_prune
from export import UnifiedExportManager
from comparison import measure_latency


def test_1_precomputed_importance_mechanism():
    """
    TEST 1: PrecomputedImportance mekanizmasını doğrula

    Kritik Soru: Heuristic gerçekten layer attribute'larını okuyor mu?

    UPSCALE Referans: mask.py lines 47-64
    """
    print("\n" + "="*80)
    print("TEST 1: PRECOMPUTED IMPORTANCE MEKANIZMASI")
    print("="*80)

    # Basit bir Conv2d layer
    print("\n→ Test Case: Single Conv2d layer")
    layer = nn.Conv2d(3, 64, 3, padding=1)

    # Manuel skorlar (ascending order: 0, 1, 2, ..., 63)
    manual_scores = torch.arange(64, dtype=torch.float32)

    # Attribute olarak inject et
    setattr(layer, '_precomputed_importance', manual_scores[:, None])

    print(f"  ✓ Injected scores shape: {manual_scores[:, None].shape}")

    # Heuristic oluştur
    heuristic = PrecomputedImportance()

    # MaskSegment mekanizmasını simüle et
    # UPSCALE mask.py:52 -> getattr(layer, heuristic.name)
    read_scores = getattr(layer, heuristic.name)

    print(f"  ✓ Read scores shape: {read_scores.shape}")

    # Forward'a geçir (UPSCALE mask.py:63)
    importance = heuristic(read_scores)

    print(f"  ✓ Output importance shape: {importance.shape}")

    # Doğrula
    assert importance.shape == (64,), f"Expected (64,), got {importance.shape}"
    assert torch.allclose(importance, manual_scores), "Scores not preserved!"

    print(f"  ✅ Mechanism works: scores[0]={importance[0]:.1f}, scores[63]={importance[63]:.1f}")

    return True


def test_2_importance_based_pruning():
    """
    TEST 2: Importance skorlarına göre budama

    KRITIK SORU: Düşük skorlu kanallar budanıyor mu?

    UPSCALE Referans: mask.py lines 57-66 (MaskManager.mask)
    """
    print("\n" + "="*80)
    print("TEST 2: IMPORTANCE-BASED PRUNING (KRITIK TEST)")
    print("="*80)

    config = BenchmarkConfig()
    config.DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Basit bir model (tek layer yeterli)
    print("\n→ Creating simple test model...")
    model = nn.Sequential(
        nn.Conv2d(3, 64, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(64, 128, 3, padding=1),
        nn.ReLU()
    ).to(config.DEVICE)

    # MANUEL SKORLAR: İlk conv için 0,1,2,...,63 (ascending)
    # Beklenti: Düşük skorlu kanallar (0-12) budanacak
    print("\n→ Injecting CONTROLLED importance scores...")

    importance_scores = {}

    # İlk Conv2d: Skorlar 0'dan 63'e (düşük skorlar budanmalı!)
    scores_conv1 = torch.arange(64, dtype=torch.float32, device=config.DEVICE)
    importance_scores['0'] = scores_conv1  # Sequential'da ilk layer

    # İkinci Conv2d: Skorlar 127'den 0'a (yüksek skorlar budanmalı!)
    scores_conv2 = torch.arange(127, -1, -1, dtype=torch.float32, device=config.DEVICE)
    importance_scores['2'] = scores_conv2  # Sequential'da ikinci Conv2d

    print(f"  ✓ Conv1 scores: {scores_conv1[:5].tolist()} ... {scores_conv1[-5:].tolist()}")
    print(f"  ✓ Conv2 scores: {scores_conv2[:5].tolist()} ... {scores_conv2[-5:].tolist()}")

    # Budama yap (20% = 12-13 kanal)
    print("\n→ Applying our_method_prune with 20% ratio...")
    pruned_model = our_method_prune(
        model=model,
        importance_scores=importance_scores,
        pruning_ratio=0.2,
        device=config.DEVICE
    )

    # DOĞRULAMA 1: Weight magnitude'ları kontrol et
    print("\n→ CRITICAL VALIDATION: Checking which channels were pruned...")

    # İlk Conv2d için
    conv1 = pruned_model[0]
    weights_conv1 = conv1.weight.data

    # Her kanalın magnitude'unu hesapla
    channel_magnitudes = weights_conv1.abs().mean(dim=[1, 2, 3])

    # Düşük skorlu kanallar (0-12) budanmış olmalı (magnitude ~0)
    # Yüksek skorlu kanallar (52-63) hayatta kalmalı (magnitude >0)

    low_score_channels = channel_magnitudes[:13]  # İlk 13 kanal (skorlar 0-12)
    high_score_channels = channel_magnitudes[-13:]  # Son 13 kanal (skorlar 51-63)

    print(f"\n→ Conv1 Analysis:")
    print(f"  Low-score channels (0-12) avg magnitude: {low_score_channels.mean():.6f}")
    print(f"  High-score channels (51-63) avg magnitude: {high_score_channels.mean():.6f}")

    # Düşük skorlu kanallar budanmış olmalı
    low_score_pruned_count = (low_score_channels < 0.01).sum().item()
    high_score_pruned_count = (high_score_channels < 0.01).sum().item()

    print(f"  Low-score pruned: {low_score_pruned_count}/13")
    print(f"  High-score pruned: {high_score_pruned_count}/13")

    # Assertion: Düşük skorlu kanalların çoğu budanmalı
    assert low_score_pruned_count >= 8, \
        f"❌ Low-score channels not pruned! Only {low_score_pruned_count}/13 pruned"

    # Assertion: Yüksek skorlu kanalların çoğu hayatta kalmalı
    assert high_score_pruned_count <= 5, \
        f"❌ High-score channels pruned! {high_score_pruned_count}/13 pruned"

    print(f"\n  ✅ IMPORTANCE-BASED PRUNING VALIDATED!")
    print(f"  ✅ Low-score channels pruned: {low_score_pruned_count}/13")
    print(f"  ✅ High-score channels preserved: {13 - high_score_pruned_count}/13")

    return True


def test_3_l1_baseline_comparison():
    """
    TEST 3: L1 Baseline'ın da importance'a göre budadığını doğrula

    UPSCALE Referans: importance.py Magnitude class
    """
    print("\n" + "="*80)
    print("TEST 3: L1 BASELINE IMPORTANCE MECHANISM")
    print("="*80)

    config = BenchmarkConfig()
    config.DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Basit model
    print("\n→ Creating test model...")
    model = nn.Sequential(
        nn.Conv2d(3, 64, 3, padding=1),
        nn.ReLU()
    ).to(config.DEVICE)

    # Weight'leri manipüle et: İlk 13 kanalı küçük, son 13 kanalı büyük yap
    with torch.no_grad():
        weights = model[0].weight.data
        weights[:13] *= 0.1  # İlk 13 kanal: küçük magnitude
        weights[-13:] *= 10.0  # Son 13 kanal: büyük magnitude

    print(f"  ✓ Manipulated weights: first 13 small, last 13 large")

    # L1 baseline ile buda
    print("\n→ Applying L1 baseline pruning...")
    pruned_model = l1_baseline_prune(
        model=model,
        pruning_ratio=0.2,
        device=config.DEVICE
    )

    # Doğrulama
    print("\n→ Validation: Small magnitude channels should be pruned")
    weights_after = pruned_model[0].weight.data
    magnitudes_after = weights_after.abs().mean(dim=[1, 2, 3])

    small_mag_pruned = (magnitudes_after[:13] < 0.01).sum().item()
    large_mag_pruned = (magnitudes_after[-13:] < 0.01).sum().item()

    print(f"  Small magnitude channels pruned: {small_mag_pruned}/13")
    print(f"  Large magnitude channels pruned: {large_mag_pruned}/13")

    # L1 baseline küçük magnitude'ları budamalı
    assert small_mag_pruned >= 8, \
        f"❌ L1 baseline not working! Only {small_mag_pruned}/13 small channels pruned"

    print(f"  ✅ L1 Baseline works correctly!")

    return True


def test_4_jit_export_methodology():
    """
    TEST 4: JIT export metodolojisi

    UPSCALE Referans: README.md Quick Start
    - MaskingManager → soft pruning
    - PruningManager → hard pruning + MRAP reordering
    - torch.jit.script → JIT compilation
    """
    print("\n" + "="*80)
    print("TEST 4: JIT EXPORT METHODOLOGY")
    print("="*80)

    config = BenchmarkConfig()
    config.DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    config.VERBOSE = False

    # Basit model
    print("\n→ Creating test model...")
    model = create_resnet50_for_cifar100(pretrained=False, num_classes=100)
    model = model.to(config.DEVICE)

    # Dummy importance scores
    print("\n→ Generating dummy importance scores...")
    importance_scores = {}
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            scores = torch.rand(module.out_channels, device=config.DEVICE)
            importance_scores[name] = scores

    # Our method pruning
    print("\n→ Applying our_method_prune...")
    pruned_model = our_method_prune(
        model=model,
        importance_scores=importance_scores,
        pruning_ratio=0.2,
        device=config.DEVICE
    )

    # Export with JIT
    print("\n→ Exporting with PruningManager + JIT...")
    dummy_input = torch.rand((1, 3, 32, 32), device=config.DEVICE)

    export_manager = UnifiedExportManager(config)
    exported_model, export_stats = export_manager.export_with_jit(
        model=pruned_model,
        dummy_input=dummy_input
    )

    # Doğrulamalar
    print("\n→ Validations:")

    # 1. JIT model olmalı
    assert isinstance(exported_model, torch.jit.ScriptModule), \
        f"❌ Not a JIT model! Type: {type(exported_model)}"
    print(f"  ✅ JIT compilation successful")

    # 2. Inference çalışmalı
    with torch.no_grad():
        output = exported_model(dummy_input)

    assert output.shape == (1, 100), f"❌ Wrong output shape: {output.shape}"
    print(f"  ✅ Inference works: output shape {output.shape}")

    # 3. Export stats olmalı
    assert 'jit_enabled' in export_stats, "❌ Missing jit_enabled stat"
    assert export_stats['jit_enabled'] == True, "❌ JIT not enabled"
    print(f"  ✅ Export stats valid: {list(export_stats.keys())}")

    return True


def test_5_latency_measurement_methodology():
    """
    TEST 5: Latency measurement metodolojisi

    UPSCALE Referans: paper/utils.py measure_latency
    - Warmup runs
    - Multiple measurement runs
    - JIT compilation
    """
    print("\n" + "="*80)
    print("TEST 5: LATENCY MEASUREMENT METHODOLOGY")
    print("="*80)

    config = BenchmarkConfig()
    config.DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Basit model
    print("\n→ Creating test model...")
    model = nn.Sequential(
        nn.Conv2d(3, 64, 3, padding=1),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(64 * 32 * 32, 100)
    ).to(config.DEVICE)

    dummy_input = torch.rand((1, 3, 32, 32), device=config.DEVICE)

    # Latency ölçümü
    print("\n→ Measuring latency (JIT mode)...")
    metrics = measure_latency(
        model=model,
        dummy_input=dummy_input,
        num_runs=100,
        warmup_runs=10,
        device=config.DEVICE,
        use_jit=True
    )

    # Doğrulamalar
    print("\n→ Validations:")

    required_keys = ['mean_latency_ms', 'std_latency_ms', 'min_latency_ms',
                     'max_latency_ms', 'median_latency_ms']

    for key in required_keys:
        assert key in metrics, f"❌ Missing metric: {key}"
        assert metrics[key] > 0, f"❌ Invalid {key}: {metrics[key]}"

    print(f"  ✅ All metrics present")
    print(f"  ✅ Mean latency: {metrics['mean_latency_ms']:.2f} ms")
    print(f"  ✅ Std latency: {metrics['std_latency_ms']:.2f} ms")

    return True


def test_6_end_to_end_workflow():
    """
    TEST 6: End-to-end workflow

    Tam workflow: Train → Score → Prune → Export → Measure
    """
    print("\n" + "="*80)
    print("TEST 6: END-TO-END WORKFLOW")
    print("="*80)

    config = BenchmarkConfig()
    config.DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    config.VERBOSE = False

    # Model
    print("\n→ Step 1: Create model")
    model = create_resnet50_for_cifar100(pretrained=False, num_classes=100)
    model = model.to(config.DEVICE)
    print(f"  ✅ Model created")

    # Importance scores
    print("\n→ Step 2: Generate importance scores")
    importance_scores = {}
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            scores = torch.rand(module.out_channels, device=config.DEVICE)
            importance_scores[name] = scores
    print(f"  ✅ Scores for {len(importance_scores)} layers")

    # Prune
    print("\n→ Step 3: Apply pruning")
    pruned_model = our_method_prune(
        model=model,
        importance_scores=importance_scores,
        pruning_ratio=0.2,
        device=config.DEVICE
    )
    print(f"  ✅ Pruning complete")

    # Export
    print("\n→ Step 4: Export with JIT")
    dummy_input = torch.rand((1, 3, 32, 32), device=config.DEVICE)
    export_manager = UnifiedExportManager(config)
    exported_model, export_stats = export_manager.export_with_jit(
        model=pruned_model,
        dummy_input=dummy_input
    )
    print(f"  ✅ Export complete: {export_stats['original_channels']} → {export_stats['exported_channels']} channels")

    # Measure
    print("\n→ Step 5: Measure latency")
    metrics = measure_latency(
        model=exported_model,
        dummy_input=dummy_input,
        num_runs=50,
        warmup_runs=5,
        device=config.DEVICE,
        use_jit=False  # Already JIT compiled
    )
    print(f"  ✅ Latency: {metrics['mean_latency_ms']:.2f} ms")

    print(f"\n  ✅ END-TO-END WORKFLOW VALIDATED!")

    return True


def main():
    """Run all system validation tests."""
    print("\n" + "="*80)
    print("SISTEM DOĞRULAMA: UPSCALE METODOLOJISI COMPLIANCE")
    print("="*80)
    print("\nTest Coverage:")
    print("  1. PrecomputedImportance mekanizması")
    print("  2. Importance-based pruning (KRITIK)")
    print("  3. L1 Baseline importance mechanism")
    print("  4. JIT export metodolojisi")
    print("  5. Latency measurement metodolojisi")
    print("  6. End-to-end workflow")
    print("="*80)

    tests = [
        ("PrecomputedImportance Mechanism", test_1_precomputed_importance_mechanism),
        ("Importance-Based Pruning (CRITICAL)", test_2_importance_based_pruning),
        ("L1 Baseline Mechanism", test_3_l1_baseline_comparison),
        ("JIT Export Methodology", test_4_jit_export_methodology),
        ("Latency Measurement", test_5_latency_measurement_methodology),
        ("End-to-End Workflow", test_6_end_to_end_workflow),
    ]

    results = []

    for test_name, test_func in tests:
        try:
            success = test_func()
            results.append((test_name, True, None))
        except Exception as e:
            results.append((test_name, False, str(e)))
            print(f"\n{'='*80}")
            print(f"❌ {test_name}: FAILED")
            print(f"Error: {e}")
            print('='*80)
            import traceback
            traceback.print_exc()

    # Final report
    print("\n" + "="*80)
    print("SISTEM DOĞRULAMA RAPORU")
    print("="*80)

    passed = sum(1 for _, success, _ in results if success)
    total = len(results)

    for test_name, success, error in results:
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"  {status}: {test_name}")
        if error:
            print(f"         {error[:100]}...")

    print(f"\n{'='*80}")
    print(f"Results: {passed}/{total} tests passing")
    print('='*80)

    if passed == total:
        print("\n🎉 TÜM TESTLER GEÇTİ!")
        print("   ✓ PrecomputedImportance doğru çalışıyor")
        print("   ✓ Importance skorlarına göre budama yapılıyor")
        print("   ✓ UPSCALE metodolojisine tam uyum")
        print("   ✓ Sistem bilimsel karşılaştırmaya hazır")
    else:
        print(f"\n❌ {total - passed} test başarısız")
        print("   Sorunları düzelt ve tekrar çalıştır")

    return passed == total


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
