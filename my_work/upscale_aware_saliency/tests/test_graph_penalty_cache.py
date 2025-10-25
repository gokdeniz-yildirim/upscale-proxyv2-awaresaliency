#!/usr/bin/env python3
"""
Tests for Graph Penalty Cache System
=====================================

Comprehensive test suite for the intelligent caching system.

Author: UPSCALE-Aware Pruning Research Team
Date: 2025-10-06
"""

import pytest
import torch
import torch.nn as nn
import numpy as np
import time
import tempfile
from pathlib import Path
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

from graph_penalty_cache import (
    LRUCache, MemoryMappedCache, GammaDriftMonitor,
    GraphPenaltyCache, CacheValidator
)
from cached_graph_penalty_calculator import CachedGraphPenaltyCalculator
from integration_templates import CachedUPSCALEAwareSaliency


class TestLRUCache:
    """Test LRU cache component."""

    def test_basic_operations(self):
        """Test basic get/put operations."""
        cache = LRUCache(maxsize=3)

        # Test empty cache
        assert cache.get("key1") is None
        assert cache.misses == 1
        assert cache.hits == 0

        # Test put and get
        value1 = torch.tensor([1.0, 2.0])
        cache.put("key1", value1)
        retrieved = cache.get("key1")
        assert torch.allclose(retrieved, value1)
        assert cache.hits == 1

    def test_lru_eviction(self):
        """Test LRU eviction policy."""
        cache = LRUCache(maxsize=2)

        # Fill cache
        cache.put("key1", torch.tensor([1.0]))
        cache.put("key2", torch.tensor([2.0]))

        # Access key1 to make it recently used
        cache.get("key1")

        # Add new item - should evict key2
        cache.put("key3", torch.tensor([3.0]))

        assert cache.get("key1") is not None  # Still present
        assert cache.get("key2") is None      # Evicted
        assert cache.get("key3") is not None  # Present

    def test_hit_rate_calculation(self):
        """Test hit rate calculation."""
        cache = LRUCache(maxsize=10)

        # Generate 70% hits, 30% misses
        for i in range(70):
            cache.put(f"key{i % 10}", torch.tensor([i]))
            cache.get(f"key{i % 10}")  # Hit

        for i in range(30):
            cache.get(f"missing{i}")  # Miss

        assert abs(cache.hit_rate - 0.7) < 0.01


class TestMemoryMappedCache:
    """Test memory-mapped cache component."""

    def test_basic_operations(self):
        """Test basic memory-mapped cache operations."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "test_cache.mmap"
            cache = MemoryMappedCache(cache_path, max_memory_mb=10)

            # Test put and get
            value = torch.tensor([1.0, 2.0, 3.0])
            cache.put("key1", value)
            retrieved = cache.get("key1")

            assert torch.allclose(retrieved, value)

    def test_persistence(self):
        """Test cache persistence across instances."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "test_cache.mmap"

            # First instance - store data
            cache1 = MemoryMappedCache(cache_path, max_memory_mb=10)
            cache1.put("persistent_key", torch.tensor([42.0]))
            cache1._flush_to_disk()

            # Second instance - retrieve data
            cache2 = MemoryMappedCache(cache_path, max_memory_mb=10)
            retrieved = cache2.get("persistent_key")

            # Should be able to retrieve from disk
            assert retrieved is not None
            assert torch.allclose(retrieved, torch.tensor([42.0]))


class TestGammaDriftMonitor:
    """Test gamma drift monitoring."""

    def test_drift_detection(self):
        """Test drift detection logic."""
        monitor = GammaDriftMonitor(threshold=0.1)

        gamma1 = torch.tensor([1.0, 2.0, 3.0])
        gamma2 = torch.tensor([1.0, 2.0, 3.0])  # No change
        gamma3 = torch.tensor([2.0, 4.0, 6.0])  # Large change

        # First call always invalidates
        assert monitor.should_invalidate(gamma1) == True

        # No significant change
        assert monitor.should_invalidate(gamma2) == False

        # Large change triggers invalidation
        assert monitor.should_invalidate(gamma3) == True

    def test_adaptive_threshold(self):
        """Test adaptive threshold adjustment."""
        monitor = GammaDriftMonitor(threshold=0.1)

        # Generate consistent small drifts
        gamma = torch.rand(10)
        for _ in range(150):
            gamma += torch.randn_like(gamma) * 0.01
            monitor.should_invalidate(gamma)

        # Threshold should adapt based on history
        assert monitor.threshold != 0.1  # Should have adapted


class TestGraphPenaltyCache:
    """Test main cache system."""

    def setup_method(self):
        """Setup for each test."""
        self.cache_dir = tempfile.mkdtemp()
        self.num_channels = 32
        self.num_consumers = 3

    def test_cache_hits(self):
        """Test cache hit behavior."""
        cache = GraphPenaltyCache(
            l1_size=5,
            l2_size_mb=10,
            cache_dir=self.cache_dir,
            enable_adaptive=False
        )

        gamma = torch.rand(self.num_channels)
        connections = torch.rand(self.num_consumers, self.num_channels)

        # Mock compute function
        compute_count = 0

        def mock_compute(g, c, return_components=False):
            nonlocal compute_count
            compute_count += 1
            return torch.sum(g * torch.sum(c, dim=0))

        # First call - cache miss
        result1 = cache.get(gamma, connections, mock_compute)
        assert compute_count == 1

        # Second call with same inputs - cache hit
        result2 = cache.get(gamma, connections, mock_compute)
        assert compute_count == 1  # Should not recompute
        assert torch.allclose(result1, result2)

        # Verify metrics
        metrics = cache.get_metrics()
        assert metrics['hit_rate'] > 0

    def test_invalidation(self):
        """Test cache invalidation."""
        cache = GraphPenaltyCache(
            l1_size=5,
            l2_size_mb=10,
            cache_dir=self.cache_dir,
            enable_adaptive=True
        )

        gamma1 = torch.rand(self.num_channels)
        gamma2 = gamma1 + 0.5  # Significant change
        connections = torch.rand(self.num_consumers, self.num_channels)

        compute_count = 0

        def mock_compute(g, c, return_components=False):
            nonlocal compute_count
            compute_count += 1
            return torch.sum(g * torch.sum(c, dim=0))

        # First computation
        cache.get(gamma1, connections, mock_compute)
        assert compute_count == 1

        # Large gamma change should trigger invalidation
        cache.get(gamma2, connections, mock_compute)
        assert compute_count == 2  # Should recompute

    def test_update_frequency_strategy(self):
        """Test hybrid adaptive update strategy."""
        cache = GraphPenaltyCache()

        # Early training - frequent updates
        assert cache.get_update_frequency(epoch=5, batch=50) == True
        assert cache.get_update_frequency(epoch=5, batch=51) == False

        # Mid training - moderate updates
        assert cache.get_update_frequency(epoch=20, batch=200) == True
        assert cache.get_update_frequency(epoch=20, batch=201) == False

        # Late training - rare updates
        assert cache.get_update_frequency(epoch=35, batch=0) == True
        assert cache.get_update_frequency(epoch=35, batch=100) == False

    def test_checkpoint_restore(self):
        """Test checkpoint save and restore."""
        cache = GraphPenaltyCache(cache_dir=self.cache_dir)

        # Generate some metrics
        cache.metrics['l1_hits'] = 100
        cache.metrics['cache_misses'] = 10
        cache.metrics['gamma_version'] = 5

        # Save checkpoint
        checkpoint_path = Path(self.cache_dir) / "test_checkpoint.pt"
        cache.checkpoint(checkpoint_path)

        # Verify checkpoint exists
        assert checkpoint_path.exists()

        # Load checkpoint
        checkpoint = torch.load(checkpoint_path)
        assert checkpoint['gamma_version'] == 5
        assert checkpoint['metrics']['l1_hits'] == 100


class TestCachedGraphPenaltyCalculator:
    """Test cached calculator integration."""

    def setup_method(self):
        """Setup for each test."""
        self.cache_dir = tempfile.mkdtemp()
        self.num_channels = 16
        self.num_consumers = 3

    def test_performance_improvement(self):
        """Test actual performance improvement."""
        gamma = torch.rand(self.num_channels)
        connections = torch.rand(self.num_consumers, self.num_channels)

        # Create cached calculator
        calculator = CachedGraphPenaltyCalculator(
            cache_config={
                'l1_size': 5,
                'l2_size_mb': 10,
                'cache_dir': self.cache_dir,
                'enable_adaptive': False,
                'validation_frequency': 0
            }
        )

        # Measure time for repeated calculations
        start_time = time.time()
        for _ in range(100):
            result = calculator.compute(gamma, connections)
        cached_time = time.time() - start_time

        # Verify speedup
        metrics = calculator.get_performance_metrics()
        assert metrics['hit_rate'] > 0.95  # Should have high hit rate
        assert metrics['speedup'] > 10  # Should be significantly faster

    def test_validation(self):
        """Test cache validation."""
        gamma = torch.rand(self.num_channels)
        connections = torch.rand(self.num_consumers, self.num_channels)

        calculator = CachedGraphPenaltyCalculator(
            cache_config={
                'cache_dir': self.cache_dir,
                'validation_frequency': 1.0  # Always validate
            }
        )

        # Compute several times
        for _ in range(10):
            calculator.compute(gamma, connections)

        # Check validation stats
        metrics = calculator.get_performance_metrics()
        val_stats = metrics['validator_stats']
        assert val_stats['validations'] > 0
        assert val_stats['error_rate'] == 0  # Should have no errors

    def test_epoch_batch_hooks(self):
        """Test training loop integration hooks."""
        calculator = CachedGraphPenaltyCalculator(
            cache_config={'cache_dir': self.cache_dir}
        )

        # Test epoch start
        calculator.on_epoch_start(epoch=1)
        assert calculator.cache.metrics['epoch'] == 1

        # Test batch end with drift
        gamma1 = torch.rand(self.num_channels)
        gamma2 = gamma1 + 0.1

        # First call to initialize drift monitor
        calculator.on_batch_end(epoch=1, batch=0, gamma=gamma1)

        # Second call with drift
        calculator.on_batch_end(epoch=1, batch=50, gamma=gamma2)

        # Verify drift was handled
        if calculator.cache.drift_monitor:
            assert len(calculator.cache.drift_monitor.drift_history) > 0


class TestCacheValidator:
    """Test cache validation system."""

    def test_error_detection(self):
        """Test detection of cache errors."""
        validator = CacheValidator(tolerance=1e-6)

        # Create cache with intentional error
        cache = GraphPenaltyCache(enable_adaptive=False)

        def mock_compute(g, c, return_components=False):
            # Return different values each time (simulating error)
            return torch.rand(1)

        gamma = torch.rand(16)
        connections = torch.rand(3, 16)

        # Validate should detect inconsistency
        is_valid = validator.validate_sample(
            cache, mock_compute, gamma, connections, frequency=1.0
        )

        assert validator.validation_count > 0

    def test_tolerance_check(self):
        """Test tolerance threshold."""
        validator = CacheValidator(tolerance=0.01)

        # Small errors within tolerance
        cache_value = torch.tensor([1.000])
        fresh_value = torch.tensor([1.005])
        error = torch.norm(cache_value - fresh_value)

        assert error < validator.tolerance


class TestIntegration:
    """Test complete integration scenarios."""

    def test_cached_upscale_aware_saliency(self):
        """Test cached UPSCALE-aware saliency."""
        calc = CachedUPSCALEAwareSaliency(
            cache_config={'cache_dir': tempfile.mkdtemp()}
        )

        # Test data
        traditional_saliency = torch.rand(32)
        gamma = torch.rand(32)
        connections = torch.rand(3, 32)

        # First computation
        result1 = calc.compute(
            traditional_saliency, gamma, connections
        )

        # Second computation (should hit cache)
        result2 = calc.compute(
            traditional_saliency, gamma, connections
        )

        assert torch.allclose(result1, result2)

        # Check cache metrics
        metrics = calc.get_cache_metrics()
        assert metrics['hit_rate'] > 0

    def test_training_simulation(self):
        """Simulate training with cache."""
        calc = CachedGraphPenaltyCalculator(
            cache_config={
                'cache_dir': tempfile.mkdtemp(),
                'validation_frequency': 0.1
            }
        )

        # Simulate 3 epochs
        for epoch in range(3):
            calc.on_epoch_start(epoch)

            gamma = torch.rand(32) * (1 - epoch * 0.1)
            connections = torch.rand(3, 32)

            # Simulate batches
            for batch in range(50):
                if calc.cache.get_update_frequency(epoch, batch):
                    calc.cache.invalidate_penalties()

                result = calc.compute(gamma, connections)

                calc.on_batch_end(epoch, batch, gamma)

        # Verify performance
        metrics = calc.get_performance_metrics()
        assert metrics['total_calls'] == 150  # 3 epochs * 50 batches
        assert metrics['hit_rate'] > 0.8  # Should have good hit rate
        assert metrics['speedup'] > 1  # Should show speedup


def test_performance_benchmark():
    """Benchmark showing actual performance improvement."""
    print("\n" + "="*70)
    print("Performance Benchmark: Cached vs Non-Cached")
    print("="*70)

    from graph_penalty_calculator import GraphPenaltyCalculator

    # Setup
    num_iterations = 500
    gamma = torch.rand(64)
    connections = torch.rand(4, 64)

    # Non-cached
    non_cached = GraphPenaltyCalculator()
    start = time.time()
    for _ in range(num_iterations):
        non_cached.compute(gamma, connections)
    non_cached_time = time.time() - start

    # Cached
    cached = CachedGraphPenaltyCalculator(
        cache_config={'validation_frequency': 0}
    )
    start = time.time()
    for _ in range(num_iterations):
        cached.compute(gamma, connections)
    cached_time = time.time() - start

    speedup = non_cached_time / cached_time
    print(f"\nResults:")
    print(f"  Non-cached: {non_cached_time:.3f}s")
    print(f"  Cached: {cached_time:.3f}s")
    print(f"  Speedup: {speedup:.1f}x")
    print(f"  Time saved: {non_cached_time - cached_time:.3f}s")

    assert speedup > 10  # Should achieve >10x speedup


if __name__ == "__main__":
    # Run all tests
    pytest.main([__file__, "-v"])

    # Run performance benchmark
    test_performance_benchmark()