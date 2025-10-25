#!/usr/bin/env python3
"""
Cached Graph Penalty Calculator
================================

Integration of GraphPenaltyCalculator with intelligent caching system
for ~99% performance improvement in training loops.

This module extends the original GraphPenaltyCalculator with
transparent caching support.

Author: UPSCALE-Aware Pruning Research Team
Date: 2025-10-06
"""

import torch
import torch.nn as nn
from typing import Optional, Dict, Union
from graph_penalty_calculator import GraphPenaltyCalculator
from graph_penalty_cache import GraphPenaltyCache, CacheValidator
import time


class CachedGraphPenaltyCalculator(GraphPenaltyCalculator):
    """
    Graph Penalty Calculator with intelligent caching.

    Drop-in replacement for GraphPenaltyCalculator that provides
    transparent caching with ~99% performance improvement.
    """

    def __init__(
        self,
        w_cycle: float = 0.4,
        w_divergence: float = 0.3,
        w_bottleneck: float = 0.3,
        cache_config: Optional[Dict] = None
    ):
        """
        Initialize Cached Graph Penalty Calculator.

        Args:
            w_cycle: Weight for cycle penalty
            w_divergence: Weight for divergence penalty
            w_bottleneck: Weight for bottleneck penalty
            cache_config: Cache configuration dict
        """
        super().__init__(w_cycle, w_divergence, w_bottleneck)

        # Default cache configuration
        if cache_config is None:
            cache_config = {
                'l1_size': 10,
                'l2_size_mb': 100,
                'cache_dir': 'cache/graph_penalty',
                'enable_adaptive': True,
                'validation_frequency': 0.01
            }

        # Initialize cache
        self.cache = GraphPenaltyCache(
            l1_size=cache_config.get('l1_size', 10),
            l2_size_mb=cache_config.get('l2_size_mb', 100),
            cache_dir=cache_config.get('cache_dir', 'cache/graph_penalty'),
            enable_adaptive=cache_config.get('enable_adaptive', True)
        )

        # Initialize validator
        self.validator = CacheValidator()
        self.validation_frequency = cache_config.get('validation_frequency', 0.01)

        # Metrics tracking
        self.call_count = 0
        self.total_compute_time = 0
        self.total_cached_time = 0

    def compute(
        self,
        gamma: torch.Tensor,
        consumer_connections: torch.Tensor,
        return_components: bool = False
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute combined graph penalty with caching.

        Args:
            gamma: Channel importance scores
            consumer_connections: Consumer connection matrix
            return_components: If True, return dict with components

        Returns:
            Combined penalties [num_channels] in [0, 1]
            Or dict if return_components=True
        """
        self.call_count += 1
        start_time = time.time()

        # Use cache for computation
        result = self.cache.get(
            gamma,
            consumer_connections,
            lambda g, c, rc: super(CachedGraphPenaltyCalculator, self).compute(g, c, rc),
            return_components
        )

        # Track timing
        elapsed = time.time() - start_time
        if self.cache.metrics['cache_misses'] == self.call_count:
            self.total_compute_time += elapsed
        else:
            self.total_cached_time += elapsed

        # Validate occasionally
        if self.validation_frequency > 0:
            self.validator.validate_sample(
                self.cache,
                lambda g, c, rc=False: super(CachedGraphPenaltyCalculator, self).compute(g, c, rc),
                gamma,
                consumer_connections,
                self.validation_frequency
            )

        return result

    def on_epoch_start(self, epoch: int):
        """
        Hook for epoch start.

        Args:
            epoch: Current epoch number
        """
        self.cache.metrics['epoch'] = epoch

        # Checkpoint periodically
        if epoch % 10 == 0:
            self.cache.checkpoint()

    def on_batch_end(self, epoch: int, batch: int, gamma: torch.Tensor):
        """
        Hook for batch end.

        Args:
            epoch: Current epoch
            batch: Current batch
            gamma: Current gamma values
        """
        # Always check drift to maintain history
        if self.cache.drift_monitor:
            should_invalidate = self.cache.drift_monitor.should_invalidate(gamma)

            # Check if cache invalidation needed based on update frequency
            if should_invalidate and self.cache.get_update_frequency(epoch, batch):
                self.cache.invalidate_penalties()

    def get_performance_metrics(self) -> Dict:
        """Get comprehensive performance metrics."""
        cache_metrics = self.cache.get_metrics()

        if self.call_count == 0:
            return {'no_calls': True}

        avg_compute = self.total_compute_time / max(1, self.cache.metrics['cache_misses'])
        avg_cached = self.total_cached_time / max(1, self.call_count - self.cache.metrics['cache_misses'])

        speedup = avg_compute / avg_cached if avg_cached > 0 else float('inf')

        return {
            **cache_metrics,
            'total_calls': self.call_count,
            'avg_compute_time_ms': avg_compute * 1000,
            'avg_cached_time_ms': avg_cached * 1000,
            'speedup': speedup,
            'time_saved_seconds': (avg_compute - avg_cached) * self.call_count,
            'validator_stats': self.validator.get_stats()
        }

    def print_performance_report(self):
        """Print comprehensive performance report."""
        metrics = self.get_performance_metrics()

        if 'no_calls' in metrics:
            print("No calls to calculator yet")
            return

        print("\n" + "="*70)
        print("Cached Graph Penalty Calculator Performance Report")
        print("="*70)

        print("\n📊 Cache Performance:")
        print(f"  Overall Hit Rate: {metrics['hit_rate']:.1%}")
        print(f"  L1 Hit Rate: {metrics['l1_hit_rate']:.1%}")
        print(f"  L2 Hit Rate: {metrics['l2_hit_rate']:.1%}")
        print(f"  Total Calls: {metrics['total_calls']}")
        print(f"  Cache Invalidations: {metrics['invalidations']}")

        print("\n⚡ Speed Metrics:")
        print(f"  Average Compute Time: {metrics['avg_compute_time_ms']:.2f}ms")
        print(f"  Average Cached Time: {metrics['avg_cached_time_ms']:.2f}ms")
        print(f"  Speedup: {metrics['speedup']:.1f}x")
        print(f"  Total Time Saved: {metrics['time_saved_seconds']:.2f}s")

        print("\n✅ Validation:")
        val_stats = metrics['validator_stats']
        print(f"  Validations Run: {val_stats['validations']}")
        print(f"  Errors Found: {val_stats['errors']}")
        print(f"  Error Rate: {val_stats['error_rate']:.2%}")

        print("\n" + "="*70)


class TrainingLoopIntegration:
    """
    Example integration with training loop.

    Shows how to use CachedGraphPenaltyCalculator in practice.
    """

    def __init__(self, model, cache_config: Optional[Dict] = None):
        """
        Initialize training loop with cached penalty calculator.

        Args:
            model: Neural network model
            cache_config: Cache configuration
        """
        self.model = model

        # Use cached calculator
        self.penalty_calculator = CachedGraphPenaltyCalculator(
            w_cycle=0.4,
            w_divergence=0.3,
            w_bottleneck=0.3,
            cache_config=cache_config
        )

    def train_epoch(
        self,
        epoch: int,
        data_loader,
        gamma_dict: Dict[str, torch.Tensor],
        connection_dict: Dict[str, torch.Tensor]
    ):
        """
        Train one epoch with cached penalty calculation.

        Args:
            epoch: Current epoch
            data_loader: Training data loader
            gamma_dict: Layer-wise gamma values
            connection_dict: Layer-wise connections
        """
        # Notify calculator of epoch start
        self.penalty_calculator.on_epoch_start(epoch)

        for batch_idx, (data, target) in enumerate(data_loader):
            # Forward pass (would compute task loss here)
            # output = self.model(data)
            # task_loss = criterion(output, target)

            # Compute graph penalties for each layer
            total_penalty = 0
            for layer_name, gamma in gamma_dict.items():
                if layer_name in connection_dict:
                    penalties = self.penalty_calculator.compute(
                        gamma,
                        connection_dict[layer_name]
                    )
                    total_penalty += penalties.mean()

            # Combined loss (would include task loss)
            # total_loss = task_loss + lambda_penalty * total_penalty

            # Backward pass and optimization
            # ...

            # Notify calculator of batch end
            avg_gamma = torch.stack(list(gamma_dict.values())).mean(dim=0)
            self.penalty_calculator.on_batch_end(epoch, batch_idx, avg_gamma)

            # Progress
            if batch_idx % 100 == 0:
                cache_metrics = self.penalty_calculator.cache.get_metrics()
                print(f"Epoch {epoch}, Batch {batch_idx}: "
                      f"Cache hit rate: {cache_metrics.get('hit_rate', 0):.1%}")

    def training_complete(self):
        """Called after training completes."""
        self.penalty_calculator.print_performance_report()
        self.penalty_calculator.cache.checkpoint()  # Final checkpoint


def demonstrate_cached_calculator():
    """
    Demonstration comparing cached vs non-cached performance.
    """
    print("="*70)
    print("Cached vs Non-Cached Performance Comparison")
    print("="*70)

    # Setup
    num_channels = 64
    num_consumers = 3
    num_iterations = 1000

    gamma = torch.rand(num_channels)
    connections = torch.randint(0, 2, (num_consumers, num_channels)).float()

    # Non-cached calculator
    print("\n1. Testing NON-CACHED calculator...")
    non_cached = GraphPenaltyCalculator()

    start_time = time.time()
    for _ in range(num_iterations):
        result = non_cached.compute(gamma, connections)
    non_cached_time = time.time() - start_time

    print(f"   Time for {num_iterations} calls: {non_cached_time:.2f}s")
    print(f"   Average per call: {non_cached_time/num_iterations*1000:.2f}ms")

    # Cached calculator
    print("\n2. Testing CACHED calculator...")
    cached = CachedGraphPenaltyCalculator()

    start_time = time.time()
    for i in range(num_iterations):
        # Simulate some gamma drift
        if i % 100 == 0 and i > 0:
            gamma += torch.randn_like(gamma) * 0.01
            cached.cache.invalidate_penalties()

        result = cached.compute(gamma, connections)
    cached_time = time.time() - start_time

    print(f"   Time for {num_iterations} calls: {cached_time:.2f}s")
    print(f"   Average per call: {cached_time/num_iterations*1000:.2f}ms")

    # Results
    print("\n" + "="*70)
    print("RESULTS:")
    print(f"  Speedup: {non_cached_time/cached_time:.1f}x faster")
    print(f"  Time saved: {non_cached_time - cached_time:.2f}s")
    print(f"  Efficiency gain: {(1 - cached_time/non_cached_time)*100:.1f}%")

    # Cache stats
    cached.print_performance_report()


if __name__ == "__main__":
    demonstrate_cached_calculator()