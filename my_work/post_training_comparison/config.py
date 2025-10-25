#!/usr/bin/env python3
"""
Configuration module for post-training pruning comparison experiment.

Author: Claude Code
Date: 2025-10-11
"""

class BenchmarkConfig:
    """Configuration for post-training pruning comparison."""

    # Dataset
    DATASET = 'CIFAR100'
    NUM_CLASSES = 100
    DATA_ROOT = './data'

    # Model
    MODEL_NAME = 'resnet50'
    INPUT_SIZE = (32, 32)
    INPUT_CHANNELS = 3

    # Training (Base Model - 50 epochs)
    EPOCHS = 50
    BATCH_SIZE = 128
    LEARNING_RATE = 0.1
    MOMENTUM = 0.9
    WEIGHT_DECAY = 5e-4

    # LR Scheduler
    LR_SCHEDULE = 'cosine'  # cosine or multistep
    LR_MILESTONES = [30, 40]
    LR_GAMMA = 0.1

    # Importance Scoring (Our Method - 100 epochs)
    IMPORTANCE_EPOCHS = 100
    IMPORTANCE_METHOD = 'upscale_aware'  # ProxyV2 + UPSCALE Saliency
    IMPORTANCE_MAX_BATCHES_PER_EPOCH = None  # None = process all batches (production), int = limit for testing
    IMPORTANCE_LOG_INTERVAL = 10  # Log progress every N epochs

    # Pruning
    PRUNING_RATIO = 0.2  # 20% channels pruned

    # Export
    USE_JIT_TRACE = True
    JIT_OPTIMIZED = True
    UPSCALE_BASELINE_EXPORT = False

    # Hardware
    DEVICE = 'cuda'
    NUM_WORKERS = 4

    # Logging
    VERBOSE = True
    LOG_INTERVAL = 10  # epochs
    CHECKPOINT_DIR = './checkpoints'
    RESULTS_DIR = './results'

    # Comparison
    LATENCY_RUNS = 1000
    LATENCY_WARMUP = 100

    @property
    def PIN_MEMORY(self):
        """
        Automatically set pin_memory based on device.

        pin_memory=True only makes sense with CUDA device.
        For CPU, it causes errors and should be False.
        """
        return self.DEVICE == 'cuda' or 'cuda' in self.DEVICE
