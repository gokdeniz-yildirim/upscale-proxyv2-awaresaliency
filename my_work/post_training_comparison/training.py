#!/usr/bin/env python3
"""
Training module for base model (50 epochs).

Trains ResNet50 on CIFAR-100 with standard hyperparameters.
No pruning or fine-tuning - just clean baseline training.

Author: Claude Code
Date: 2025-10-11
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, MultiStepLR
from pathlib import Path
from typing import Tuple, Dict, Any
import time

from config import BenchmarkConfig
from utils import (
    create_resnet50_for_cifar100,
    get_cifar100_loaders,
    save_model,
    AverageMeter,
    accuracy
)


def train_base_model(config: BenchmarkConfig) -> Tuple[nn.Module, Dict[str, Any]]:
    """
    Train base ResNet50 model on CIFAR-100 for 50 epochs.

    This is the COMMON starting point for both our method and L1 baseline.
    No pruning, no fine-tuning - just clean training.

    Args:
        config: BenchmarkConfig instance

    Returns:
        Tuple of (trained_model, training_history)
    """
    device = torch.device(config.DEVICE)

    print("\n" + "="*80)
    print("BASE MODEL TRAINING (50 EPOCHS)")
    print("="*80)
    print(f"  Model: {config.MODEL_NAME}")
    print(f"  Dataset: {config.DATASET}")
    print(f"  Epochs: {config.EPOCHS}")
    print(f"  Batch size: {config.BATCH_SIZE}")
    print(f"  Learning rate: {config.LEARNING_RATE}")
    print(f"  Device: {config.DEVICE}")
    print("="*80)

    # Create model
    print("\n→ Creating model...")
    model = create_resnet50_for_cifar100(pretrained=False, num_classes=config.NUM_CLASSES)
    model = model.to(device)
    print(f"  ✓ Model created and moved to {device}")

    # Get data loaders
    print("\n→ Loading CIFAR-100 dataset...")
    train_loader, val_loader, test_loader = get_cifar100_loaders(
        data_root=config.DATA_ROOT,
        batch_size=config.BATCH_SIZE,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY
    )
    print(f"  ✓ Train: {len(train_loader)} batches ({len(train_loader.dataset)} samples)")
    print(f"  ✓ Val: {len(val_loader)} batches ({len(val_loader.dataset)} samples)")
    print(f"  ✓ Test: {len(test_loader)} batches ({len(test_loader.dataset)} samples)")

    # Setup optimizer
    optimizer = optim.SGD(
        model.parameters(),
        lr=config.LEARNING_RATE,
        momentum=config.MOMENTUM,
        weight_decay=config.WEIGHT_DECAY
    )

    # Setup LR scheduler
    if config.LR_SCHEDULE == 'cosine':
        scheduler = CosineAnnealingLR(optimizer, T_max=config.EPOCHS)
    else:
        scheduler = MultiStepLR(
            optimizer,
            milestones=config.LR_MILESTONES,
            gamma=config.LR_GAMMA
        )

    # Loss criterion
    criterion = nn.CrossEntropyLoss()

    # Training history
    history = {
        'train_loss': [],
        'train_accuracy': [],
        'val_loss': [],
        'val_accuracy': [],
        'learning_rate': []
    }

    print("\n" + "="*80)
    print("TRAINING START")
    print("="*80)

    best_val_acc = 0.0
    best_epoch = 0

    for epoch in range(1, config.EPOCHS + 1):
        # Train one epoch
        train_loss, train_acc = train_epoch(
            model=model,
            train_loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            config=config
        )

        # Validate
        val_loss, val_acc = validate(
            model=model,
            val_loader=val_loader,
            criterion=criterion,
            device=device
        )

        # Update LR scheduler
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']

        # Update history
        history['train_loss'].append(train_loss)
        history['train_accuracy'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_accuracy'].append(val_acc)
        history['learning_rate'].append(current_lr)

        # Print progress
        if config.VERBOSE and epoch % config.LOG_INTERVAL == 0:
            print(f"\nEpoch {epoch:3d}/{config.EPOCHS}")
            print(f"  Train: Loss={train_loss:.4f}, Acc={train_acc:.2f}%")
            print(f"  Val:   Loss={val_loss:.4f}, Acc={val_acc:.2f}%")
            print(f"  LR: {current_lr:.6f}")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch

            checkpoint_path = Path(config.CHECKPOINT_DIR) / 'trained_model.pth'
            save_model(
                model=model,
                filepath=checkpoint_path,
                epoch=epoch,
                val_accuracy=val_acc,
                optimizer_state_dict=optimizer.state_dict()
            )

            if config.VERBOSE:
                print(f"  ✓ Best model saved (Epoch {epoch}, Val Acc={val_acc:.2f}%)")

    print("\n" + "="*80)
    print("TRAINING COMPLETE")
    print("="*80)
    print(f"  Best validation accuracy: {best_val_acc:.2f}% (Epoch {best_epoch})")
    print(f"  Final validation accuracy: {history['val_accuracy'][-1]:.2f}%")
    print(f"  Model saved: {Path(config.CHECKPOINT_DIR) / 'trained_model.pth'}")
    print("="*80)

    return model, history


def train_epoch(
    model: nn.Module,
    train_loader,
    criterion,
    optimizer,
    device,
    epoch: int,
    config: BenchmarkConfig
) -> Tuple[float, float]:
    """
    Train model for one epoch.

    Args:
        model: Model to train
        train_loader: Training dataloader
        criterion: Loss criterion
        optimizer: Optimizer
        device: Device
        epoch: Current epoch number
        config: Config

    Returns:
        Tuple of (average_loss, average_accuracy)
    """
    model.train()

    losses = AverageMeter()
    top1 = AverageMeter()

    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)

        # Forward pass
        output = model(data)
        loss = criterion(output, target)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Measure accuracy
        acc1 = accuracy(output, target, topk=(1,))[0]

        # Update meters
        losses.update(loss.item(), data.size(0))
        top1.update(acc1.item(), data.size(0))

    return losses.avg, top1.avg


def validate(
    model: nn.Module,
    val_loader,
    criterion,
    device
) -> Tuple[float, float]:
    """
    Validate model.

    Args:
        model: Model to validate
        val_loader: Validation dataloader
        criterion: Loss criterion
        device: Device

    Returns:
        Tuple of (average_loss, average_accuracy)
    """
    model.eval()

    losses = AverageMeter()
    top1 = AverageMeter()

    with torch.no_grad():
        for data, target in val_loader:
            data, target = data.to(device), target.to(device)

            # Forward pass
            output = model(data)
            loss = criterion(output, target)

            # Measure accuracy
            acc1 = accuracy(output, target, topk=(1,))[0]

            # Update meters
            losses.update(loss.item(), data.size(0))
            top1.update(acc1.item(), data.size(0))

    return losses.avg, top1.avg


def evaluate_model(
    model: nn.Module,
    test_loader,
    device: str = 'cuda'
) -> Dict[str, float]:
    """
    Evaluate model on test set.

    Args:
        model: Model to evaluate
        test_loader: Test dataloader
        device: Device

    Returns:
        Dictionary with test metrics
    """
    device = torch.device(device)
    model = model.to(device)
    model.eval()

    criterion = nn.CrossEntropyLoss()
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()

    with torch.no_grad():
        for data, target in test_loader:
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

    return {
        'test_loss': losses.avg,
        'test_accuracy_top1': top1.avg,
        'test_accuracy_top5': top5.avg
    }


if __name__ == "__main__":
    print("="*80)
    print("TRAINING MODULE TEST")
    print("="*80)

    # Create minimal config for testing
    config = BenchmarkConfig()
    config.EPOCHS = 2  # Just 2 epochs for testing
    config.DEVICE = 'cpu'
    config.BATCH_SIZE = 64
    config.NUM_WORKERS = 2
    config.VERBOSE = True
    config.LOG_INTERVAL = 1

    print("\n→ Testing base model training (2 epochs)...")
    model, history = train_base_model(config)

    print("\n→ Validation:")
    print(f"  ✓ Model returned: {type(model)}")
    print(f"  ✓ History keys: {list(history.keys())}")
    print(f"  ✓ Final train accuracy: {history['train_accuracy'][-1]:.2f}%")
    print(f"  ✓ Final val accuracy: {history['val_accuracy'][-1]:.2f}%")

    print("\n" + "="*80)
    print("✅ TRAINING MODULE TEST PASSED")
    print("="*80)
