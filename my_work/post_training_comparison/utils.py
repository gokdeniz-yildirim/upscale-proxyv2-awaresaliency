#!/usr/bin/env python3
"""
Utility functions for post-training pruning comparison.

Provides model/data loading, CIFAR-100 dataset utilities, and helper functions.

Author: Claude Code
Date: 2025-10-11
"""

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset
from pathlib import Path
from typing import Tuple, Dict, Any, Optional
import numpy as np


def create_resnet50_for_cifar100(pretrained: bool = False, num_classes: int = 100) -> nn.Module:
    """
    Create ResNet50 adapted for CIFAR-100.

    CIFAR-100 has 32x32 images, so we need to adapt the first layer.

    Args:
        pretrained: Whether to use ImageNet pretrained weights
        num_classes: Number of output classes

    Returns:
        ResNet50 model adapted for CIFAR-100
    """
    # Create base ResNet50
    if pretrained:
        model = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
    else:
        model = torchvision.models.resnet50(weights=None)

    # Adapt first layer for 32x32 images (CIFAR-100)
    # Original: Conv2d(3, 64, kernel_size=7, stride=2, padding=3)
    # CIFAR-100: Conv2d(3, 64, kernel_size=3, stride=1, padding=1)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)

    # Remove max pooling (too aggressive for 32x32)
    model.maxpool = nn.Identity()

    # Adapt final FC layer
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, num_classes)

    return model


def get_cifar100_loaders(
    data_root: str = './data',
    batch_size: int = 128,
    num_workers: int = 4,
    pin_memory: bool = True
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Get CIFAR-100 train/val/test dataloaders.

    Standard CIFAR-100 augmentation:
    - Train: RandomCrop(32, padding=4), RandomHorizontalFlip, Normalize
    - Test: Normalize

    Args:
        data_root: Root directory for data
        batch_size: Batch size
        num_workers: Number of data loading workers
        pin_memory: Pin memory for faster GPU transfer

    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    # Normalization stats for CIFAR-100
    mean = [0.5071, 0.4867, 0.4408]
    std = [0.2675, 0.2565, 0.2761]

    # Train transforms
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    # Test transforms
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    # Download and load datasets
    train_dataset = torchvision.datasets.CIFAR100(
        root=data_root,
        train=True,
        download=True,
        transform=train_transform
    )

    test_dataset = torchvision.datasets.CIFAR100(
        root=data_root,
        train=False,
        download=True,
        transform=test_transform
    )

    # Split train into train/val (45k/5k)
    train_size = 45000
    val_size = 5000

    train_subset, val_subset = torch.utils.data.random_split(
        train_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    # Create dataloaders
    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    return train_loader, val_loader, test_loader


def save_model(model: nn.Module, filepath: Path, **kwargs):
    """
    Save model checkpoint with metadata.

    Args:
        model: Model to save
        filepath: Path to save checkpoint
        **kwargs: Additional metadata to save
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        'model_state_dict': model.state_dict(),
        **kwargs
    }

    torch.save(checkpoint, filepath)


def load_model(filepath: Path, device: str = 'cpu') -> nn.Module:
    """
    Load model from checkpoint.

    Args:
        filepath: Path to checkpoint
        device: Device to load model to

    Returns:
        Loaded model
    """
    filepath = Path(filepath)

    if not filepath.exists():
        raise FileNotFoundError(f"Checkpoint not found: {filepath}")

    # Load checkpoint
    checkpoint = torch.load(filepath, map_location=device)

    # Create model architecture (ResNet50 for CIFAR-100)
    model = create_resnet50_for_cifar100(pretrained=False, num_classes=100)

    # Load weights
    model.load_state_dict(checkpoint['model_state_dict'])

    # Move to device
    model = model.to(device)

    return model


def count_parameters(model: nn.Module) -> int:
    """
    Count total trainable parameters in model.

    Args:
        model: PyTorch model

    Returns:
        Number of trainable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_conv_channels(model: nn.Module) -> Dict[str, int]:
    """
    Count output channels for each Conv layer.

    Args:
        model: PyTorch model

    Returns:
        Dictionary mapping layer names to output channel counts
    """
    channels = {}

    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            channels[name] = module.out_channels

    return channels


def get_model_size_mb(model: nn.Module) -> float:
    """
    Calculate model size in megabytes.

    Args:
        model: PyTorch model

    Returns:
        Model size in MB
    """
    # Save to temporary file
    import tempfile
    import os

    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        torch.save(model.state_dict(), tmp.name)
        size_bytes = os.path.getsize(tmp.name)
        os.unlink(tmp.name)

    size_mb = size_bytes / (1024 * 1024)
    return size_mb


def validate_pruning_targets(model: nn.Module, layer_name: str) -> list:
    """
    Get indices of pruned (zeroed) channels for a layer.

    Used by test suite to verify pruning correctness.

    Args:
        model: Pruned model
        layer_name: Name of layer to check

    Returns:
        List of pruned channel indices
    """
    pruned_channels = []

    for name, module in model.named_modules():
        if name == layer_name and isinstance(module, nn.Conv2d):
            # Check each output channel
            for i in range(module.weight.shape[0]):
                if torch.allclose(
                    module.weight[i],
                    torch.zeros_like(module.weight[i]),
                    atol=1e-8
                ):
                    pruned_channels.append(i)

            break

    return pruned_channels


def get_pruning_statistics(model: nn.Module) -> Dict[str, Any]:
    """
    Get detailed pruning statistics for model.

    Args:
        model: Model to analyze

    Returns:
        Dictionary with pruning statistics
    """
    stats = {
        'total_channels': 0,
        'pruned_channels': 0,
        'per_layer': {}
    }

    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            total = module.weight.shape[0]
            pruned = 0

            for i in range(total):
                if torch.allclose(
                    module.weight[i],
                    torch.zeros_like(module.weight[i]),
                    atol=1e-8
                ):
                    pruned += 1

            stats['total_channels'] += total
            stats['pruned_channels'] += pruned
            stats['per_layer'][name] = {
                'total': total,
                'pruned': pruned,
                'ratio': pruned / total if total > 0 else 0
            }

    stats['global_ratio'] = (
        stats['pruned_channels'] / stats['total_channels']
        if stats['total_channels'] > 0 else 0
    )

    return stats


class AverageMeter:
    """Computes and stores the average and current value."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def accuracy(output: torch.Tensor, target: torch.Tensor, topk=(1,)) -> list:
    """
    Computes the accuracy over the k top predictions.

    Args:
        output: Model predictions (batch_size, num_classes)
        target: Ground truth labels (batch_size,)
        topk: Tuple of k values

    Returns:
        List of top-k accuracies
    """
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))

        return res


if __name__ == "__main__":
    print("="*80)
    print("UTILS MODULE TEST")
    print("="*80)

    # Test model creation
    print("\n→ Testing ResNet50 for CIFAR-100 creation...")
    model = create_resnet50_for_cifar100(pretrained=False)
    print(f"  ✓ Model created")
    print(f"  ✓ Parameters: {count_parameters(model):,}")

    # Test data loaders
    print("\n→ Testing CIFAR-100 data loaders...")
    train_loader, val_loader, test_loader = get_cifar100_loaders(
        batch_size=128,
        num_workers=2
    )
    print(f"  ✓ Train batches: {len(train_loader)}")
    print(f"  ✓ Val batches: {len(val_loader)}")
    print(f"  ✓ Test batches: {len(test_loader)}")

    # Test model save/load
    print("\n→ Testing model save/load...")
    save_path = Path('./checkpoints/test_model.pth')
    save_model(model, save_path, epoch=0)
    loaded_model = load_model(save_path)
    print(f"  ✓ Model saved and loaded successfully")

    # Cleanup
    save_path.unlink()
    print(f"  ✓ Test checkpoint removed")

    print("\n" + "="*80)
    print("✅ ALL UTILS TESTS PASSED")
    print("="*80)
