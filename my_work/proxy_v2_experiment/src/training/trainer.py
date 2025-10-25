"""
UPSCALE-Aware Training Pipeline
================================

This module implements the UPSCALEAwareTrainer class that orchestrates
the training process with integrated proxy loss optimization for
UPSCALE-aware pruning.

The trainer combines:
1. Standard task loss (e.g., CrossEntropy for classification)
2. Proxy losses (Channel Intersection Entropy and Contiguity Score)
3. Learnable channel scaling (gamma) optimization
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Any, List
from torch.utils.data import DataLoader
from torch.optim import Optimizer
import sys
import os

# Add path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from losses.proxy_losses import ProxyLossCalculator, ProxyLossConfig
from models.scalable_layers import _ScalableModule, ScalableConv2d
from models.graph_analyzer import ConsumerAnalyzer
from models.learnable_mask import LearnableMask


class UPSCALEAwareTrainer:
    """
    Trainer class for UPSCALE-aware pruning optimization.

    This trainer orchestrates the training process by:
    1. Computing task-specific losses
    2. Calculating proxy losses based on gamma values
    3. Combining losses with appropriate weighting
    4. Optimizing both network weights and gamma parameters

    Args:
        model: PyTorch model with ScalableConv2d/ScalableLinear layers
        optimizer: PyTorch optimizer for parameter updates
        train_loader: DataLoader for training data
        val_loader: Optional DataLoader for validation data
        config: ProxyLossConfig for proxy loss settings
    """

    def __init__(self,
                 model: nn.Module,
                 optimizer: Optimizer,
                 train_loader: DataLoader,
                 val_loader: Optional[DataLoader] = None,
                 config: Optional[ProxyLossConfig] = None,
                 task_criterion: Optional[nn.Module] = None,
                 lambda_sparsity: float = 0.01,
                 lambda_proxy: float = 0.1,
                 lambda_gamma_sparsity: Optional[float] = None,
                 lambda_mask_sparsity: Optional[float] = None,
                 log_gradient_norms: bool = False,
                 device: Optional[torch.device] = None):
        """
        Initialize the UPSCALE-aware trainer.

        Args:
            model: Model to train (should contain scalable layers)
            optimizer: Optimizer for parameter updates
            train_loader: Training data loader
            val_loader: Optional validation data loader
            config: ProxyLossConfig configuration object
            task_criterion: Loss function for the main task (default: CrossEntropyLoss)
            lambda_sparsity: Weight for sparsity regularization (DEPRECATED: use lambda_gamma_sparsity/lambda_mask_sparsity)
            lambda_proxy: Weight for proxy losses
            lambda_gamma_sparsity: Weight for gamma sparsity regularization (if None, uses lambda_sparsity)
            lambda_mask_sparsity: Weight for mask sparsity regularization (if None, uses lambda_sparsity)
            log_gradient_norms: If True, log gradient norms for gamma and mask parameters
            device: Device to run training on (default: auto-detect)
        """
        self.model = model
        self.optimizer = optimizer
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config or ProxyLossConfig()
        self.task_criterion = task_criterion or nn.CrossEntropyLoss()

        # Separate lambda parameters for gamma and mask sparsity (Phase 4.5.4)
        self.lambda_gamma_sparsity = lambda_gamma_sparsity if lambda_gamma_sparsity is not None else lambda_sparsity
        self.lambda_mask_sparsity = lambda_mask_sparsity if lambda_mask_sparsity is not None else lambda_sparsity
        self.lambda_proxy = lambda_proxy

        # Gradient monitoring (Phase 4.5.4)
        self.log_gradient_norms = log_gradient_norms
        self.gradient_norms_history = []

        # Auto-detect device if not provided
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device

        # Move model to device
        self.model = self.model.to(self.device)

        # Initialize proxy loss calculator
        self.proxy_calculator = ProxyLossCalculator(self.config)

        # Initialize graph analyzer and analyze model connections
        self.graph_analyzer = ConsumerAnalyzer()
        self.layer_connections = self.graph_analyzer.analyze(self.model)

        # Store channel connections for each scalable layer
        self.channel_connections_cache = {}
        self._cache_channel_connections()

        # Phase 4.5.6: Cache input channel connections for LearnableMask proxy cost
        # For INPUT pruning, need producer's connections (not layer's own connections)
        self.input_channel_connections_cache = {}
        self._cache_input_channel_connections()

        # Initialize metrics storage
        self.current_metrics = {}

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """
        Train for one epoch.

        Args:
            epoch: Current epoch number

        Returns:
            Dictionary containing training metrics
        """
        self.model.train()

        # Initialize metrics accumulators
        total_loss_sum = 0.0
        task_loss_sum = 0.0
        proxy_loss_sum = 0.0
        sparsity_loss_sum = 0.0
        correct_predictions = 0
        total_predictions = 0
        num_batches = 0

        # Training loop
        for batch_idx, (data, target) in enumerate(self.train_loader):
            # Move data to device
            data = data.to(self.device)
            target = target.to(self.device)

            # Zero gradients
            self.optimizer.zero_grad()

            # Forward pass
            output = self.model(data)

            # Calculate task loss (e.g., CrossEntropy for classification)
            task_loss = self.task_criterion(output, target)

            # Calculate accuracy
            predictions = output.argmax(dim=1)
            correct_predictions += (predictions == target).sum().item()
            total_predictions += target.size(0)

            # Extract gamma values from all scalable layers
            gamma_dict = self._extract_gamma_values()

            # Calculate proxy losses using real connection information
            proxy_loss = torch.tensor(0.0, device=self.device)
            if gamma_dict:
                # Calculate proxy loss for each layer with its actual connections
                layer_proxy_losses = []

                for layer_name, gamma in gamma_dict.items():
                    if layer_name in self.channel_connections_cache:
                        consumer_connections = self.channel_connections_cache[layer_name]
                        if consumer_connections.numel() > 0:
                            # Move connections to device
                            consumer_connections = consumer_connections.to(self.device)

                            # Calculate proxy loss for this layer
                            layer_proxy = self.proxy_calculator.compute(
                                gamma,
                                consumer_connections,
                                return_components=False
                            )
                            layer_proxy_losses.append(layer_proxy)

                # Average proxy losses across layers
                if layer_proxy_losses:
                    proxy_loss = torch.stack(layer_proxy_losses).mean()

            # Calculate sparsity losses (separate for gamma and mask)
            sparsity_losses = self._calculate_sparsity_loss(gamma_dict)
            sparsity_loss = sparsity_losses['combined']

            # Combine all losses according to the formula:
            # L_total = L_task + (λ_gamma * L_gamma + λ_mask * L_mask) + λ_proxy * L_proxy
            total_loss = (
                task_loss +
                sparsity_loss +  # Already weighted by lambdas in _calculate_sparsity_loss
                self.lambda_proxy * proxy_loss
            )

            # Backward pass
            total_loss.backward()

            # Log gradient norms if requested (Phase 4.5.4)
            if self.log_gradient_norms and batch_idx % 50 == 0:  # Log every 50 batches
                gamma_grad_norms = self._compute_gamma_gradient_norms()
                mask_grad_norms = self._compute_mask_gradient_norms()
                self.gradient_norms_history.append({
                    'epoch': epoch,
                    'batch': batch_idx,
                    'gamma_grad_norm': gamma_grad_norms,
                    'mask_grad_norm': mask_grad_norms
                })

            # Optimizer step
            self.optimizer.step()

            # Accumulate metrics
            total_loss_sum += total_loss.item()
            task_loss_sum += task_loss.item()
            proxy_loss_sum += proxy_loss.item()
            sparsity_loss_sum += sparsity_loss.item()
            num_batches += 1

        # Calculate average metrics
        accuracy = correct_predictions / total_predictions if total_predictions > 0 else 0.0

        avg_metrics = {
            'loss': total_loss_sum / num_batches,
            'task_loss': task_loss_sum / num_batches,
            'proxy_loss': proxy_loss_sum / num_batches,
            'sparsity_loss': sparsity_loss_sum / num_batches,
            'accuracy': accuracy,
            'epoch': epoch
        }

        self.current_metrics = avg_metrics
        return avg_metrics

    def validate_epoch(self) -> Dict[str, float]:
        """
        Run validation on the validation set.

        Returns:
            Dictionary containing validation metrics including accuracy
        """
        if self.val_loader is None:
            return {}

        self.model.eval()

        # Initialize metrics accumulators
        total_loss_sum = 0.0
        task_loss_sum = 0.0
        proxy_loss_sum = 0.0
        sparsity_loss_sum = 0.0
        correct_predictions = 0
        total_predictions = 0
        num_batches = 0

        with torch.no_grad():
            for batch_idx, (data, target) in enumerate(self.val_loader):
                # Move data to device
                data = data.to(self.device)
                target = target.to(self.device)

                # Forward pass
                output = self.model(data)

                # Calculate task loss
                task_loss = self.task_criterion(output, target)

                # Extract gamma values
                gamma_dict = self._extract_gamma_values()

                # Calculate proxy losses using real connections
                proxy_loss = torch.tensor(0.0, device=self.device)
                if gamma_dict:
                    layer_proxy_losses = []

                    for layer_name, gamma in gamma_dict.items():
                        if layer_name in self.channel_connections_cache:
                            consumer_connections = self.channel_connections_cache[layer_name]
                            if consumer_connections.numel() > 0:
                                consumer_connections = consumer_connections.to(self.device)

                                layer_proxy = self.proxy_calculator.compute(
                                    gamma,
                                    consumer_connections,
                                    return_components=False
                                )
                                layer_proxy_losses.append(layer_proxy)

                    if layer_proxy_losses:
                        proxy_loss = torch.stack(layer_proxy_losses).mean()

                # Calculate sparsity loss
                sparsity_losses = self._calculate_sparsity_loss(gamma_dict)
                sparsity_loss = sparsity_losses['combined']

                # Total loss (for monitoring, not for optimization)
                total_loss = (
                    task_loss +
                    sparsity_loss +  # already has lambdas applied
                    self.lambda_proxy * proxy_loss
                )

                # Calculate accuracy
                predictions = output.argmax(dim=1)
                correct_predictions += (predictions == target).sum().item()
                total_predictions += target.size(0)

                # Accumulate metrics
                total_loss_sum += total_loss.item()
                task_loss_sum += task_loss.item()
                proxy_loss_sum += proxy_loss.item()
                sparsity_loss_sum += sparsity_loss.item()
                num_batches += 1

        # Calculate average metrics
        accuracy = correct_predictions / total_predictions if total_predictions > 0 else 0.0

        val_metrics = {
            'val_loss': total_loss_sum / num_batches if num_batches > 0 else 0.0,
            'val_task_loss': task_loss_sum / num_batches if num_batches > 0 else 0.0,
            'val_proxy_loss': proxy_loss_sum / num_batches if num_batches > 0 else 0.0,
            'val_sparsity_loss': sparsity_loss_sum / num_batches if num_batches > 0 else 0.0,
            'val_accuracy': accuracy
        }

        return val_metrics

    def _cache_channel_connections(self):
        """
        Cache channel connection matrices for all scalable layers.

        This pre-computes and stores the consumer connection patterns
        for each scalable layer to avoid recomputing during training.
        """
        for name, module in self.model.named_modules():
            if isinstance(module, _ScalableModule):
                # Get channel connections for this layer
                connections = self.graph_analyzer.get_channel_connections(self.model, name)
                if connections.numel() > 0:
                    self.channel_connections_cache[name] = connections

    def _cache_input_channel_connections(self):
        """
        Cache input channel connection matrices for layers with LearnableMask.

        Phase 4.5.6: For INPUT channel pruning, we need the producer's connection
        matrix (not the layer's own connections). This is because when a layer prunes
        an input channel, it affects the producer's output channel reordering cost.

        Example:
            If layer1.0.conv2 has input_mask and is fed by layer1.0.conv1,
            we store conv1's connection matrix (not conv2's) for conv2's proxy cost.
        """
        from models.scalable_layers import ScalableConv2d

        for name, module in self.model.named_modules():
            # Only cache for layers with input masks
            if isinstance(module, ScalableConv2d) and module.input_mask is not None:
                # Get producer's connection matrix for this layer
                connections = self.graph_analyzer.get_input_channel_connections(
                    self.model,
                    name,
                    self.channel_connections_cache
                )
                if connections.numel() > 0:
                    self.input_channel_connections_cache[name] = connections

    def _extract_gamma_values(self) -> Dict[str, torch.Tensor]:
        """
        Extract gamma values from all scalable layers in the model.

        Returns:
            Dictionary mapping layer names to gamma tensors
        """
        gamma_dict = {}

        for name, module in self.model.named_modules():
            if isinstance(module, _ScalableModule):
                # Get gamma values directly (they're already parameters)
                gamma_dict[name] = module.gamma

        return gamma_dict

    def _extract_mask_logits(self) -> Dict[str, torch.Tensor]:
        """
        Extract mask logits from all learnable masks in the model.

        This method collects the logits parameter from each LearnableMask module
        attached to ScalableConv2d/ScalableLinear layers.

        Returns:
            Dictionary mapping layer names to mask logit tensors
        """
        mask_logits_dict = {}

        for name, module in self.model.named_modules():
            if isinstance(module, _ScalableModule):
                # Check if this layer has an input_mask
                if hasattr(module, 'input_mask') and module.input_mask is not None:
                    # Extract logits from the LearnableMask module
                    mask_logits_dict[name] = module.input_mask.logits

        return mask_logits_dict

    def _compute_gamma_gradient_norms(self) -> float:
        """
        Compute L2 norm of gradients for all gamma parameters.

        Phase 4.5.4: Used for gradient monitoring to diagnose sparsity imbalance.

        Returns:
            Mean L2 gradient norm across all gamma parameters
        """
        gamma_grads = []

        for name, module in self.model.named_modules():
            if isinstance(module, _ScalableModule):
                if hasattr(module, 'gamma') and module.gamma.grad is not None:
                    gamma_grads.append(module.gamma.grad.norm().item())

        if not gamma_grads:
            return 0.0

        return sum(gamma_grads) / len(gamma_grads)

    def _compute_mask_gradient_norms(self) -> float:
        """
        Compute L2 norm of gradients for all mask logit parameters.

        Phase 4.5.4: Used for gradient monitoring to diagnose sparsity imbalance.

        Returns:
            Mean L2 gradient norm across all mask logit parameters
        """
        mask_grads = []

        for name, module in self.model.named_modules():
            if isinstance(module, _ScalableModule):
                if hasattr(module, 'input_mask') and module.input_mask is not None:
                    if module.input_mask.logits.grad is not None:
                        mask_grads.append(module.input_mask.logits.grad.norm().item())

        if not mask_grads:
            return 0.0

        return sum(mask_grads) / len(mask_grads)

    def _calculate_gamma_sparsity_loss(self, gamma_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Calculate NORMALIZED L1 sparsity loss for gamma values.

        Phase 4.5.4: Separated from combined sparsity loss to allow independent
        lambda control for gamma and mask parameters.

        Args:
            gamma_dict: Dictionary of gamma tensors from scalable layers

        Returns:
            Normalized gamma sparsity loss (mean L1 norm)
        """
        if not gamma_dict:
            return torch.tensor(0.0, device=self.device)

        all_gammas = torch.cat([gamma.flatten() for gamma in gamma_dict.values()])
        gamma_sparsity_loss = torch.mean(torch.abs(all_gammas))

        return gamma_sparsity_loss

    def _calculate_mask_sparsity_loss(self) -> torch.Tensor:
        """
        Calculate direct logit regularization loss for mask parameters.

        Phase 4.5.5: Changed from sigmoid-based L1 to direct logit regularization
        to overcome gradient saturation barrier.

        Previous approach (Phase 4.5.4):
            L = mean(|sigmoid(logits)|)
            Problem: sigmoid gradient vanishes as logits → -∞ (needed for high sparsity)

        New approach (Phase 4.5.5):
            L = mean(ReLU(logits))
            Advantages:
            - Constant gradient (+1) for all positive logits (no saturation)
            - Direct pressure to push logits negative
            - No gradient vanishing for high sparsity

        Mathematical justification:
            d/d(logit) ReLU(logit) = 1  (for logit > 0)
                                   = 0  (for logit < 0, already pruned)

            vs. sigmoid gradient:
            d/d(logit) sigmoid(logit) = sigmoid(logit) * (1 - sigmoid(logit))
            For 80% pruning (logit=-1.4): gradient = 0.16 (weak)
            For 95% pruning (logit=-2.94): gradient = 0.05 (very weak)

        Returns:
            Direct logit regularization loss (mean ReLU of logits)
        """
        mask_logits_dict = self._extract_mask_logits()

        if not mask_logits_dict:
            return torch.tensor(0.0, device=self.device)

        all_mask_logits = torch.cat([logits.flatten() for logits in mask_logits_dict.values()])

        # Direct logit regularization: penalize positive logits (keeping channels)
        # ReLU ensures we only penalize logits > 0
        mask_sparsity_loss = torch.mean(F.relu(all_mask_logits))

        return mask_sparsity_loss

    def _calculate_sparsity_loss(self, gamma_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Calculate BOTH gamma and mask sparsity losses separately.

        Phase 4.5.4: Returns dictionary with separate losses to allow independent lambda control.

        Args:
            gamma_dict: Dictionary of gamma tensors from scalable layers

        Returns:
            Dictionary with 'gamma', 'mask', and 'combined' sparsity losses
        """
        gamma_loss = self._calculate_gamma_sparsity_loss(gamma_dict)
        mask_loss = self._calculate_mask_sparsity_loss()

        # Combined loss using separate lambdas
        combined_loss = (
            self.lambda_gamma_sparsity * gamma_loss +
            self.lambda_mask_sparsity * mask_loss
        )

        return {
            'gamma': gamma_loss,
            'mask': mask_loss,
            'combined': combined_loss
        }

    def compute_proxy_losses(self) -> Dict[str, torch.Tensor]:
        """
        Compute proxy losses based on current gamma values using REAL connections.

        This method calculates proxy losses for each scalable layer using its actual
        consumer connection patterns (cached during initialization), then averages
        the results across all layers.

        Returns:
            Dictionary with 'entropy', 'contiguity', and 'total' proxy loss components
        """
        gamma_dict = self._extract_gamma_values()

        if not gamma_dict:
            return {
                'entropy': torch.tensor(0.0, device=self.device),
                'contiguity': torch.tensor(0.0, device=self.device),
                'total': torch.tensor(0.0, device=self.device)
            }

        # Accumulate losses across all layers
        total_entropy = torch.tensor(0.0, device=self.device)
        total_contiguity = torch.tensor(0.0, device=self.device)
        num_layers = 0

        # Calculate proxy losses for each layer with its REAL connections
        for layer_name, gamma in gamma_dict.items():
            if layer_name in self.channel_connections_cache:
                connections = self.channel_connections_cache[layer_name]

                # Skip if no connections exist
                if connections.numel() == 0:
                    continue

                # Move connections to device
                connections = connections.to(self.device)

                # Compute proxy loss for this layer
                layer_losses = self.proxy_calculator.compute(
                    gamma,
                    connections,
                    return_components=True
                )

                total_entropy += layer_losses['entropy']
                total_contiguity += layer_losses['contiguity']
                num_layers += 1

        # Average across layers
        if num_layers > 0:
            avg_entropy = total_entropy / num_layers
            avg_contiguity = total_contiguity / num_layers
        else:
            avg_entropy = torch.tensor(0.0, device=self.device)
            avg_contiguity = torch.tensor(0.0, device=self.device)

        return {
            'entropy': avg_entropy,
            'contiguity': avg_contiguity,
            'total': avg_entropy + avg_contiguity
        }

    def inject_learnable_masks(self,
                               sample_input: torch.Tensor,
                               temperature: float = 0.5,
                               verbose: bool = False):
        """
        Inject learnable input channel masks into compatible layers (Phase 4).

        This method identifies which layers can have their input channels pruned
        (using UPSCALE's architectural compliance logic) and automatically
        creates and attaches LearnableMask instances to those layers.

        CRITICAL: Call this BEFORE creating optimizer, or recreate optimizer
        after injection to ensure mask logits are included in parameter updates.

        Args:
            sample_input: Sample input tensor for model tracing (e.g., torch.randn(1, 3, 224, 224))
            temperature: Temperature for Binary Concrete distribution (default: 0.5)
            verbose: If True, print mask injection details

        Example:
            >>> trainer = UPSCALEAwareTrainer(model, optimizer, train_loader)
            >>> sample = torch.randn(1, 3, 224, 224)
            >>> trainer.inject_learnable_masks(sample, temperature=0.5, verbose=True)
            Injected learnable mask into layer: layer1.0.conv2 (64 channels)
            Injected learnable mask into layer: layer2.0.conv1 (128 channels)
            ...
        """
        # Move sample input to same device as model
        sample_input = sample_input.to(self.device)

        # Use ConsumerAnalyzer to detect architecturally-compliant layers
        prunable_layers = self.graph_analyzer.get_prunable_input_layers(
            self.model,
            sample_input,
            verbose=verbose
        )

        if verbose:
            print(f"\nInjecting learnable masks into {len(prunable_layers)} layers:")

        # Inject mask into each compatible layer
        num_injected = 0
        for layer_name in prunable_layers:
            # Handle wrapped layers (e.g., 'conv2.conv' -> inject into 'conv2')
            # UPSCALE traces the internal nn.Conv2d/nn.Linear, but we need to inject
            # into the parent ScalableConv2d/ScalableLinear wrapper
            parent_layer_name = layer_name
            if layer_name.endswith('.conv') or layer_name.endswith('.linear'):
                parent_layer_name = '.'.join(layer_name.split('.')[:-1])

            # Navigate to the layer
            layer = self.model
            for attr in parent_layer_name.split('.'):
                if attr:  # Skip empty strings
                    layer = getattr(layer, attr)

            # Only inject into ScalableConv2d layers
            if isinstance(layer, ScalableConv2d):
                # Check if mask already exists
                if layer.input_mask is None:
                    # Create mask with appropriate number of channels
                    mask = LearnableMask(
                        num_channels=layer.in_channels,
                        temperature=temperature
                    )

                    # Move mask to same device as model
                    mask = mask.to(self.device)

                    # Inject mask
                    layer.input_mask = mask
                    num_injected += 1

                    if verbose:
                        print(f"  ✓ {parent_layer_name}: LearnableMask({layer.in_channels} channels, T={temperature})")

        if verbose:
            print(f"\nTotal masks injected: {num_injected}")

        return num_injected

    def compute_proxy_cost(self) -> Dict[str, torch.Tensor]:
        """
        Compute proxy cost based on current mask probabilities (Phase 4).

        This method calculates the estimated UPSCALE MRAP cost using mask
        probabilities instead of gamma values. It represents the expected
        reordering cost after pruning according to current mask settings.

        Returns:
            Dictionary with 'entropy', 'contiguity', and 'total' proxy cost components

        Note:
            This is separate from compute_proxy_losses() which uses gamma values.
            Phase 4 uses BOTH:
            - compute_proxy_losses() for OUTPUT channel pruning (gamma)
            - compute_proxy_cost() for INPUT channel pruning (mask probabilities)
        """
        # Collect mask probabilities from all layers with masks
        mask_probs_dict = {}

        for name, module in self.model.named_modules():
            if isinstance(module, ScalableConv2d) and module.input_mask is not None:
                # Get mask probabilities (detached for cost estimation)
                probs = module.input_mask.get_mask_probabilities()
                mask_probs_dict[name] = probs

        if not mask_probs_dict:
            # No masks injected yet
            return {
                'entropy': torch.tensor(0.0, device=self.device),
                'contiguity': torch.tensor(0.0, device=self.device),
                'total': torch.tensor(0.0, device=self.device)
            }

        # Accumulate costs across all layers
        total_entropy = torch.tensor(0.0, device=self.device)
        total_contiguity = torch.tensor(0.0, device=self.device)
        num_layers = 0

        # Calculate proxy cost for each layer with mask
        for layer_name, mask_probs in mask_probs_dict.items():
            # Phase 4.5.6 FIX: Use input_channel_connections_cache for INPUT pruning
            # For INPUT pruning, need producer's connections (not layer's own connections)
            if layer_name in self.input_channel_connections_cache:
                connections = self.input_channel_connections_cache[layer_name]

                # Skip if no connections exist
                if connections.numel() == 0:
                    continue

                # Move to device
                connections = connections.to(self.device)
                mask_probs = mask_probs.to(self.device)

                # Phase 5: Dimension validation (replaced debug code with assertion)
                assert mask_probs.size(0) == connections.size(1), \
                    f"Dimension mismatch in compute_proxy_cost() for layer '{layer_name}': " \
                    f"mask_probs.size(0)={mask_probs.size(0)} != connections.size(1)={connections.size(1)}. " \
                    f"This indicates input_channel_connections_cache was not properly populated."

                # Compute proxy cost using mask probabilities
                layer_costs = self.proxy_calculator.compute(
                    mask_probs,  # Use mask probabilities instead of gamma
                    connections,
                    return_components=True
                )

                total_entropy += layer_costs['entropy']
                total_contiguity += layer_costs['contiguity']
                num_layers += 1

        # Average across layers
        if num_layers > 0:
            avg_entropy = total_entropy / num_layers
            avg_contiguity = total_contiguity / num_layers
        else:
            avg_entropy = torch.tensor(0.0, device=self.device)
            avg_contiguity = torch.tensor(0.0, device=self.device)

        return {
            'entropy': avg_entropy,
            'contiguity': avg_contiguity,
            'total': avg_entropy + avg_contiguity
        }