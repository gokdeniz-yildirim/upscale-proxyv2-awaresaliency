# Post-Training Pruning Comparison Experiment

**Fair comparison of UPSCALE-Aware pruning vs. L1 baseline pruning WITHOUT fine-tuning**

---

## 📋 Overview

This experiment compares two post-training channel pruning methods on ResNet50/CIFAR-100:

1. **Our Method**: ProxyV2 + UPSCALE-Aware Saliency (100 epochs importance scoring)
2. **L1 Baseline**: Traditional L1 norm magnitude pruning

**Key Feature**: NO fine-tuning anywhere - clean **Train → Prune → Export** workflow.

Both methods:
- Start from the same trained model (50 epochs)
- Prune 20% of channels
- Export with official UPSCALE methodology + JIT optimization
- Are evaluated on the same metrics (accuracy, latency, model size)

---

## 🎯 Research Question

**Does UPSCALE-Aware importance scoring lead to better post-training pruning compared to L1 baseline?**

We hypothesize that considering channel dependencies and reordering cost during importance scoring yields superior pruned models even without fine-tuning.

---

## 📁 Project Structure

```
post_training_comparison/
├── README.md                       # This file
├── config.py                       # Configuration (epochs, pruning ratio, etc.)
├── utils.py                        # Model/data loading utilities
├── training.py                     # Base model training (50 epochs)
├── importance.py                   # Importance scoring (ProxyV2 + UPSCALE Saliency)
├── pruning.py                      # Pruning methods (our_method + l1_baseline)
├── export.py                       # UPSCALE export + JIT (from verified implementation)
├── comparison.py                   # Metrics collection and comparison
├── run_comparison.py               # Main orchestrator script
├── test_comparison_workflow.py     # TDD test suite (7 tests)
├── quick_validation.py             # Fast validation script
├── checkpoints/                    # Model checkpoints directory
├── logs/                           # Training logs directory
└── results/                        # Comparison results directory
```

---

## 🛠️ Installation

### Requirements

- Python 3.8+
- PyTorch 2.0.1
- torchvision 0.15.2
- CUDA-capable GPU (recommended) or CPU
- ~10GB disk space for CIFAR-100 dataset and checkpoints

### Setup

```bash
# Navigate to experiment directory
cd experiments/post_training_comparison

# Create virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate

# Install dependencies (from root project directory)
cd ../..
pip install -e .

# Return to experiment directory
cd experiments/post_training_comparison
```

### Verify Installation

```bash
python3 -c "import torch, torchvision; print('PyTorch:', torch.__version__)"
python3 -c "from config import BenchmarkConfig; print('✓ All modules available')"
```

---

## 🚀 Usage

### Quick Start

Run the full comparison experiment:

```bash
python3 run_comparison.py
```

This will:
1. Train ResNet50 on CIFAR-100 for 50 epochs (~ 3-4 hours on GPU)
2. Compute importance scores for 100 epochs (~ 6-8 hours on GPU)
3. Prune and export both methods
4. Collect metrics and generate comparison report
5. Save results to `results/comparison_results.json`

### Command-Line Options

```bash
# Skip training if checkpoint exists
python3 run_comparison.py --skip-training

# Skip importance scoring if scores exist
python3 run_comparison.py --skip-importance

# Use CPU instead of GPU
python3 run_comparison.py --device cpu

# Custom pruning ratio (default: 0.2 = 20%)
python3 run_comparison.py --pruning-ratio 0.3

# Reduce epochs for testing
python3 run_comparison.py --epochs 2 --importance-epochs 2
```

### Quick Validation

For rapid testing without long training:

```bash
# Runs all modules with minimal epochs (< 10 minutes on GPU)
python3 quick_validation.py
```

---

## 📊 Workflow Details

### Phase 1: Base Model Training

```
Input: CIFAR-100 dataset
↓
Train ResNet50 (50 epochs)
- Optimizer: SGD (lr=0.1, momentum=0.9, weight_decay=5e-4)
- Scheduler: CosineAnnealingLR
- Data: 45k train, 5k val, 10k test
↓
Output: Trained_Model (checkpoint)
```

**Expected Results**:
- Training Time: ~3-4 hours (GPU), ~20-30 hours (CPU)
- Validation Accuracy: 65-75%
- Checkpoint: `checkpoints/trained_model.pth`

### Branch 1: Our Method

```
Input: Trained_Model
↓
Step 1a: Compute Importance Scores (100 epochs)
- Method: ProxyV2 + UPSCALE-Aware Saliency
- Collects: Gradient and activation statistics
- Considers: Channel dependencies and reordering cost
↓
Step 1b: Prune 20% of Channels
- Strategy: Prune channels with LOWEST importance scores
- Validation: Verify lowest-scored channels were pruned
↓
Step 1c: Export with UPSCALE + JIT
- UPSCALE: Official channel reordering optimization
- JIT: torch.jit.trace for inference speedup
↓
Output: Our_Method_Model
```

### Branch 2: L1 Baseline

```
Input: Trained_Model
↓
Step 2a: Prune 20% of Channels
- Strategy: Prune channels with LOWEST L1 norms
- Validation: Verify lowest L1-norm channels were pruned
↓
Step 2b: Export with UPSCALE + JIT
- Same export pipeline as our method for fairness
↓
Output: L1_Baseline_Model
```

### Phase 4: Comparison

```
Inputs: Our_Method_Model, L1_Baseline_Model
↓
Collect Metrics:
- Accuracy: Top-1 and Top-5 on test set
- Latency: 1000 runs with 100 warmup (mean, median, p95, p99)
- Model Size: Parameters count and disk size
↓
Compare:
- Accuracy delta (%)
- Latency speedup (x)
- Parameter reduction
↓
Output: comparison_results.json
```

---

## 📈 Results Interpretation

### Output Files

After running the experiment, you'll find:

1. **`results/comparison_results.json`**: Complete metrics and comparison
2. **`checkpoints/trained_model.pth`**: Base model checkpoint
3. **`checkpoints/importance_scores.pth`**: Importance scores cache
4. **`checkpoints/our_method_exported.pth`**: Our method final model
5. **`checkpoints/l1_baseline_exported.pth`**: L1 baseline final model

### Metrics Explanation

**Accuracy Metrics**:
- `top1_accuracy`: Primary metric (higher is better)
- `top5_accuracy`: Top-5 accuracy
- `test_loss`: Cross-entropy loss

**Latency Metrics** (milliseconds):
- `mean_latency_ms`: Average inference time
- `median_latency_ms`: Median inference time
- `p95_latency_ms`: 95th percentile (important for SLA)
- `p99_latency_ms`: 99th percentile (tail latency)

**Model Size Metrics**:
- `total_parameters`: Total trainable parameters
- `model_size_mb`: Disk size in megabytes
- `conv_parameters`, `bn_parameters`, `fc_parameters`: Breakdown by layer type

**Comparison Metrics**:
- `accuracy_delta`: Absolute accuracy difference (percentage points)
- `accuracy_delta_pct`: Relative accuracy improvement (%)
- `latency_speedup`: Speedup multiplier (e.g., 1.15x means 15% faster)
- `latency_reduction_pct`: Latency reduction percentage
- `params_reduction`: Absolute parameter reduction
- `params_reduction_pct`: Relative parameter reduction

### Example Output

```
================================================================================
EXPERIMENT COMPLETE
================================================================================

Base Model Performance:
  Test Accuracy: 72.45%

Our Method Performance:
  Test Accuracy: 70.82%
  Mean Latency: 3.45 ms
  Parameters: 18,964,204

L1 Baseline Performance:
  Test Accuracy: 69.15%
  Mean Latency: 3.52 ms
  Parameters: 18,964,204

Relative Improvement:
  Accuracy: +1.67% (+2.42%)
  Latency: 1.020x speedup (+2.03%)
  Parameters: 0 fewer (+0.00%)
```

### Interpreting Results

**Success Criteria**:
- Our method accuracy > L1 baseline accuracy
- Similar or better latency
- Same parameter count (both prune 20%)

**Key Insights**:
1. Accuracy delta shows benefit of UPSCALE-Aware scoring
2. Latency comparison validates UPSCALE export optimization
3. Both methods achieve same compression ratio by design

---

## 🧪 Testing

### Unit Tests (TDD Suite)

Run the comprehensive test suite:

```bash
pytest test_comparison_workflow.py -v
```

**Test Coverage**:
1. `TestTrainedModelCreation`: Validates 50-epoch training
2. `TestOurMethodImportanceScoring`: Validates importance scoring (100 epochs)
3. `TestOurMethodPruningValidation`: Ensures lowest-scored channels are pruned
4. `TestL1BaselinePruning`: Validates L1 baseline pruning
5. `TestUPSCALEExportCompliance`: Verifies UPSCALE export correctness
6. `TestJITTracing`: Validates JIT tracing functionality
7. `TestFinalComparisonMetrics`: Validates metrics collection

**Note**: Full test suite requires ~4-5 hours (50 epochs + 100 epochs scoring).

### Module Tests

Each module has a built-in test:

```bash
python3 utils.py          # Test utilities (< 1 min)
python3 pruning.py        # Test pruning methods (< 1 min)
python3 comparison.py     # Test metrics collection (~ 5 min)
```

---

## ⚙️ Configuration

Edit `config.py` to customize experiment parameters:

### Training Parameters

```python
EPOCHS = 50                # Base model training epochs
BATCH_SIZE = 128          # Batch size
LEARNING_RATE = 0.1       # Initial learning rate
LR_SCHEDULE = 'cosine'    # Learning rate schedule
```

### Importance Scoring

```python
IMPORTANCE_EPOCHS = 100          # Importance scoring epochs
IMPORTANCE_METHOD = 'upscale_aware'  # ProxyV2 + UPSCALE Saliency
```

### Pruning

```python
PRUNING_RATIO = 0.2       # 20% of channels pruned
```

### Hardware

```python
DEVICE = 'cuda'           # 'cuda' or 'cpu'
NUM_WORKERS = 4           # DataLoader workers
PIN_MEMORY = (auto)       # Auto-set based on device
```

### Evaluation

```python
LATENCY_RUNS = 1000       # Number of latency measurements
LATENCY_WARMUP = 100      # Warmup runs before measurement
```

---

## 🐛 Troubleshooting

### CUDA Out of Memory

```bash
# Reduce batch size
python3 run_comparison.py --batch-size 64

# Or use CPU
python3 run_comparison.py --device cpu
```

### Slow Training on CPU

CPU training is ~10x slower than GPU. Options:
1. Use GPU if available
2. Reduce epochs for testing: `--epochs 2 --importance-epochs 2`
3. Use `quick_validation.py` for rapid testing

### Import Errors

```bash
# Ensure you're in the correct directory
pwd  # Should end with post_training_comparison

# Verify modules are importable
python3 -c "from config import BenchmarkConfig; print('OK')"
```

### Pin Memory Errors

If you see "CUDA-capable device(s) is/are busy or unavailable":
- The config automatically sets `PIN_MEMORY=False` for CPU
- If the error persists, check that `DEVICE` is set correctly

### Missing Checkpoints

If tests fail with "Checkpoint not found":
1. Run `python3 run_comparison.py` to generate checkpoints
2. Or use `--skip-training --skip-importance` flags to use existing ones

---

## 📝 Implementation Details

### Key Design Decisions

1. **NO Fine-Tuning**: Clean post-training pruning evaluation
2. **Shared Base Model**: Both methods start from identical checkpoint
3. **Identical Export**: Same UPSCALE + JIT pipeline for fairness
4. **TDD Approach**: Tests written before implementation
5. **Modular Design**: Each phase is an independent, testable module

### UPSCALE Compliance

This experiment uses the verified UPSCALE export implementation from `finetuning_aware_benchmark` (5/5 tests passing):
- ✅ Proper Conv-BN synchronization
- ✅ ResNet shortcut handling
- ✅ JIT tracing support
- ✅ Dependency tracking
- ✅ Channel reordering optimization

### ProxyV2 + UPSCALE-Aware Saliency

**ProxyV2 Component**:
- Collects gradient and activation magnitudes during forward/backward passes
- Runs for 100 epochs to get robust statistics
- Importance = gradient_magnitude * activation_magnitude

**UPSCALE-Aware Saliency Component**:
- Analyzes channel dependencies across network
- Considers weight magnitudes and layer positions
- Higher saliency = more important for UPSCALE optimization

**Combined Score**:
- Geometric mean: sqrt(ProxyV2 * Saliency)
- Normalized to [0, 1] range
- Channels with LOWEST scores are pruned

---

## 🔬 Experimental Validity

### Threat to Validity Mitigations

1. **Random Seed**: Fixed seed (42) for reproducibility
2. **Data Splitting**: Consistent 45k/5k/10k train/val/test split
3. **Shared Initialization**: Both methods use same trained model
4. **Fair Comparison**: Identical export pipeline and evaluation
5. **Multiple Metrics**: Accuracy, latency, and model size
6. **Statistical Robustness**: 1000 latency runs with proper warmup

### Reproducibility

To reproduce results:
1. Use same PyTorch/torchvision versions
2. Fixed random seeds are set in all modules
3. Run on similar hardware (GPU model affects latency)
4. Use default configuration parameters

---

## 📚 References

### UPSCALE Algorithm

```bibtex
@inproceedings{wan2023upscale,
  title={UPSCALE: Unconstrained Channel Pruning},
  author={Alvin Wan and Hanxiang Hao and Kaushik Patnaik and Yueyang Xu and Omer Hadad and David Guera and Zhile Ren and Qi Shan},
  booktitle={ICML},
  year={2023}
}
```

Paper: https://openreview.net/forum?id=25fe54GXLo
GitHub: https://github.com/apple/ml-upscale

### Related Work

- **Magnitude Pruning**: Han et al., "Learning both Weights and Connections for Efficient Neural Networks", NIPS 2015
- **LAMP**: Lee et al., "Layer-Adaptive Sparsity for the Magnitude-based Pruning", ICLR 2021
- **Channel Pruning**: He et al., "Channel Pruning for Accelerating Very Deep Neural Networks", ICCV 2017

---

## 👥 Author

**Claude Code** (Anthropic)
Date: 2025-10-11

---

## 📄 License

This experiment is part of the UPSCALE research project.
See root repository for license details.

---

## 🙏 Acknowledgments

- Apple ML Research for the UPSCALE algorithm
- PyTorch team for the deep learning framework
- CIFAR-100 dataset creators

---

## 📧 Support

For issues or questions:
1. Check this README thoroughly
2. Review `quick_validation.py` for module tests
3. See `test_comparison_workflow.py` for expected behaviors
4. Consult the original UPSCALE documentation in `ml-upscale-0.1.1/`

---

**Happy Experimenting! 🚀**
