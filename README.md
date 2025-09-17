# Matryoshka Sparse Autoencoders (MSAE)

A comprehensive implementation of Matryoshka SAEs for interpretability research, featuring advanced training capabilities and detailed monitoring.

## Overview

This implementation provides:
- **Hierarchical Feature Learning**: Multiple nested dictionaries of increasing size
- **Advanced Training Features**: Activation normalization, multiprocess wandb logging
- **Comprehensive Monitoring**: Per-doll statistics, real-time plots, detailed metrics
- **Production Ready**: Model loading/saving, robust error handling, clean code

Based on the paper: *Learning Multi-Level Features with Matryoshka Sparse Autoencoders* by Bussmann et al.

## Quick Start

### Installation
```bash
pip install -r requirements.txt
```

### Basic Training
```bash
python train_msae.py --model Qwen/Qwen3-8B --layer 24 --dict-size 65536 --k 40
```

### Advanced Training with All Features
```bash
python train_msae.py \
    --model Qwen/Qwen3-8B \
    --layer 24 \
    --dict-size 65536 \
    --k 40 \
    --normalize-activations \
    --wandb-project "msae-research" \
    --wandb-run-name "experiment_v1"
```

### Model Information
```bash
# Show all supported models and their specifications
python train_msae.py --show-model-info
```

## Key Features

### **Matryoshka Architecture**
- **Nested Dictionaries**: [2048, 6144, 14336, 30720, 65536] features
- **Hierarchical Learning**: Smaller dictionaries capture general concepts
- **Independent Reconstruction**: Each nested size reconstructs independently
- **Feature Organization**: Prevents absorption and splitting pathologies

### **Advanced Training**
- **Activation Normalization**: Better hyperparameter transfer between layers/models
- **Multiprocess Wandb**: Prevents CUDA conflicts, robust logging
- **Mixed Precision**: bfloat16 training for speed
- **Dead Feature Revival**: Auxiliary loss for feature resurrection

### **Comprehensive Monitoring**
- **Per-Doll Statistics**: Performance across all nested dictionary sizes
- **Real-time Plots**: Variance explained, feature usage, efficiency curves  
- **Clean Dashboard**: System monitoring disabled by default
- **Detailed Metrics**: L0 sparsity, dead features, reconstruction quality

## Usage Examples

### Model Loading
```python
from simple_trainer import MatryoshkaBatchTopKSAE

# Load a trained model
msae = MatryoshkaBatchTopKSAE.from_pretrained("./outputs/msae_model/ae.pt")

# Process activations
features = msae.encode(activations)
reconstructions = msae.decode(features)
```

### Model Comparison
```bash
# Compare different model sizes
python train_msae.py --model Qwen/Qwen3-4B --layer 24 --normalize-activations
python train_msae.py --model Qwen/Qwen3-8B --layer 24 --normalize-activations  
python train_msae.py --model Qwen/Qwen3-14B --layer 30 --normalize-activations

# Layer comparison study (automatically validated for each model)
python train_msae.py --model Qwen/Qwen3-8B --layer 12 --normalize-activations
python train_msae.py --model Qwen/Qwen3-8B --layer 18 --normalize-activations  
python train_msae.py --model Qwen/Qwen3-8B --layer 24 --normalize-activations

# Debug run
python train_msae.py --target-tokens 10000000 --wandb-project "debug"

# Disable wandb
python train_msae.py --no-wandb
```

## Command Line Options

### Core Training
- `--model`: Model name (default: Qwen/Qwen3-8B)
- `--layer`: Layer to extract from (default: 24)  
- `--dict-size`: Dictionary size (default: 65536)
- `--k`: Sparsity parameter (default: 40)
- `--target-tokens`: Training tokens (default: 1B)

### Advanced Features
- `--normalize-activations`: Enable activation normalization
- `--normalization-steps`: Batches for norm computation (default: 100)
- `--wandb-project`: Wandb project name
- `--wandb-entity`: Wandb entity name
- `--wandb-system-monitoring`: Enable system plots (disabled by default)
- `--no-wandb-multiprocess`: Use direct wandb logging
- `--show-model-info`: Display all supported models and specifications

## Architecture Details

### Matryoshka Structure
```python
# Nested dictionary sizes (cumulative)
nested_sizes = [2048, 6144, 14336, 30720, 65536]

# Group sizes (incremental) 
group_sizes = [2048, 4096, 8192, 16384, 34816]
```

### Training Objective
Each nested dictionary must independently reconstruct the input:
```
L(x) = Σ ||x - (f(x)₀:ₘ W_dec₀:ₘ + b_dec)||₂²
```

## Metrics Explained

### Training Metrics
- **Total Loss**: Combined reconstruction + auxiliary loss
- **L2 Loss**: Mean squared reconstruction error
- **AuxK Loss**: Dead feature resurrection loss
- **Learning Rate**: Current optimizer learning rate

### Sparsity Metrics  
- **L0 Overall**: Average active features per sample
- **Dead Features**: Count and percentage of unused features
- **Target K**: Desired sparsity level
- **Sparsity Ratio**: Actual sparsity as fraction of dictionary

### Reconstruction Quality
- **Variance Explained**: Fraction of input variance captured (higher is better)
- **Efficiency**: Variance explained per active feature

### Per-Doll Statistics
For each nested size (2048, 6144, 14336, 30720, 65536):
- **Doll L0**: Active features at this nested size
- **Doll Loss**: Reconstruction error using only first N features
- **Doll Variance**: Variance explained by this sub-dictionary
- **Group L2**: Loss contribution from the specific feature group

## Research Applications

### Interpretability Analysis
```python
# Analyze feature hierarchy
for doll_size in [2048, 6144, 14336, 30720, 65536]:
    features = msae.encode(activations)[:, :doll_size]
    # Analyze what concepts are captured at each level
```

### Model Comparison
```bash
# Compare layers with normalized activations
for layer in 8 12 16 20 24; do
    python train_msae.py --layer $layer --normalize-activations \
        --wandb-run-name "layer_${layer}_comparison"
done
```

## Centralized Model Configuration

The codebase uses a centralized configuration system in `model_configs.py` that automatically handles model-specific parameters:

### Supported Models
- **Qwen/Qwen3-4B**: 2560 hidden size, 32 layers, ~16GB memory
- **Qwen/Qwen3-8B**: 4096 hidden size, 32 layers, ~32GB memory  
- **Qwen/Qwen3-14B**: 5120 hidden size, 40 layers, ~48GB memory
- **Qwen/Qwen3-32B**: 6144 hidden size, 64 layers, ~80GB memory

### Benefits
- **Automatic Parameter Selection**: Hidden dimensions, layer counts, and memory estimates
- **Validation**: Layer numbers are automatically validated against model architecture
- **Easy Model Switching**: Just change `--model` argument, everything else adapts
- **No Manual Editing**: No need to hunt through code to change hardcoded values

### Adding New Models
```python
from model_configs import add_model_config

add_model_config("new/model-name", {
    "hidden_size": 3072,
    "max_layers": 36, 
    "default_layer": 24,
    "typical_batch_size": 4,
    "context_length": 2048,
    "memory_gb_estimate": 24,
    "group_sizes": [2048, 4096, 8192, 16384, 34816],
    "nested_sizes": [2048, 6144, 14336, 30720, 65536],
})
```

## Files Overview

- `train_msae.py`: Main training script with centralized config support
- `model_configs.py`: Centralized model configuration system
- `simple_trainer.py`: MSAE model and trainer implementation
- `simple_training.py`: Training loop with advanced features
- `simple_buffer.py`: Activation buffer for data loading
- `example_load_model.py`: Model loading example

## Development

### Testing
```bash
python test_features.py
```

### Requirements
- Python 3.8+
- PyTorch 2.0+
- transformers
- datasets
- wandb
- tqdm
- numpy


## Acknowledgments

Based on the paper "Learning Multi-Level Features with Matryoshka Sparse Autoencoders" and inspired by the reference implementation in the dictionary_learning repository.