# MSAE Implementation Improvements TODO

Based on comparison with reference implementation and paper.

## High Priority Improvements

### 1. Add Model Loading Capability
```python
@classmethod
def from_pretrained(cls, path, k=None, device=None, **kwargs):
    """Load a pretrained MSAE from checkpoint."""
    state_dict = t.load(path)
    activation_dim, dict_size = state_dict["W_enc"].shape
    if k is None:
        k = state_dict["k"].item()
    group_sizes = state_dict["group_sizes"].tolist()
    
    autoencoder = cls(activation_dim, dict_size, k=k, group_sizes=group_sizes)
    autoencoder.load_state_dict(state_dict)
    if device is not None:
        autoencoder.to(device)
    return autoencoder
```

### 2. Random Prefix Sampling
Add option for random prefix sampling during training:
```python
def sample_prefix_length(self, batch_size):
    """Sample prefix lengths from truncated Pareto distribution."""
    if self.random_prefix:
        # Pareto(0.5) truncated to [0, 1]
        samples = t.rand(batch_size) ** (-1/0.5)
        samples = t.clamp(samples, 0, 1)
        # Map to actual dictionary sizes
        prefix_indices = (samples * (len(self.nested_sizes) - 1)).long()
        return [self.nested_sizes[i] for i in prefix_indices]
    else:
        return self.nested_sizes  # Fixed prefix
```

### 3. Activation Normalization
```python
def normalize_activations(data, steps=100):
    """Compute normalization factor for activations."""
    total_norm = 0
    for i, batch in enumerate(data):
        if i >= steps:
            break
        total_norm += batch.pow(2).mean()
    return (total_norm / steps).sqrt()
```

## Medium Priority 

### 4. Dictionary Base Class
Create abstract base class for standardization:
```python
from abc import ABC, abstractmethod

class Dictionary(ABC, nn.Module):
    @abstractmethod
    def encode(self, x):
        pass
    
    @abstractmethod  
    def decode(self, f):
        pass
    
    @classmethod
    @abstractmethod
    def from_pretrained(cls, path, device=None, **kwargs):
        pass
```

### 5. Backup Checkpointing
Add periodic backup saves during training.

## Low Priority

### 6. Meta-SAE Evaluation
Tools for analyzing feature composition as in paper Section D.1.

### 7. Gradient Flow Experiments
Implement stop_gradient option for ablation studies.

## Already Superior to Reference
- Comprehensive per-doll statistics [DONE]
- Detailed wandb visualization [DONE]  
- Variance explained tracking [DONE]
- Clear code documentation [DONE]
