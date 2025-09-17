"""
Central configuration for different language models used in MSAE training.

This module provides a single source of truth for model-specific parameters,
making it easy to switch between different models without editing multiple files.
"""

from typing import Dict, Any, List


# Model configurations containing all model-specific parameters
MODEL_CONFIGS = {
    "Qwen/Qwen3-4B": {
        "hidden_size": 2560,
        "max_layers": 36,  # 0-35
        "default_layer": 24,
        "typical_batch_size": 16,
        "context_length": 512,
        "memory_gb_estimate": 16,  # Approximate GPU memory needed
        "group_sizes": [2048, 4096, 8192, 16384, 34816],  # Incremental feature groups
        "nested_sizes": [2048, 6144, 14336, 30720, 65536],  # Cumulative nested sizes
    },
    
    "Qwen/Qwen3-8B": {
        "hidden_size": 4096,  # Typical 8B model hidden size
        "max_layers": 36,  # 0-35
        "default_layer": 24,
        "typical_batch_size": 16,  # Smaller batch due to larger model
        "context_length": 512,
        "memory_gb_estimate": 32,  # Approximate GPU memory needed
        "group_sizes": [2048, 4096, 8192, 16384, 34816],  # Same feature groups
        "nested_sizes": [2048, 6144, 14336, 30720, 65536],  # Same nested structure
    },
    
    "Qwen/Qwen3-14B": {
        "hidden_size": 5120,  # Typical 14B model hidden size
        "max_layers": 40, 
        "default_layer": 27,
        "typical_batch_size": 16,
        "context_length": 512,
        "memory_gb_estimate": 48,
        "group_sizes": [2048, 4096, 8192, 16384, 34816],
        "nested_sizes": [2048, 6144, 14336, 30720, 65536],
    },
    
    "Qwen/Qwen3-32B": {
        "hidden_size": 6144,  # Typical 32B model hidden size
        "max_layers": 64,  # Much deeper architecture
        "default_layer": 43,
        "typical_batch_size": 16,
        "context_length": 512,
        "memory_gb_estimate": 80,
        "group_sizes": [2048, 4096, 8192, 16384, 34816],
        "nested_sizes": [2048, 6144, 14336, 30720, 65536],
    }
}


def get_model_config(model_name: str) -> Dict[str, Any]:
    """
    Get configuration for a specific model.
    
    Args:
        model_name: HuggingFace model identifier (e.g., "Qwen/Qwen3-8B")
        
    Returns:
        Dictionary containing model-specific configuration parameters
        
    Raises:
        ValueError: If model is not supported
    """
    if model_name not in MODEL_CONFIGS:
        available_models = list(MODEL_CONFIGS.keys())
        raise ValueError(
            f"Model '{model_name}' not supported. "
            f"Available models: {available_models}"
        )
    
    return MODEL_CONFIGS[model_name].copy()


def get_supported_models() -> List[str]:
    """Get list of all supported model names."""
    return list(MODEL_CONFIGS.keys())


def add_model_config(model_name: str, config: Dict[str, Any]) -> None:
    """
    Add a new model configuration.
    
    Args:
        model_name: HuggingFace model identifier
        config: Dictionary containing model configuration
    """
    required_keys = {
        "hidden_size", "max_layers", "default_layer", 
        "typical_batch_size", "context_length", "memory_gb_estimate",
        "group_sizes", "nested_sizes"
    }
    
    missing_keys = required_keys - set(config.keys())
    if missing_keys:
        raise ValueError(f"Missing required configuration keys: {missing_keys}")
    
    MODEL_CONFIGS[model_name] = config


def validate_layer_for_model(model_name: str, layer: int) -> bool:
    """
    Check if a layer number is valid for the given model.
    
    Args:
        model_name: HuggingFace model identifier
        layer: Layer number to validate
        
    Returns:
        True if layer is valid, False otherwise
    """
    config = get_model_config(model_name)
    return 0 <= layer < config["max_layers"]


def get_default_config(model_name: str = "Qwen/Qwen3-8B") -> Dict[str, Any]:
    """
    Get default configuration with model-specific parameters.
    
    Args:
        model_name: Model to use for configuration
        
    Returns:
        Complete configuration dictionary suitable for training
    """
    model_config = get_model_config(model_name)
    
    return {
        # Model parameters
        "model": model_name,
        "layer": model_config["default_layer"],
        "hidden_size": model_config["hidden_size"],
        
        # Training parameters
        "dict_size": 65536,
        "k": 40,
        "target_tokens": 1_000_000_000,
        "ctx_len": model_config["context_length"],
        "refresh_batch_size": model_config["typical_batch_size"],
        "out_batch_size": 4096,
        
        # SAE architecture
        "group_sizes": model_config["group_sizes"],
        "nested_sizes": model_config["nested_sizes"],
        
        # Advanced features
        "normalize_activations": False,
        "normalization_steps": 100,
        "use_wandb_multiprocess": True,
        "wandb_system_monitoring": False,
        
        # Memory and performance hints
        "estimated_memory_gb": model_config["memory_gb_estimate"],
        "max_layers": model_config["max_layers"],
    }


def print_model_info(model_name: str = None) -> None:
    """
    Print information about available models or a specific model.
    
    Args:
        model_name: Specific model to show info for, or None for all models
    """
    if model_name is None:
        print("Available Models:")
        print("=" * 50)
        for name, config in MODEL_CONFIGS.items():
            print(f"{name}:")
            print(f"  Hidden Size: {config['hidden_size']}")
            print(f"  Layers: 0-{config['max_layers']-1} (default: {config['default_layer']})")
            print(f"  Est. Memory: {config['memory_gb_estimate']} GB")
            print()
    else:
        config = get_model_config(model_name)
        print(f"Model: {model_name}")
        print("=" * 50)
        for key, value in config.items():
            print(f"{key}: {value}")


if __name__ == "__main__":
    # Example usage and validation
    print_model_info()
    
    # Test getting configuration
    config = get_default_config("Qwen/Qwen3-8B")
    print("\nDefault config for Qwen3-8B:")
    for key, value in config.items():
        print(f"  {key}: {value}")
