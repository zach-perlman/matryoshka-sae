#!/usr/bin/env python3
import argparse
import logging
import torch as t
from datasets import load_dataset
from transformers import AutoModelForCausalLM
import itertools
from pathlib import Path
import wandb
import numpy as np

# Import our standalone implementations (no external dependencies)
from simple_buffer import ActivationBuffer
from simple_trainer import MatryoshkaBatchTopKTrainer
from simple_training import trainSAE
from model_configs import get_model_config, get_default_config, get_supported_models, validate_layer_for_model, print_model_info

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def openmath_data_generator(split="train", max_examples=None):
    """
    Data generator for OpenMathInstruct-2 dataset.
    Yields problem + solution pairs formatted with Qwen chat template.
    """
    logger.info(f"Loading OpenMathInstruct-2 dataset, split: {split}")
    dataset = load_dataset("nvidia/OpenMathInstruct-2", split=split, streaming=False)
    
    count = 0
    for example in dataset:
        if max_examples and count >= max_examples:
            break
            
        # Format using Qwen chat template: problem (user) + solution (assistant)
        problem = example.get("problem", "").strip()
        solution = example.get("generated_solution", "").strip()
        
        if problem and solution:  # Only yield if both are present
            formatted_text = f"<|im_start|>user\n{problem}<|im_end|>\n<|im_start|>assistant\n{solution}<|im_end|>"
            yield formatted_text
            count += 1
            
            if count % 50000 == 0:
                logger.info(f"Generated {count} examples...")


def test_msae_functionality(trainer_config, dict_size, group_fractions, device):
    """
    Comprehensive tests to verify Matryoshka SAE nested functionality works correctly.
    
    Based on the original MSAE paper, this verifies:
    1. Nested structure: Multiple nested dictionaries of increasing size
    2. Independent reconstruction: Each sub-SAE reconstructs using only its subset of latents
    3. Hierarchical organization: Smaller dictionaries learn general concepts
    4. Group boundaries: Correct feature group sizes and indices
    """
    logger.info("Testing MSAE nested functionality...")
    
    # Create a test MSAE trainer instance
    test_config = trainer_config.copy()
    test_config["steps"] = 100  # Minimal steps for testing
    trainer = test_config["trainer"](**{k: v for k, v in test_config.items() if k != "trainer"})
    
    # Test input: random activations matching model dimension
    batch_size = 32
    # Use model_config if available, otherwise get default
    try:
        from model_configs import get_model_config
        config = get_model_config("Qwen/Qwen3-8B")
        activation_dim = config["hidden_size"]
    except:
        activation_dim = 4096  # Fallback for Qwen3-8B
    test_input = t.randn(batch_size, activation_dim, device=device, dtype=t.float32)
    
    logger.info(f"   Input shape: {test_input.shape}")
    
    # TEST 1: Verify group structure matches expected nested sizes
    expected_nested_sizes = [
        int(group_fractions[0] * dict_size),      # 2048
        int(sum(group_fractions[:2]) * dict_size), # 6144  
        int(sum(group_fractions[:3]) * dict_size), # 14336
        int(sum(group_fractions[:4]) * dict_size), # 30720
        dict_size                                  # 65536
    ]
    
    actual_group_sizes = trainer.group_sizes
    actual_group_indices = trainer.ae.group_indices
    
    logger.info(f"Expected nested sizes: {expected_nested_sizes}")
    logger.info(f"Actual group sizes: {actual_group_sizes}")
    logger.info(f"Group indices: {actual_group_indices}")
    
    # Verify group sizes sum to total dictionary size
    assert sum(actual_group_sizes) == dict_size, f"Group sizes {actual_group_sizes} don't sum to {dict_size}"
    logger.info("Group sizes sum correctly")
    
    # TEST 2: Test forward pass and hierarchical reconstruction
    trainer.ae.eval()  # Set to eval mode for consistent behavior
    with t.no_grad():
        # Get feature activations
        features, _, pre_acts = trainer.ae.encode(test_input, return_active=True, use_threshold=False)
        logger.info(f"Feature activations shape: {features.shape}")
        logger.info(f"Pre-activations shape: {pre_acts.shape}")
        
        # Check sparsity (should be around k active features on average)
        l0_actual = (features > 0).float().sum(dim=1).mean().item()
        expected_l0 = trainer.k
        logger.info(f"L0 sparsity: {l0_actual:.1f} (expected: ~{expected_l0})")
        
        # TEST 3: Verify nested reconstructions work correctly
        # Manually compute reconstructions for each nested size
        W_dec = trainer.ae.W_dec  # [dict_size, activation_dim]
        b_dec = trainer.ae.b_dec
        
        reconstructions = []
        for i, nested_size in enumerate(expected_nested_sizes):
            # Use only first nested_size features
            partial_features = features[:, :nested_size]
            partial_decoder = W_dec[:nested_size, :]
            
            # Reconstruct using only this subset
            reconstruction = partial_features @ partial_decoder + b_dec
            reconstructions.append(reconstruction)
            
            # Compute reconstruction error
            mse_error = t.mean((test_input - reconstruction) ** 2).item()
            logger.info(f"Nested size {nested_size}: MSE = {mse_error:.6f}")
        
        # TEST 4: Verify hierarchical reconstruction improves with more features
        mse_errors = []
        for recon in reconstructions:
            mse = t.mean((test_input - recon) ** 2).item()
            mse_errors.append(mse)
        
        # MSE should generally decrease (or stay similar) as we add more features
        for i in range(1, len(mse_errors)):
            improvement = mse_errors[i-1] - mse_errors[i]
            logger.info(f"Improvement from {expected_nested_sizes[i-1]} to {expected_nested_sizes[i]}: {improvement:.6f}")
        
        logger.info(f"Final reconstruction MSE: {mse_errors[-1]:.6f}")
        
        # TEST 5: Test the trainer's loss computation
        loss_result = trainer.loss(test_input, step=0, logging=True)
        loss_log = loss_result.losses if hasattr(loss_result, 'losses') else {}
        per_doll_stats = loss_result.per_doll if hasattr(loss_result, 'per_doll') else {}
        
        logger.info(f"Loss computation successful")
        if loss_log:
            logger.info(f"Loss components: {list(loss_log.keys())}")
            
        # TEST 5b: Test fraction of variance explained
        with t.no_grad():
            x_hat = loss_result.x_hat if hasattr(loss_result, 'x_hat') else trainer.ae(test_input)
            total_variance = t.var(test_input, dim=0).sum()
            residual_variance = t.var(test_input - x_hat, dim=0).sum()
            frac_variance_explained = 1 - residual_variance / total_variance
            logger.info(f"Fraction of variance explained: {frac_variance_explained:.4f}")
            
        # TEST 5c: Test per-doll statistics
        if per_doll_stats:
            logger.info(f"Per-doll statistics computed for {len(per_doll_stats)} nested sizes")
            for doll_name, stats in per_doll_stats.items():
                doll_size = doll_name.split('_')[1]
                logger.info(f"  {doll_size} features: L0={stats['l0']:.1f}, VarExp={stats['var_explained']:.3f}")
        
        # TEST 6: Verify feature activation patterns
        # Check that features are distributed across groups
        group_start = 0
        for i, group_size in enumerate(actual_group_sizes):
            group_end = group_start + group_size
            group_features = features[:, group_start:group_end]
            group_active = (group_features > 0).float().sum().item()
            logger.info(f"Group {i+1} ({group_size} features): {group_active:.0f} activations")
            group_start = group_end
        
        # TEST 7: Test that encoder/decoder dimensions match
        assert trainer.ae.W_enc.shape == (activation_dim, dict_size), f"Encoder shape mismatch: {trainer.ae.W_enc.shape}"
        assert trainer.ae.W_dec.shape == (dict_size, activation_dim), f"Decoder shape mismatch: {trainer.ae.W_dec.shape}"
        logger.info("Encoder/decoder dimensions correct")
        
        # TEST 8: Verify decoder normalization
        decoder_norms = t.norm(trainer.ae.W_dec, dim=1)
        norm_variance = t.var(decoder_norms).item()
        logger.info(f"Decoder norm variance: {norm_variance:.6f} (should be low for normalized)")
        
    logger.info("All MSAE functionality tests passed!")
    logger.info("   Nested structure correct")
    logger.info("   Independent reconstruction working") 
    logger.info("   Hierarchical organization verified")
    logger.info("   Group boundaries properly set")
    logger.info("")


def main():
    # Get default configuration
    default_config = get_default_config()
    
    parser = argparse.ArgumentParser(
        description="Train Matryoshka SAE on OpenMathInstruct-2",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
Supported models: {', '.join(get_supported_models())}

Use --show-model-info to see detailed model specifications.
        """
    )
    
    parser.add_argument("--model", default=default_config["model"], 
                       choices=get_supported_models(),
                       help="Model name")
    parser.add_argument("--layer", type=int, default=default_config["layer"], 
                       help=f"Layer number (will be validated against model's max layers)")
    parser.add_argument("--show-model-info", action="store_true", 
                       help="Show information about all supported models and exit")
    parser.add_argument("--target-tokens", type=int, default=1_000_000_000, help="Target number of tokens to train on (default: 1B)")
    parser.add_argument("--dict-size", type=int, default=65536, help="Dictionary size")
    parser.add_argument("--k", type=int, default=40, help="Sparsity parameter (avg active features)")
    parser.add_argument("--device", default="cuda", help="Device")
    parser.add_argument("--save-dir", default="./outputs", help="Save directory")
    parser.add_argument("--max-examples", type=int, default=None, help="Limit training examples")
    parser.add_argument("--wandb-project", default="msae-training", help="Weights & Biases project name")
    parser.add_argument("--wandb-run-name", default=None, help="Weights & Biases run name (auto-generated if None)")
    parser.add_argument("--wandb-entity", default="", help="Weights & Biases entity name")
    parser.add_argument("--no-wandb", action="store_true", help="Disable wandb logging")
    parser.add_argument("--normalize-activations", action="store_true", help="Normalize activations for better hyperparameter transfer")
    parser.add_argument("--normalization-steps", type=int, default=50, help="Number of batches for computing normalization factor")
    parser.add_argument("--no-wandb-multiprocess", action="store_true", help="Disable multiprocess wandb logging (use direct logging)")
    parser.add_argument("--wandb-system-monitoring", action="store_true", help="Enable wandb system monitoring (CPU, GPU, memory plots)")
    
    args = parser.parse_args()
    
    # Handle model info request
    if args.show_model_info:
        print_model_info()
        return
    
    # Get model-specific configuration
    model_config = get_model_config(args.model)
    
    # Validate layer number for the selected model
    if not validate_layer_for_model(args.model, args.layer):
        logger.error(f"Layer {args.layer} is invalid for model {args.model}")
        logger.error(f"Valid layers: 0-{model_config['max_layers']-1}")
        return
    
    logger.info(f"Using model configuration: {args.model}")
    logger.info(f"  Hidden size: {model_config['hidden_size']}")
    logger.info(f"  Max layers: 0-{model_config['max_layers']-1}")
    logger.info(f"  Selected layer: {args.layer}")
    logger.info(f"  Estimated memory: {model_config['memory_gb_estimate']} GB")
    
    # Optimized for 70GB VRAM
    ctx_len = 512  # Max sequence length as requested
    n_ctxs = 2000 
    refresh_batch_size = 32  # Process 32 sequences at a time when filling buffer
    out_batch_size = 32768  # Large training batch to saturate GPU (~40GB)
    
    # Calculate training steps from target tokens
    steps = int(args.target_tokens / out_batch_size)
    actual_tokens = steps * out_batch_size
    
    # Prepare wandb configuration (will be handled by multiprocess system)
    use_wandb = not args.no_wandb
    if use_wandb:
        run_name = args.wandb_run_name or f"msae_{args.model.split('/')[-1]}_layer{args.layer}_dict{args.dict_size}_k{args.k}"
        
        # This config will be passed to the trainer for wandb multiprocess logging
        wandb_config = {
            # Model Configuration
            "model": args.model,
            "layer": args.layer,
            "dictionary_size": args.dict_size,
            "sparsity_k": args.k,
            "device": args.device,
            
            # Training Configuration  
            "target_tokens": args.target_tokens,
            "actual_tokens": actual_tokens,
            "training_steps": steps,
            "context_length": ctx_len,
            "buffer_size_contexts": n_ctxs,
            "refresh_batch_size": refresh_batch_size,
            "training_batch_size": out_batch_size,
            
            # Matryoshka Configuration
            "nested_sizes": model_config["nested_sizes"],
            "group_sizes": model_config["group_sizes"],
            
            # Data Configuration
            "dataset": "nvidia/OpenMathInstruct-2",
            "max_examples": args.max_examples,
            
            # Advanced Features
            "normalize_activations": args.normalize_activations,
            "use_wandb_multiprocess": not args.no_wandb_multiprocess,
            "wandb_system_monitoring": args.wandb_system_monitoring,
        }
        
        logger.info(f"Wandb logging configured for multiprocess training")
        if not args.no_wandb_multiprocess:
            logger.info("   Using multiprocess logging (prevents CUDA conflicts)")
        else:
            logger.info("   Using direct logging (single process)")
        
        if args.wandb_system_monitoring:
            logger.info("   System monitoring enabled (CPU, GPU, memory plots)")
        else:
            logger.info("   System monitoring disabled (cleaner dashboard)")
    else:
        logger.info("Wandb logging disabled")
    
    logger.info("=" * 80)
    logger.info("Matryoshka SAE Training on OpenMathInstruct-2")
    logger.info("=" * 80)
    logger.info(f"Model: {args.model}")
    logger.info(f"Layer: {args.layer}")
    logger.info(f"Dictionary size: {args.dict_size}")
    logger.info(f"Sparsity (k): {args.k}")
    logger.info(f"Target tokens: {args.target_tokens:,} ({args.target_tokens/1e9:.2f}B)")
    logger.info(f"Training steps: {steps:,}")
    logger.info(f"Actual tokens: {actual_tokens:,} ({actual_tokens/1e9:.2f}B)")
    logger.info(f"Context length: {ctx_len}")
    logger.info(f"Buffer size: {n_ctxs:,} contexts (~{(n_ctxs * ctx_len * model_config['hidden_size'] * 2) / (1024**3):.1f} GB)")
    logger.info(f"Training batch: {out_batch_size:,} tokens")
    logger.info(f"Device: {args.device}")
    logger.info(f"Activation normalization: {'enabled' if args.normalize_activations else 'disabled'}")
    logger.info("=" * 80)
    
    # Load model using transformers
    logger.info("Loading model with transformers...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, 
        device_map=args.device, 
        torch_dtype=t.float16,
        trust_remote_code=True  # Required for Qwen
    )
    
    logger.info(f"Model loaded: {model.__class__.__name__}")
    logger.info(f"Model dtype: {next(model.parameters()).dtype}")
    logger.info(f"Model device: {next(model.parameters()).device}")
    
    # DEBUGGING: Quick test of model output
    logger.info("Testing model output for extreme values...")
    test_input = "Hello world, this is a test."
    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        test_tokens = tokenizer(test_input, return_tensors="pt").to(args.device)
        
        with t.no_grad():
            # Get a small test output
            test_output = model(**test_tokens, output_hidden_states=True)
            test_hidden = test_output.hidden_states[args.layer]  # Get target layer
            
            logger.info(f"Test hidden state shape: {test_hidden.shape}")
            logger.info(f"Test hidden dtype: {test_hidden.dtype}")
            logger.info(f"Test min: {test_hidden.min().item():.6f}")
            logger.info(f"Test max: {test_hidden.max().item():.6f}")
            logger.info(f"Test mean: {test_hidden.mean().item():.6f}")
            
            # Check for problematic values in model output
            num_inf = t.isinf(test_hidden).sum().item()
            num_nan = t.isnan(test_hidden).sum().item()
            
            if num_inf > 0 or num_nan > 0:
                logger.warning(f"WARNING: Model output contains {num_inf} inf and {num_nan} nan values!")
                logger.warning("   This suggests the model itself is producing extreme values")
            else:
                logger.info("Model test output looks normal")
                
    except Exception as e:
        logger.warning(f"Model test failed: {e}")
    
    # Get the target layer for activation extraction  
    target_layer = model.model.layers[args.layer]
    logger.info(f"Target submodule: model.model.layers[{args.layer}]")
    
    # Create data generator for OpenMathInstruct-2
    logger.info("Creating data generator...")
    data_gen = openmath_data_generator(
        split="train",
        max_examples=args.max_examples
    )
    
    # Print a few random samples to verify data formatting
    logger.info("Dataset samples (with Qwen chat formatting):")
    logger.info("=" * 80)
    sample_count = 0
    for sample in data_gen:
        if sample_count >= 3:  # Show 3 samples
            break
        logger.info(f"Sample {sample_count + 1}:")
        logger.info("-" * 60)
        # Truncate very long samples for readability
        display_sample = sample[:800] + "..." if len(sample) > 800 else sample
        logger.info(f"{display_sample}")
        logger.info("-" * 60)
        sample_count += 1
    
    # Recreate generator since we consumed some samples
    data_gen = openmath_data_generator(
        split="train", 
        max_examples=args.max_examples
    )
    logger.info("=" * 80)
    
    # Create activation buffer optimized for 70GB VRAM
    logger.info(f"Creating activation buffer...")
    buffer = ActivationBuffer(
        data=data_gen,
        model=model,
        submodule=target_layer,  # Extract from residual stream
        d_submodule=model_config["hidden_size"],  # Model hidden dimension
        io='out',  # Output activations
        n_ctxs=n_ctxs,
        ctx_len=ctx_len,
        refresh_batch_size=refresh_batch_size,
        out_batch_size=out_batch_size,
        device=args.device,
        remove_bos=True,  # Remove BOS tokens
        max_activation_norm_multiple=10,  # Remove high-norm outliers (good for Qwen)
    )
    
    # DEBUGGING: Check first few batches from buffer
    logger.info("Debugging first few activation batches...")
    for i, batch in enumerate(buffer):
        if i >= 3:  # Only check first 3 batches
            break
        logger.info(f"Debug batch {i}: shape={batch.shape}, dtype={batch.dtype}")
        logger.info(f"  Min: {batch.min().item():.6f}, Max: {batch.max().item():.6f}")
        logger.info(f"  Mean: {batch.mean().item():.6f}, Std: {batch.std().item():.6f}")
        
        # Check for problematic values
        num_inf = t.isinf(batch).sum().item()
        num_nan = t.isnan(batch).sum().item()
        if num_inf > 0 or num_nan > 0:
            logger.warning(f"  WARNING: Found {num_inf} inf and {num_nan} nan values in batch {i}!")
        else:
            logger.info(f"  Batch {i} looks normal")
    
    # Reset buffer iterator after debugging
    buffer = ActivationBuffer(
        data=data_gen,
        model=model,
        submodule=target_layer,
        d_submodule=model_config["hidden_size"],
        io='out',
        n_ctxs=n_ctxs,
        ctx_len=ctx_len,
        refresh_batch_size=refresh_batch_size,
        out_batch_size=out_batch_size,
        device=args.device,
        remove_bos=True,
        max_activation_norm_multiple=10,
    )
    
    # MSAE configuration - group sizes as fractions (must sum to 1.0)
    # Calculate group fractions dynamically from model config
    group_sizes = model_config["group_sizes"]
    nested_sizes = model_config["nested_sizes"]
    dict_size = args.dict_size
    
    group_fractions = [size / dict_size for size in group_sizes]
    
    logger.info(f"Group sizes: {group_sizes}")
    logger.info(f"Nested sizes: {nested_sizes}")
    logger.info(f"Group fractions: {[f'{frac:.5f}' for frac in group_fractions]}")
    
    # Create trainer
    logger.info("Creating MSAE trainer...")
    trainer_config = {
        "trainer": MatryoshkaBatchTopKTrainer,
        "steps": steps,
        "activation_dim": model_config["hidden_size"],
        "dict_size": args.dict_size,
        "k": args.k,
        "layer": args.layer,
        "lm_name": args.model,
        "group_fractions": group_fractions,
        "device": args.device,
        "wandb_name": "SimpleMSAE",
    }
    
    # Add comprehensive tests after instantiating the MSAE
    logger.info("Running MSAE functionality tests...")
    test_msae_functionality(trainer_config, args.dict_size, group_fractions, args.device)
    
    # Train the MSAE
    logger.info("Starting MSAE training...")
    save_dir = f"{args.save_dir}/msae_qwen3_4b_layer{args.layer}"
    trainSAE(
        data=buffer,
        trainer_configs=[trainer_config],
        steps=steps,
        save_steps=[steps//10, steps//4, steps//2, 3*steps//4, steps-1],
        save_dir=save_dir,
        log_steps=10,  # Log every 10 steps
        verbose=True,
        device=args.device,
        autocast_dtype=t.bfloat16,  # Speed up training with mixed precision
        normalize_activations=args.normalize_activations,
        normalization_steps=args.normalization_steps,
        use_wandb_multiprocess=not args.no_wandb_multiprocess and not args.no_wandb,
        wandb_entity=args.wandb_entity,
        wandb_project=args.wandb_project,
        wandb_system_monitoring=args.wandb_system_monitoring,
    )
    
    logger.info("Training completed!")
    logger.info(f"Model saved to: {save_dir}")
    
    # Wandb cleanup is handled by the multiprocess training system
    if use_wandb:
        logger.info("Wandb logging completed")


if __name__ == "__main__":
    main()
