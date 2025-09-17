"""
Simplified training function (adapted from dictionary_learning/training.py)
"""
import torch as t
from tqdm import tqdm
import os
import json
from pathlib import Path
import numpy as np
import multiprocessing as mp
from contextlib import nullcontext
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False


def get_activation_normalization_factor(data, steps: int = 100):
    """
    Compute normalization factor for activations to achieve unit mean squared norm.
    
    This computes the average mean squared norm across a sample of batches,
    which helps with hyperparameter transfer between different layers and models.
    
    Args:
        data: Data iterator yielding activation batches
        steps: Number of batches to sample for computing the factor
        
    Returns:
        norm_factor: Factor to normalize activations (sqrt of average MSN)
    """
    total_mean_squared_norm = 0.0
    count = 0
    
    print(f"Computing activation normalization factor over {steps} batches...")
    
    for i, batch in enumerate(data):
        if i >= steps:
            break
            
        # DEBUGGING: Detailed batch analysis
        print(f"\nDebugging batch {i}:")
        print(f"   Type: {type(batch)}")
        
        # Ensure batch is a tensor and on CPU for computation
        if not isinstance(batch, t.Tensor):
            print(f"ERROR: Batch {i} is not a tensor, skipping normalization computation")
            continue
        
        print(f"   Shape: {batch.shape}")
        print(f"   Dtype: {batch.dtype}")
        print(f"   Device: {batch.device}")
        
        # Check basic statistics
        print(f"   Min: {batch.min().item():.6f}")
        print(f"   Max: {batch.max().item():.6f}")
        print(f"   Mean: {batch.mean().item():.6f}")
        print(f"   Std: {batch.std().item():.6f}")
        
        # Check for problematic values
        num_inf = t.isinf(batch).sum().item()
        num_nan = t.isnan(batch).sum().item()
        num_finite = t.isfinite(batch).sum().item()
        total_elements = batch.numel()
        
        print(f"   Finite values: {num_finite}/{total_elements}")
        print(f"   Infinite values: {num_inf}")
        print(f"   NaN values: {num_nan}")
        
        # Check for invalid values
        if not t.isfinite(batch).all():
            print(f"ERROR: Batch {i} contains non-finite values, skipping")
            if num_inf > 0:
                print(f"   Found {num_inf} infinite values!")
            if num_nan > 0:
                print(f"   Found {num_nan} NaN values!")
            continue
        
        # Compute mean squared norm for this batch
        squared_batch = batch.pow(2)
        print(f"   Squared min: {squared_batch.min().item():.6f}")
        print(f"   Squared max: {squared_batch.max().item():.6f}")
        
        mean_squared_norm = squared_batch.mean().item()
        print(f"   Mean squared norm: {mean_squared_norm:.6f}")
        
        # Check if MSN is reasonable (not too large or small)
        if not (1e-10 < mean_squared_norm < 1e10):
            print(f"ERROR: Batch {i} has extreme MSN {mean_squared_norm:.2e}, skipping")
            continue
            
        total_mean_squared_norm += mean_squared_norm
        count += 1
        print(f"OK: Batch {i} accepted for normalization")
        
        if (i + 1) % 5 == 0:  # More frequent updates for debugging
            current_avg = total_mean_squared_norm / count
            print(f"  Batch {i+1}/{steps}: Current avg MSN = {current_avg:.6f}")
    
    if count == 0:
        print("WARNING: No valid batches found for normalization - using default factor of 1.0")
        return 1.0
        
    average_mean_squared_norm = total_mean_squared_norm / count
    
    # Safety check for the final average
    if not (1e-10 < average_mean_squared_norm < 1e10):
        print(f"WARNING: Computed average MSN {average_mean_squared_norm:.2e} is extreme - using default factor of 1.0")
        return 1.0
        
    norm_factor = t.sqrt(t.tensor(average_mean_squared_norm)).item()
    
    # Final safety check
    if not t.isfinite(t.tensor(norm_factor)):
        print("WARNING: Computed normalization factor is not finite - using default factor of 1.0")
        return 1.0
    
    print(f"Average mean squared norm: {average_mean_squared_norm:.6f}")
    print(f"Normalization factor: {norm_factor:.6f}")
    
    return norm_factor


def wandb_process_worker(config, log_queue, entity, project, system_monitoring=False):
    """
    Worker process for handling wandb logging to avoid CUDA conflicts.
    
    This runs in a separate process and receives logging data via a queue,
    preventing CUDA context issues that can occur with direct wandb logging
    in the main training process.
    
    Args:
        config: Wandb configuration dictionary
        log_queue: Queue for receiving log data from main process
        entity: Wandb entity name
        project: Wandb project name
        system_monitoring: Whether to enable system monitoring (CPU, GPU, memory plots)
    """
    try:
        if WANDB_AVAILABLE:
            # Configure wandb to minimize system monitoring if not requested
            import os
            if not system_monitoring:
                # Disable system monitoring via environment variables (most reliable method)
                os.environ["WANDB_DISABLE_CODE"] = "true"
                os.environ["WANDB_SILENT"] = "true"
            
            wandb.init(
                entity=entity,
                project=project, 
                config=config,
                name=config.get("wandb_name", "msae_training"),
                settings=wandb.Settings(silent=not system_monitoring)
            )
            
            while True:
                log_data = log_queue.get()
                if log_data is None:  # Sentinel to stop logging
                    break
                wandb.log(log_data)
            
            wandb.finish()
        else:
            print("Warning: wandb not available in worker process")
            
    except Exception as e:
        print(f"Error in wandb worker process: {e}")


def trainSAE(
    data,
    trainer_configs: list[dict],
    steps: int,
    save_steps: list[int] = None,
    save_dir: str = None,
    log_steps: int = None,
    verbose: bool = False,
    device: str = "cuda",
    autocast_dtype: t.dtype = t.float32,
    normalize_activations: bool = False,
    normalization_steps: int = 100,
    use_wandb_multiprocess: bool = True,
    wandb_entity: str = "",
    wandb_project: str = "msae-training",
    wandb_system_monitoring: bool = False,
):
    """
    Train SAEs using the given trainers with advanced features.
    
    Args:
        data: Data iterator yielding activation batches
        trainer_configs: List of trainer configuration dictionaries
        steps: Total number of training steps
        save_steps: Steps at which to save checkpoints
        save_dir: Directory to save models and configs
        log_steps: Frequency of logging (every N steps)
        verbose: Whether to print detailed logging
        device: Training device ("cuda" or "cpu")
        autocast_dtype: Data type for mixed precision training
        normalize_activations: Whether to normalize activations for better transfer
        normalization_steps: Number of batches to sample for normalization factor
        use_wandb_multiprocess: Whether to use multiprocess wandb logging (prevents CUDA conflicts)
        wandb_entity: Wandb entity name
        wandb_project: Wandb project name
        wandb_system_monitoring: Whether to enable wandb system monitoring (CPU, GPU, memory plots)
    
    Features:
        - Activation normalization for hyperparameter transfer between layers/models
        - Multiprocess wandb logging to prevent CUDA conflicts
        - Comprehensive metric tracking with per-doll statistics
        - Mixed precision training support
        - Clean wandb dashboard (system monitoring disabled by default)
    """
    device_type = "cuda" if "cuda" in device else "cpu"
    autocast_context = t.autocast(device_type=device_type, dtype=autocast_dtype) if device_type == "cuda" else t.nullcontext()

    trainers = []
    for i, config in enumerate(trainer_configs):
        if "wandb_name" in config:
            config["wandb_name"] = f"{config['wandb_name']}_trainer_{i}"
        trainer_class = config["trainer"]
        del config["trainer"]
        trainers.append(trainer_class(**config))

    # Setup multiprocess wandb logging if requested
    wandb_processes = []
    log_queues = []
    
    if use_wandb_multiprocess and WANDB_AVAILABLE:
        print("Setting up multiprocess wandb logging...")
        for i, trainer in enumerate(trainers):
            log_queue = mp.Queue()
            log_queues.append(log_queue)
            
            # Prepare wandb config (ensure no CUDA tensors)
            wandb_config = trainer.config.copy()
            wandb_config = {
                k: v.cpu().item() if isinstance(v, t.Tensor) else v 
                for k, v in wandb_config.items()
            }
            
            # Start wandb worker process
            wandb_process = mp.Process(
                target=wandb_process_worker,
                args=(wandb_config, log_queue, wandb_entity, wandb_project, wandb_system_monitoring),
            )
            wandb_process.start()
            wandb_processes.append(wandb_process)
        print(f"Started {len(wandb_processes)} wandb worker processes")

    # make save dirs, export config
    if save_dir is not None:
        save_dirs = [os.path.join(save_dir, f"trainer_{i}") for i in range(len(trainer_configs))]
        for trainer, dir in zip(trainers, save_dirs):
            os.makedirs(dir, exist_ok=True)
            # save config
            config = {"trainer": trainer.config}
            try:
                config["buffer"] = data.config
            except:
                pass
            with open(os.path.join(dir, "config.json"), "w") as f:
                json.dump(config, f, indent=4)
    else:
        save_dirs = [None for _ in trainer_configs]

    # Apply activation normalization if requested
    if normalize_activations:
        print("Computing activation normalization factor...")
        try:
            norm_factor = get_activation_normalization_factor(data, steps=normalization_steps)
            
            # Safety check for the normalization factor
            if norm_factor == 1.0:
                print("WARNING: Using default normalization factor - no scaling applied")
            else:
                print("Applying normalization to SAE biases...")
                for trainer in trainers:
                    # Store norm factor in config for reference
                    trainer.config["norm_factor"] = norm_factor
                    # Scale biases by inverse of norm factor
                    trainer.ae.scale_biases(1.0 / norm_factor)
                
                print(f"Applied normalization factor {norm_factor:.6f} to {len(trainers)} trainers")
                
        except Exception as e:
            print(f"WARNING: Error during activation normalization: {e}")
            print("   Continuing training without normalization...")
            for trainer in trainers:
                trainer.config["norm_factor"] = 1.0  # Record that no normalization was applied

    for step, act in enumerate(tqdm(data, total=steps)):
        act = act.to(dtype=autocast_dtype)

        if step >= steps:
            break

        # logging
        if verbose and log_steps and step % log_steps == 0:
            log_stats(trainers, step, act, verbose=verbose, log_queues=log_queues if use_wandb_multiprocess else None)

        # saving
        if save_steps is not None and step in save_steps:
            for dir, trainer in zip(save_dirs, trainers):
                if dir is None:
                    continue

                if not os.path.exists(os.path.join(dir, "checkpoints")):
                    os.mkdir(os.path.join(dir, "checkpoints"))

                checkpoint = {k: v.cpu() for k, v in trainer.ae.state_dict().items()}
                t.save(checkpoint, os.path.join(dir, "checkpoints", f"ae_{step}.pt"))

        # training
        for trainer in trainers:
            with autocast_context:
                trainer.update(step, act)

    # save final SAEs
    for save_dir, trainer in zip(save_dirs, trainers):
        if save_dir is not None:
            final = {k: v.cpu() for k, v in trainer.ae.state_dict().items()}
            t.save(final, os.path.join(save_dir, "ae.pt"))

    # Cleanup multiprocess wandb logging
    if use_wandb_multiprocess and wandb_processes:
        print("Shutting down wandb worker processes...")
        # Send sentinel values to stop workers
        for log_queue in log_queues:
            log_queue.put(None)
        
        # Wait for all processes to finish
        for process in wandb_processes:
            process.join(timeout=10.0)
            if process.is_alive():
                print(f"Warning: Force terminating wandb process {process.pid}")
                process.terminate()
        
        print("All wandb worker processes terminated")


def log_stats(trainers, step: int, act: t.Tensor, verbose: bool = False, log_queues: list = None):
    """Log training statistics"""
    with t.no_grad():
        for i, trainer in enumerate(trainers):
            z = act.clone()
            loss_result = trainer.loss(z, step=step, logging=True)
            
            # Handle both old and new return formats
            if hasattr(loss_result, 'per_doll'):
                _, _, f, losslog, per_doll_stats = loss_result
            else:
                _, _, f, losslog = loss_result
                per_doll_stats = {}

            # Overall L0
            l0 = (f != 0).float().sum(dim=-1).mean().item()

            # Extract key statistics for logging
            frac_var_exp = losslog.get('frac_variance_explained', 0.0)
            dead_feats = trainer.dead_features if hasattr(trainer, 'dead_features') else 0
            auxk_loss = losslog.get('auxk_loss', 0.0)
            total_loss = losslog['loss']
            l2_loss = losslog['l2_loss']

            if verbose:
                print(f"\nStep {step}: L0={l0:.1f}, Loss={total_loss:.4f}, "
                      f"Var_Exp={frac_var_exp:.3f}, Dead={dead_feats}, AuxK={auxk_loss:.4f}")
                
                # Print per-doll statistics
                if per_doll_stats:
                    print("  Per-Doll Stats:")
                    for doll_name, stats in per_doll_stats.items():
                        doll_size = doll_name.split('_')[1]
                        print(f"    {doll_size:>5} features: "
                              f"L0={stats['l0']:6.1f}, "
                              f"Loss={stats['l2_loss']:6.4f}, "
                              f"Var_Exp={stats['var_explained']:5.3f}, "
                              f"Group_L2={stats['group_l2']:6.4f}")

            # Log to wandb (either direct or via multiprocess queue)
            should_log_wandb = (
                (log_queues is not None and i < len(log_queues)) or  # Multiprocess logging
                (log_queues is None and WANDB_AVAILABLE and wandb.run is not None)  # Direct logging
            )
            
            if should_log_wandb:
                # Aggregate training metrics
                wandb_log = {
                    "step": step,
                    
                    # Primary Training Metrics
                    "training/total_loss": total_loss,
                    "training/l2_loss": l2_loss, 
                    "training/auxk_loss": auxk_loss,
                    "training/learning_rate": trainer.optimizer.param_groups[0]['lr'],
                    
                    # Sparsity and Feature Usage
                    "sparsity/l0_overall": l0,
                    "sparsity/dead_features_count": dead_feats,
                    "sparsity/dead_features_percentage": dead_feats / trainer.ae.dict_size * 100,
                    "sparsity/target_k": trainer.k,
                    "sparsity/sparsity_ratio": l0 / trainer.ae.dict_size,
                    
                    # Reconstruction Quality  
                    "reconstruction/variance_explained": frac_var_exp,
                    "reconstruction/variance_unexplained": 1.0 - frac_var_exp,
                }
                
                # Per-doll statistics (performance across nested dictionary sizes)
                if per_doll_stats:
                    nested_sizes = []
                    doll_l0s = []
                    doll_losses = []
                    doll_var_exps = []
                    group_l2s = []
                    
                    for doll_name, stats in per_doll_stats.items():
                        doll_size = int(doll_name.split('_')[1])
                        nested_sizes.append(doll_size)
                        doll_l0s.append(stats['l0'])
                        doll_losses.append(stats['l2_loss'])
                        doll_var_exps.append(stats['var_explained'])
                        group_l2s.append(stats['group_l2'])
                        
                        # Individual doll metrics
                        wandb_log.update({
                            f"doll_performance/l0_doll_{doll_size}": stats['l0'],
                            f"doll_performance/loss_doll_{doll_size}": stats['l2_loss'],
                            f"doll_performance/var_explained_doll_{doll_size}": stats['var_explained'],
                            f"doll_performance/group_l2_doll_{doll_size}": stats['group_l2'],
                            f"doll_performance/efficiency_doll_{doll_size}": stats['var_explained'] / (stats['l0'] + 1e-8),  # Var explained per active feature
                        })
                    
                    # Create comparison plots showing nested performance
                    if len(nested_sizes) > 1 and WANDB_AVAILABLE:
                        try:
                            # Variance explained vs dictionary size (main quality metric)
                            wandb_log["plots/variance_vs_dict_size"] = wandb.plot.line_series(
                                xs=nested_sizes,
                                ys=[doll_var_exps],
                                keys=["Variance Explained"],
                                title="Reconstruction Quality vs Dictionary Size",
                                xname="Dictionary Size (# Features)"
                            )
                            
                            # L0 sparsity vs dictionary size
                            wandb_log["plots/l0_vs_dict_size"] = wandb.plot.line_series(
                                xs=nested_sizes,
                                ys=[doll_l0s],
                                keys=["L0 Sparsity"],
                                title="Feature Usage vs Dictionary Size", 
                                xname="Dictionary Size (# Features)"
                            )
                            
                            # Loss vs dictionary size (should decrease)
                            wandb_log["plots/loss_vs_dict_size"] = wandb.plot.line_series(
                                xs=nested_sizes,
                                ys=[doll_losses],
                                keys=["L2 Loss"],
                                title="Reconstruction Loss vs Dictionary Size",
                                xname="Dictionary Size (# Features)"
                            )
                            
                            # Feature efficiency (variance explained per active feature)
                            efficiencies = [var_exp / (l0 + 1e-8) for var_exp, l0 in zip(doll_var_exps, doll_l0s)]
                            wandb_log["plots/efficiency_vs_dict_size"] = wandb.plot.line_series(
                                xs=nested_sizes,
                                ys=[efficiencies],
                                keys=["Variance per Feature"],
                                title="Feature Efficiency vs Dictionary Size",
                                xname="Dictionary Size (# Features)"
                            )
                        except Exception as e:
                            # Skip plots if there's an issue (multiprocess wandb might not support plots)
                            if verbose:
                                print(f"Warning: Could not create wandb plots: {e}")
                
                # Send to wandb (multiprocess or direct)
                if log_queues is not None and i < len(log_queues):
                    # Multiprocess logging via queue
                    log_queues[i].put(wandb_log)
                elif WANDB_AVAILABLE and wandb.run is not None:
                    # Direct logging (fallback when multiprocess is disabled)
                    wandb.log(wandb_log)

            trainer_log = trainer.get_logging_parameters()
            for name, value in trainer_log.items():
                if isinstance(value, t.Tensor):
                    value = value.cpu().item()
