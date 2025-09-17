#!/usr/bin/env python3
"""
Example script showing how to load and use a trained Matryoshka SAE.

This demonstrates the newly added from_pretrained() method for model loading.
"""
import torch as t
from simple_trainer import MatryoshkaBatchTopKSAE

def load_and_evaluate_msae():
    """
    Load a pretrained MSAE and demonstrate its usage.
    """
    # Load the trained model
    model_path = "./outputs/msae_qwen3_4b_layer24/ae.pt"
    device = "cuda" if t.cuda.is_available() else "cpu"
    
    # Load using the from_pretrained class method
    msae = MatryoshkaBatchTopKSAE.from_pretrained(
        model_path,
        device=device
    )
    
    print(f"Loaded MSAE with:")
    print(f"  - Dictionary size: {msae.dict_size}")
    print(f"  - Activation dimension: {msae.activation_dim}")
    print(f"  - Sparsity (k): {msae.k.item()}")
    print(f"  - Group sizes: {msae.group_sizes.tolist()}")
    print(f"  - Nested dictionary sizes: {msae.group_indices}")
    
    # Example: Process some activations
    batch_size = 32
    test_activations = t.randn(batch_size, msae.activation_dim, device=device)
    
    # Encode activations to sparse features
    with t.no_grad():
        features = msae.encode(test_activations, use_threshold=True)
        l0_sparsity = (features > 0).float().sum(dim=-1).mean()
        print(f"\nAverage L0 sparsity: {l0_sparsity:.1f}")
        
        # Decode back to reconstructions
        reconstructions = msae.decode(features)
        
        # Compute reconstruction error
        mse = t.mean((test_activations - reconstructions) ** 2)
        print(f"Reconstruction MSE: {mse:.6f}")
        
        # Analyze per-doll performance
        print("\nPer-doll reconstruction quality:")
        W_dec = msae.W_dec
        b_dec = msae.b_dec
        
        current_recon = b_dec.clone()
        group_start = 0
        
        for i, group_size in enumerate(msae.group_sizes):
            group_end = group_start + group_size
            nested_size = msae.group_indices[i+1]
            
            # Add this group's contribution
            group_features = features[:, group_start:group_end]
            group_decoder = W_dec[group_start:group_end, :]
            current_recon = current_recon + group_features @ group_decoder
            
            # Measure quality at this nested size
            doll_mse = t.mean((test_activations - current_recon) ** 2)
            doll_l0 = (features[:, :nested_size] > 0).float().sum(dim=-1).mean()
            
            print(f"  {nested_size:5d} features: L0={doll_l0:6.1f}, MSE={doll_mse:.6f}")
            
            group_start = group_end


if __name__ == "__main__":
    load_and_evaluate_msae()
