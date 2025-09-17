#!/usr/bin/env python3
"""
Test script to verify the new activation normalization and multiprocess wandb features.
"""
import torch as t
import numpy as np
from simple_training import get_activation_normalization_factor, trainSAE
from simple_trainer import MatryoshkaBatchTopKTrainer

def test_activation_normalization():
    """Test activation normalization feature."""
    print("🧪 Testing activation normalization...")
    
    # Create mock data iterator
    batch_size = 32
    activation_dim = 256
    
    def mock_data_gen():
        for i in range(10):
            # Generate activations with varying scales
            scale = 0.5 + i * 0.1  # Scale from 0.5 to 1.4
            batch = t.randn(batch_size, activation_dim) * scale
            yield batch
    
    # Test normalization factor computation
    try:
        norm_factor = get_activation_normalization_factor(mock_data_gen(), steps=5)
        print(f"✓ Normalization factor computed: {norm_factor:.4f}")
        
        # Verify it's reasonable (should be around 1.0 for our test data)
        assert 0.5 < norm_factor < 2.0, f"Unexpected norm factor: {norm_factor}"
        print("✓ Normalization factor is in expected range")
        
    except Exception as e:
        print(f"❌ Activation normalization test failed: {e}")
        return False
    
    return True

def test_trainer_features():
    """Test that trainer has required methods for new features."""
    print("🧪 Testing trainer features...")
    
    try:
        # Test trainer creation
        trainer_config = {
            "steps": 100,
            "activation_dim": 256,
            "dict_size": 1024,
            "k": 10,
            "layer": 0,
            "lm_name": "test_model",
            "group_fractions": [0.25, 0.25, 0.25, 0.25],
            "device": "cpu",
        }
        
        trainer = MatryoshkaBatchTopKTrainer(**trainer_config)
        
        # Test scale_biases method
        original_enc_bias = trainer.ae.b_enc.clone()
        trainer.ae.scale_biases(2.0)
        
        # Verify scaling worked
        expected_enc_bias = original_enc_bias * 2.0
        assert t.allclose(trainer.ae.b_enc, expected_enc_bias), "scale_biases failed"
        print("✓ scale_biases method works correctly")
        
        # Test from_pretrained class method exists
        assert hasattr(trainer.ae.__class__, 'from_pretrained'), "from_pretrained method missing"
        print("✓ from_pretrained method available")
        
    except Exception as e:
        print(f"❌ Trainer features test failed: {e}")
        return False
    
    return True

def test_multiprocess_safe():
    """Test that multiprocess components are properly imported."""
    print("🧪 Testing multiprocess components...")
    
    try:
        import multiprocessing as mp
        from simple_training import wandb_process_worker
        
        # Test queue creation
        test_queue = mp.Queue()
        test_queue.put({"test": "data"})
        data = test_queue.get()
        assert data["test"] == "data", "Queue communication failed"
        print("✓ Multiprocessing queue works")
        
        # Test worker function exists
        assert callable(wandb_process_worker), "wandb_process_worker not callable"
        print("✓ Wandb worker function available")
        
    except Exception as e:
        print(f"❌ Multiprocess test failed: {e}")
        return False
    
    return True

def main():
    """Run all tests."""
    print("🚀 Testing new MSAE features...\n")
    
    tests = [
        ("Activation Normalization", test_activation_normalization),
        ("Trainer Features", test_trainer_features), 
        ("Multiprocess Components", test_multiprocess_safe),
    ]
    
    results = []
    for test_name, test_func in tests:
        print(f"\n{'='*50}")
        print(f"Testing: {test_name}")
        print('='*50)
        
        success = test_func()
        results.append((test_name, success))
        
        if success:
            print(f"✅ {test_name} - PASSED")
        else:
            print(f"❌ {test_name} - FAILED")
    
    print(f"\n{'='*50}")
    print("TEST SUMMARY")
    print('='*50)
    
    passed = sum(1 for _, success in results if success)
    total = len(results)
    
    for test_name, success in results:
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"{status} - {test_name}")
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! New features are ready to use.")
        return True
    else:
        print("⚠️  Some tests failed. Check implementation.")
        return False

if __name__ == "__main__":
    main()
