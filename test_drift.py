"""
Test script to verify drift injection is working correctly
"""

import torch
import numpy as np
import sys
sys.path.insert(0, '/home/claude/fedalert_experiments')

from core import (
    FederatedDataLoader, DriftInjector, DriftType, DriftConfig,
    create_model
)

def test_drift_injection():
    """Test that drift injection actually modifies the data"""
    print("="*60)
    print("DRIFT INJECTION TEST")
    print("="*60)
    
    # Create data loader
    print("\n1. Loading CIFAR-10 data...")
    data_loader = FederatedDataLoader(
        dataset_name='CIFAR10',
        num_clients=10,
        partition_type='dirichlet',
        dirichlet_alpha=0.5,
        batch_size=32,
        seed=42
    )
    
    # Get sample from client 0 before drift
    client_0_loader = data_loader.client_data[0]
    X_before, Y_before = next(iter(client_0_loader))
    
    print(f"   Client 0 data shape: {X_before.shape}")
    print(f"   Sample pixel values (before): min={X_before.min():.3f}, max={X_before.max():.3f}")
    
    # Create drift injector
    drift_injector = DriftInjector(num_classes=10, seed=42)
    
    # Create drift config
    drift_config = DriftConfig(
        drift_type=DriftType.VIRTUAL,
        drift_round=50,
        drift_magnitude=1.0,  # Full rotation
        affected_fraction=1.0
    )
    
    # Apply drift
    print("\n2. Applying virtual drift (rotation)...")
    drifted_loader = drift_injector.inject_drift(
        data_loader=client_0_loader,
        client_id=0,
        current_round=50,  # At drift round
        drift_config=drift_config,
        batch_size=32
    )
    
    # Get sample after drift
    X_after, Y_after = next(iter(drifted_loader))
    
    print(f"   Drifted data shape: {X_after.shape}")
    print(f"   Sample pixel values (after): min={X_after.min():.3f}, max={X_after.max():.3f}")
    
    # Check if data actually changed
    # Reload original data for comparison
    X_original, Y_original = data_loader.extract_client_data(0)
    X_original = X_original[:32]  # First batch
    
    # The data should be different due to rotation
    diff = (X_before - X_after).abs().mean()
    print(f"\n3. Mean absolute difference: {diff:.4f}")
    
    if diff > 0.1:
        print("   ✓ Data was modified (drift applied)")
    else:
        print("   ✗ WARNING: Data appears unchanged!")
    
    # Test model accuracy before/after drift
    print("\n4. Testing model accuracy on drifted vs original data...")
    model = create_model('CIFAR10', 'simple_cnn_nobn', num_classes=10)
    model.eval()
    
    with torch.no_grad():
        # Original data
        out_orig = model(X_before)
        pred_orig = out_orig.argmax(1)
        
        # Drifted data
        out_drift = model(X_after)
        pred_drift = out_drift.argmax(1)
        
        # Check if predictions changed
        same_preds = (pred_orig == pred_drift).float().mean()
        print(f"   Predictions unchanged: {same_preds*100:.1f}%")
        
        if same_preds < 0.9:
            print("   ✓ Model predictions changed after drift")
        else:
            print("   ⚠ Model predictions mostly unchanged (rotation might not affect untrained model)")
    
    # Visual verification - save sample images
    print("\n5. Saving sample images for visual verification...")
    import matplotlib.pyplot as plt
    
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    
    # Denormalize for visualization
    mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1)
    std = torch.tensor([0.2470, 0.2435, 0.2616]).view(3, 1, 1)
    
    for i in range(4):
        # Original
        img_orig = X_before[i] * std + mean
        img_orig = img_orig.permute(1, 2, 0).numpy()
        img_orig = np.clip(img_orig, 0, 1)
        axes[0, i].imshow(img_orig)
        axes[0, i].set_title(f'Original (label={Y_before[i].item()})')
        axes[0, i].axis('off')
        
        # Drifted
        img_drift = X_after[i] * std + mean
        img_drift = img_drift.permute(1, 2, 0).numpy()
        img_drift = np.clip(img_drift, 0, 1)
        axes[1, i].imshow(img_drift)
        axes[1, i].set_title(f'Drifted (label={Y_after[i].item()})')
        axes[1, i].axis('off')
    
    plt.tight_layout()
    plt.savefig('/mnt/user-data/outputs/drift_verification.png', dpi=150)
    print("   Saved to /mnt/user-data/outputs/drift_verification.png")
    
    print("\n" + "="*60)
    print("TEST COMPLETE")
    print("="*60)


if __name__ == "__main__":
    test_drift_injection()
