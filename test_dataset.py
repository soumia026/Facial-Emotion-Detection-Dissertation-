#!/usr/bin/env python3
"""
Test script to verify dataset loading works correctly.
"""

import os
import sys
import torch
from datasets import FacialEmotionDataset, build_transform

def test_dataset_loading():
    """Test dataset loading for different modalities and splits."""
    
    # Update this path to your dataset location
    dataset_path = "./dataset"  # Change this to your actual dataset path
    
    if not os.path.exists(dataset_path):
        print(f"❌ Dataset path {dataset_path} does not exist!")
        print(f"Please update the dataset_path variable in this script.")
        return False
    
    print(f"✅ Dataset path found: {dataset_path}")
    
    # Create a simple transform for testing
    class SimpleArgs:
        input_size = 224
        color_jitter = 0.3
        aa = 'rand-m9-mstd0.5-inc1'
        train_interpolation = 'bicubic'
        reprob = 0.25
        remode = 'pixel'
        recount = 1
        eval_crop_ratio = 0.875
    
    args = SimpleArgs()
    transform = build_transform(is_train=True, args=args)
    
    # Test different modalities and splits
    test_configs = [
        {'modality': 'rgb', 'fusion_type': 'late', 'split': 'train'},
        {'modality': 'thermal', 'fusion_type': 'late', 'split': 'train'},
        {'modality': 'combined', 'fusion_type': 'early', 'split': 'train'},
        {'modality': 'combined', 'fusion_type': 'late', 'split': 'train'},
        {'modality': 'rgb', 'fusion_type': 'late', 'split': 'test'},
        {'modality': 'thermal', 'fusion_type': 'late', 'split': 'test'},
        {'modality': 'combined', 'fusion_type': 'early', 'split': 'test'},
        {'modality': 'combined', 'fusion_type': 'late', 'split': 'test'},
    ]
    
    for config in test_configs:
        print(f"\n🧪 Testing: {config['modality']} + {config['fusion_type']} fusion + {config['split']} split")
        
        try:
            dataset = FacialEmotionDataset(
                root_dir=dataset_path,
                modality=config['modality'],
                fusion_type=config['fusion_type'],
                transform=transform,
                split=config['split']
            )
            
            print(f"   ✅ Dataset loaded successfully")
            print(f"   📊 Number of samples: {len(dataset)}")
            
            # Test loading a few samples
            if len(dataset) > 0:
                for i in range(min(3, len(dataset))):
                    try:
                        sample = dataset[i]
                        if config['modality'] == 'combined' and config['fusion_type'] == 'late':
                            rgb_img, thermal_img = sample[0]
                            label = sample[1]
                            print(f"   📸 Sample {i}: RGB shape {rgb_img.shape}, Thermal shape {thermal_img.shape}, Label {label}")
                        else:
                            img, label = sample
                            print(f"   📸 Sample {i}: Image shape {img.shape}, Label {label}")
                    except Exception as e:
                        print(f"   ❌ Error loading sample {i}: {e}")
                        return False
            else:
                print(f"   ⚠️  No samples found in dataset")
                
        except Exception as e:
            print(f"   ❌ Error loading dataset: {e}")
            return False
    
    print(f"\n🎉 All dataset tests passed!")
    return True

def test_data_loader():
    """Test data loader functionality."""
    from torch.utils.data import DataLoader
    
    dataset_path = "./dataset"  # Change this to your actual dataset path
    
    if not os.path.exists(dataset_path):
        print(f"❌ Dataset path {dataset_path} does not exist!")
        return False
    
    transform = build_transform(is_train=True, args=args)
    
    # Test with RGB modality
    dataset = FacialEmotionDataset(
        root_dir=dataset_path,
        modality='rgb',
        fusion_type='late',
        transform=transform,
        split='train'
    )
    
    if len(dataset) == 0:
        print("❌ No samples in dataset")
        return False
    
    # Create data loader
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=0)
    
    print(f"🧪 Testing DataLoader with batch_size=4")
    
    try:
        for batch_idx, (images, labels) in enumerate(dataloader):
            print(f"   📦 Batch {batch_idx}: Images shape {images.shape}, Labels shape {labels.shape}")
            print(f"   🏷️  Labels: {labels.tolist()}")
            
            if batch_idx >= 2:  # Test first 3 batches
                break
                
        print(f"   ✅ DataLoader working correctly")
        
    except Exception as e:
        print(f"   ❌ Error in DataLoader: {e}")
        return False
    
    return True

def main():
    """Main test function."""
    print("=== Facial Emotion Dataset Test ===\n")
    
    # Test dataset loading
    print("1. Testing dataset loading...")
    if not test_dataset_loading():
        print("❌ Dataset loading tests failed!")
        return
    
    # Test data loader
    print("\n2. Testing DataLoader...")
    if not test_data_loader():
        print("❌ DataLoader tests failed!")
        return
    
    print("\n🎉 All tests passed! Your dataset is ready for training.")
    print("\n📝 Next steps:")
    print("1. Update the dataset path in train_facial_emotion.py")
    print("2. Run training with your preferred modality")
    print("3. Monitor training progress")

if __name__ == "__main__":
    main() 