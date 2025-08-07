#!/usr/bin/env python3
"""
Example usage of the facial emotion classification system.
This script demonstrates how to train models for different modalities.
"""

import subprocess
import sys
import os
import glob
import re
from pathlib import Path

def run_training_example():
    """Example of how to train models for different modalities."""
    
    # Base command template
    base_cmd = [
        "python", "train_facial_emotion.py",
        "--data-path", "./dataset",  # Update this to your dataset path
        "--batch-size", "16",  # Reduced for example
        "--epochs", "10",  # Reduced for example
        "--lr", "1e-4",
        "--num_workers", "2"
    ]
    
    # Example 1: RGB Only
    print("=== Training RGB Only Model ===")
    rgb_cmd = base_cmd + [
        "--modality", "rgb",
        "--model", "vim_tiny_patch16_224_facial_emotion_rgb",
        "--output_dir", "./outputs/rgb_only"
    ]
    print("Command:", " ".join(rgb_cmd))
    # Uncomment to run: subprocess.run(rgb_cmd)
    
    # Example 2: Thermal Only
    print("\n=== Training Thermal Only Model ===")
    thermal_cmd = base_cmd + [
        "--modality", "thermal",
        "--model", "vim_tiny_patch16_224_facial_emotion_thermal",
        "--output_dir", "./outputs/thermal_only"
    ]
    print("Command:", " ".join(thermal_cmd))
    # Uncomment to run: subprocess.run(thermal_cmd)
    
    # Example 3: Combined with Early Fusion
    print("\n=== Training Combined Model with Early Fusion ===")
    early_cmd = base_cmd + [
        "--modality", "combined",
        "--fusion-type", "early",
        "--model", "vim_tiny_patch16_224_facial_emotion_combined_early",
        "--output_dir", "./outputs/combined_early"
    ]
    print("Command:", " ".join(early_cmd))
    # Uncomment to run: subprocess.run(early_cmd)
    
    # Example 4: Combined with Late Fusion
    print("\n=== Training Combined Model with Late Fusion ===")
    late_cmd = base_cmd + [
        "--modality", "combined",
        "--fusion-type", "late",
        "--model", "vim_tiny_patch16_224_facial_emotion_combined_late",
        "--output_dir", "./outputs/combined_late"
    ]
    print("Command:", " ".join(late_cmd))
    # Uncomment to run: subprocess.run(late_cmd)

def check_dataset_structure():
    """Check if the dataset structure is correct."""
    dataset_path = "./dataset"  # Update this to your dataset path
    
    if not os.path.exists(dataset_path):
        print(f"❌ Dataset path {dataset_path} does not exist!")
        return False
    
    # Check all required directories
    required_dirs = ['RGB', 'Thermal', 'RgbAug', 'ThermalAug']
    for dir_name in required_dirs:
        dir_path = os.path.join(dataset_path, dir_name)
        if not os.path.exists(dir_path):
            print(f"❌ {dir_name} directory not found at {dir_path}")
            return False
        print(f"✅ Found {dir_name} directory")
    
    # Check for image files in each directory
    for dir_name in required_dirs:
        dir_path = os.path.join(dataset_path, dir_name)
        image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png']:
            image_files.extend(glob.glob(os.path.join(dir_path, ext)))
        
        if not image_files:
            print(f"❌ No images found in {dir_name}")
            return False
        
        print(f"✅ {dir_name}: {len(image_files)} images found")
        
        # Check filename pattern for a few files
        sample_files = image_files[:5]
        for file_path in sample_files:
            filename = os.path.basename(file_path)
            if not re.match(r'T_\w+_\d+_IRIS_clahe\.(jpg|jpeg|png)', filename):
                print(f"❌ Invalid filename pattern in {dir_name}: {filename}")
                return False
        
        print(f"✅ {dir_name}: Filename pattern is correct")
    
    # Check for matching files between RGB and Thermal, and RgbAug and ThermalAug
    rgb_files = set([os.path.basename(f) for f in glob.glob(os.path.join(dataset_path, 'RGB', '*.jpg'))])
    thermal_files = set([os.path.basename(f) for f in glob.glob(os.path.join(dataset_path, 'Thermal', '*.jpg'))])
    rgb_aug_files = set([os.path.basename(f) for f in glob.glob(os.path.join(dataset_path, 'RgbAug', '*.jpg'))])
    thermal_aug_files = set([os.path.basename(f) for f in glob.glob(os.path.join(dataset_path, 'ThermalAug', '*.jpg'))])
    
    # Check original data matching
    original_matching = rgb_files.intersection(thermal_files)
    if not original_matching:
        print("❌ No matching filenames found between RGB and Thermal")
        return False
    print(f"✅ Original data: {len(original_matching)} matching pairs")
    
    # Check augmented data matching
    augmented_matching = rgb_aug_files.intersection(thermal_aug_files)
    if not augmented_matching:
        print("❌ No matching filenames found between RgbAug and ThermalAug")
        return False
    print(f"✅ Augmented data: {len(augmented_matching)} matching pairs")
    
    print("✅ Dataset structure is correct!")
    return True

def create_example_dataset_structure():
    """Create an example dataset structure for testing."""
    dataset_path = "./example_dataset"
    
    # Create directory structure
    modalities = ['RGB', 'Thermal', 'RgbAug', 'ThermalAug']
    emotions = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprised', 'Neutral']
    
    for modality in modalities:
        modality_path = os.path.join(dataset_path, modality)
        os.makedirs(modality_path, exist_ok=True)
        
        # Create dummy files with proper naming pattern
        for emotion in emotions:
            for i in range(5):  # 5 example images per emotion
                filename = f"T_{emotion}_{i+1}_IRIS_clahe.jpg"
                filepath = os.path.join(modality_path, filename)
                
                # Create a dummy file (you would replace this with actual images)
                with open(filepath, 'w') as f:
                    f.write(f"# This is a dummy file for {emotion} {modality} image {i+1}")
    
    print(f"✅ Created example dataset structure at {dataset_path}")
    print("⚠️  Replace the dummy files with actual RGB and thermal images!")
    print("📁 Structure created:")
    print("   - RGB/ (original images for testing)")
    print("   - Thermal/ (original images for testing)")
    print("   - RgbAug/ (augmented images for training)")
    print("   - ThermalAug/ (augmented images for training)")

def main():
    """Main function to demonstrate usage."""
    print("=== Facial Emotion Classification Example Usage ===\n")
    
    # Check dataset structure
    print("1. Checking dataset structure...")
    if not check_dataset_structure():
        print("\nWould you like to create an example dataset structure? (y/n)")
        response = input().lower()
        if response == 'y':
            create_example_dataset_structure()
            print("\nPlease replace the dummy files with actual RGB and thermal images.")
            print("Then update the dataset path in the training commands below.")
        return
    
    # Show training examples
    print("\n2. Training examples...")
    run_training_example()
    
    print("\n=== Usage Instructions ===")
    print("1. Update the dataset path in the commands above")
    print("2. Uncomment the subprocess.run() calls to actually run the training")
    print("3. Adjust batch size and epochs based on your hardware")
    print("4. Monitor training progress in the output directories")
    
    print("\n=== Quick Start ===")
    print("To train a RGB-only model:")
    print("python train_facial_emotion.py --data-path ./dataset --modality rgb --model vim_tiny_patch16_224_facial_emotion_rgb --batch-size 32 --epochs 100 --lr 1e-4 --output_dir ./outputs/rgb_only")

if __name__ == "__main__":
    main() 