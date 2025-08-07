#!/usr/bin/env python3
"""
Setup script for Facial Emotion Classification with Vision Mamba
"""

import subprocess
import sys
import os
from pathlib import Path

def run_command(command, description):
    """Run a command and handle errors."""
    print(f"🔧 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed: {e}")
        print(f"Error output: {e.stderr}")
        return False

def check_python_version():
    """Check if Python version is compatible."""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print(f"❌ Python 3.8+ required, but found Python {version.major}.{version.minor}")
        return False
    print(f"✅ Python {version.major}.{version.minor} is compatible")
    return True

def install_dependencies():
    """Install required dependencies."""
    print("\n📦 Installing dependencies...")
    
    # Core dependencies
    dependencies = [
        "torch",
        "torchvision", 
        "timm",
        "Pillow",
        "numpy",
        "mlflow",
        "einops",
        "transformers",
        "scipy"
    ]
    
    for dep in dependencies:
        if not run_command(f"pip install {dep}", f"Installing {dep}"):
            return False
    
    # Special handling for mamba-ssm
    print("🐍 Installing mamba-ssm...")
    if not run_command("pip install mamba-ssm", "Installing mamba-ssm"):
        print("⚠️  Trying alternative mamba-ssm installation...")
        if not run_command("pip install git+https://github.com/state-spaces/mamba.git", "Installing mamba-ssm from git"):
            print("❌ Failed to install mamba-ssm. You may need to install it manually.")
            return False
    
    # causal-conv1d
    if not run_command("pip install causal-conv1d", "Installing causal-conv1d"):
        print("⚠️  causal-conv1d installation failed, but this may be optional")
    
    return True

def test_imports():
    """Test if all required modules can be imported."""
    print("\n🧪 Testing imports...")
    
    test_modules = [
        ("torch", "PyTorch"),
        ("torchvision", "TorchVision"),
        ("timm", "TIMM"),
        ("PIL", "Pillow"),
        ("numpy", "NumPy"),
        ("mlflow", "MLflow"),
        ("einops", "Einops"),
        ("transformers", "Transformers"),
    ]
    
    all_good = True
    for module, name in test_modules:
        try:
            __import__(module)
            print(f"✅ {name} imported successfully")
        except ImportError as e:
            print(f"❌ Failed to import {name}: {e}")
            all_good = False
    
    # Test mamba-ssm separately as it might not be available on all systems
    try:
        import mamba_ssm
        print("✅ Mamba-SSM imported successfully")
    except ImportError as e:
        print(f"⚠️  Mamba-SSM import failed: {e}")
        print("   This may affect model performance but the system should still work")
    
    return all_good

def check_dataset_structure():
    """Check if dataset structure is correct."""
    print("\n📁 Checking dataset structure...")
    
    dataset_path = "./Downloads/Data/Data"
    if not os.path.exists(dataset_path):
        print(f"⚠️  Dataset not found at {dataset_path}")
        print("   Please organize your dataset according to the structure in README_FACIAL_EMOTION.md")
        return False
    
    required_dirs = ["RGB", "Thermal", "RgbAug", "ThermalAug"]
    missing_dirs = []
    
    for dir_name in required_dirs:
        dir_path = os.path.join(dataset_path, dir_name)
        if os.path.exists(dir_path):
            print(f"✅ Found {dir_name} directory")
        else:
            print(f"❌ Missing {dir_name} directory")
            missing_dirs.append(dir_name)
    
    if missing_dirs:
        print(f"⚠️  Missing directories: {missing_dirs}")
        return False
    
    print("✅ Dataset structure looks good")
    return True

def main():
    """Main setup function."""
    print("🚀 Facial Emotion Classification Setup")
    print("=" * 50)
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Install dependencies
    if not install_dependencies():
        print("\n❌ Dependency installation failed!")
        print("Please check the error messages above and install missing packages manually.")
        sys.exit(1)
    
    # Test imports
    if not test_imports():
        print("\n⚠️  Some imports failed. The system may still work, but performance could be affected.")
    
    # Check dataset
    dataset_ok = check_dataset_structure()
    
    print("\n" + "=" * 50)
    print("🎉 Setup completed!")
    print("\n📝 Next steps:")
    print("1. Verify your dataset structure (see README_FACIAL_EMOTION.md)")
    print("2. Test dataset loading: python test_dataset.py")
    print("3. Start training: python train_facial_emotion.py --help")
    
    if not dataset_ok:
        print("\n⚠️  Note: Dataset structure needs to be fixed before training")
    
    print("\n📖 For detailed instructions, see SETUP_GUIDE.md")

if __name__ == "__main__":
    main()