# 🚀 Setup Guide for Facial Emotion Classification with Vision Mamba

This guide will help you set up and run the facial emotion classification project successfully.

## 📋 Prerequisites

- **Python**: 3.8 or higher
- **CUDA**: Compatible GPU with CUDA support (recommended)
- **Memory**: At least 8GB RAM (16GB+ recommended for larger models)

## 🔧 Installation Steps

### 1. Clone and Navigate to Project
```bash
cd Vision-Mamba-CIFAR10
```

### 2. Create Virtual Environment (Recommended)
```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On Linux/Mac:
source venv/bin/activate
```

### 3. Install Dependencies
```bash
# Install all required packages
pip install -r vim_requirements.txt
```

### 4. Install Additional Dependencies (if needed)
```bash
# If you encounter import errors, install these manually:
pip install einops
pip install transformers
pip install scipy
```

## 📁 Dataset Preparation

### 1. Verify Dataset Structure
Your dataset should be organized as follows:
```
Downloads/Data/Data/
├── RGB/                    # Original RGB images (for testing)
│   ├── T_Angry_1_IRIS_clahe.jpg
│   ├── T_Surprised_4_IRIS_clahe.jpg
│   └── ...
├── Thermal/                # Original thermal images (for testing)
│   ├── T_Angry_1_IRIS_clahe.jpg
│   ├── T_Surprised_4_IRIS_clahe.jpg
│   └── ...
├── RgbAug/                 # Augmented RGB images (for training/validation)
│   ├── T_Angry_1_IRIS_clahe.jpg
│   ├── T_Surprised_4_IRIS_clahe.jpg
│   └── ...
└── ThermalAug/             # Augmented thermal images (for training/validation)
    ├── T_Angry_1_IRIS_clahe.jpg
    ├── T_Surprised_4_IRIS_clahe.jpg
    └── ...
```

### 2. Test Dataset Loading
```bash
# Update the dataset path in test_dataset.py, then run:
python test_dataset.py
```

## 🧪 Quick Test

### 1. Test Dataset Structure
```bash
python example_usage.py
```

### 2. Test Model Import
```bash
python -c "import models_multimodal; print('✅ Models imported successfully')"
```

### 3. Test Dataset Loading
```bash
python test_dataset.py
```

## 🚀 Training

### 1. RGB Only Training
```bash
python train_facial_emotion.py \
    --data-path ./Downloads/Data/Data \
    --modality rgb \
    --model vim_tiny_patch16_224_facial_emotion_rgb \
    --batch-size 32 \
    --epochs 100 \
    --lr 1e-4 \
    --output_dir ./outputs/rgb_only
```

### 2. Thermal Only Training
```bash
python train_facial_emotion.py \
    --data-path ./Downloads/Data/Data \
    --modality thermal \
    --model vim_tiny_patch16_224_facial_emotion_thermal \
    --batch-size 32 \
    --epochs 100 \
    --lr 1e-4 \
    --output_dir ./outputs/thermal_only
```

### 3. Combined Early Fusion Training
```bash
python train_facial_emotion.py \
    --data-path ./Downloads/Data/Data \
    --modality combined \
    --fusion-type early \
    --model vim_tiny_patch16_224_facial_emotion_combined_early \
    --batch-size 32 \
    --epochs 100 \
    --lr 1e-4 \
    --output_dir ./outputs/combined_early
```

### 4. Combined Late Fusion Training
```bash
python train_facial_emotion.py \
    --data-path ./Downloads/Data/Data \
    --modality combined \
    --fusion-type late \
    --model vim_tiny_patch16_224_facial_emotion_combined_late \
    --batch-size 32 \
    --epochs 100 \
    --lr 1e-4 \
    --output_dir ./outputs/combined_late
```

## ⚠️ Common Issues and Solutions

### 1. Import Errors

**Problem**: `ModuleNotFoundError: No module named 'mamba_ssm'`
**Solution**: 
```bash
pip install mamba-ssm
# or
pip install git+https://github.com/state-spaces/mamba.git
```

**Problem**: `ModuleNotFoundError: No module named 'causal_conv1d'`
**Solution**: 
```bash
pip install causal-conv1d
```

### 2. CUDA Issues

**Problem**: `RuntimeError: CUDA out of memory`
**Solution**: 
- Reduce batch size: `--batch-size 16` or `--batch-size 8`
- Use gradient accumulation
- Use smaller model: Use `tiny` instead of `small` models

**Problem**: `CUDA not available`
**Solution**: 
- Add `--device cpu` to training command
- Reduce batch size when using CPU

### 3. Dataset Issues

**Problem**: `No samples found in dataset`
**Solution**: 
- Check dataset path is correct
- Verify image filenames follow pattern: `T_<Emotion>_<ID>_IRIS_clahe.jpg`
- Ensure RGB and thermal images have matching filenames

**Problem**: `Warning: No corresponding thermal image found`
**Solution**: 
- Check that RGB and thermal folders have matching filenames
- Verify file extensions are consistent (.jpg, .jpeg, .png)

### 4. Memory Issues

**Problem**: `RuntimeError: DataLoader worker killed`
**Solution**: 
- Reduce `--num_workers` (try 2 or 0)
- Reduce batch size
- On Windows, set `--num_workers 0`

### 5. Training Issues

**Problem**: Loss not decreasing
**Solution**: 
- Try different learning rates: `--lr 5e-4` or `--lr 2e-4`
- Check data normalization
- Verify labels are correct

**Problem**: Training very slow
**Solution**: 
- Use GPU if available
- Increase batch size if memory allows
- Reduce image resolution if needed

## 📊 Monitoring Training

### 1. Check Training Progress
```bash
# Check output directory for logs
ls -la ./outputs/rgb_only/

# View training log
tail -f ./outputs/rgb_only/log.txt
```

### 2. MLflow Tracking
The training automatically logs to MLflow. You can view the results by:
```bash
mlflow ui
```
Then open http://localhost:5000 in your browser.

## 🔍 Evaluation

### Evaluate Trained Model
```bash
python train_facial_emotion.py \
    --data-path ./Downloads/Data/Data \
    --modality rgb \
    --model vim_tiny_patch16_224_facial_emotion_rgb \
    --resume ./outputs/rgb_only/best_checkpoint.pth \
    --eval
```

## 💡 Tips for Success

1. **Start Small**: Begin with RGB-only model and small batch size
2. **Monitor Memory**: Use `nvidia-smi` to monitor GPU memory usage
3. **Save Frequently**: Training saves checkpoints automatically
4. **Compare Models**: Train all modalities to compare performance
5. **Adjust Hyperparameters**: Learning rate and batch size are crucial

## 📞 Support

If you encounter issues:
1. Check this guide first
2. Verify all dependencies are installed
3. Test with smaller datasets/models first
4. Check GPU/CPU compatibility

## 🎯 Expected Performance

Typical training times (approximate):
- **RGB Only**: ~2-3 hours (100 epochs, tiny model, GPU)
- **Thermal Only**: ~2-3 hours (100 epochs, tiny model, GPU)
- **Combined Early**: ~3-4 hours (100 epochs, tiny model, GPU)
- **Combined Late**: ~4-5 hours (100 epochs, tiny model, GPU)

Performance may vary based on:
- Hardware (GPU vs CPU)
- Dataset size
- Model size (tiny vs small)
- Batch size

Good luck with your facial emotion classification research! 🚀