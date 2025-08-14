# Facial Emotion Classification with Vision Mamba

This project extends the Vision Mamba architecture for facial emotion classification using RGB and thermal image modalities. It supports three different modalities and fusion strategies for comprehensive emotion recognition.

## Overview

The system supports three modalities for facial emotion classification:

1. **RGB Only**: Uses only RGB images for emotion classification
2. **Thermal Only**: Uses only thermal images for emotion classification  
3. **Combined RGB+Thermal**: Uses both modalities with two fusion strategies:
   - **Early Fusion**: Concatenates RGB and thermal images along the channel dimension
   - **Late Fusion**: Processes RGB and thermal separately, then fuses features

## Dataset Structure

Your dataset should be organized as follows:

```
dataset/
├── RGB/                    # Original RGB images (for testing)
│   ├── T_Angry_1_IRIS_clahe.jpg
│   ├── T_Surprised_4_IRIS_clahe.jpg
│   ├── T_Happy_10_IRIS_clahe.jpg
│   └── ...
├── Thermal/                # Original thermal images (for testing)
│   ├── T_Angry_1_IRIS_clahe.jpg
│   ├── T_Surprised_4_IRIS_clahe.jpg
│   ├── T_Happy_10_IRIS_clahe.jpg
│   └── ...
├── RgbAug/                 # Augmented RGB images (for training/validation)
│   ├── T_Angry_1_IRIS_clahe.jpg
│   ├── T_Surprised_4_IRIS_clahe.jpg
│   ├── T_Happy_10_IRIS_clahe.jpg
│   └── ...
└── ThermalAug/             # Augmented thermal images (for training/validation)
    ├── T_Angry_1_IRIS_clahe.jpg
    ├── T_Surprised_4_IRIS_clahe.jpg
    ├── T_Happy_10_IRIS_clahe.jpg
    └── ...
```

**Important Notes**:
- **Training/Validation**: Uses augmented data (`RgbAug`, `ThermalAug`)
- **Testing**: Uses original data (`RGB`, `Thermal`) to ensure model hasn't seen the test data
- **Image Naming**: All images follow the pattern `T_<Emotion>_<ID>_IRIS_clahe.jpg`
- **Emotion Labels**: Extracted from filename (Angry, Disgust, Fear, Happy, Sad, Surprised, Neutral)
- **Matching Pairs**: RGB and thermal images must have identical filenames

## Emotion Classes

The system recognizes 7 emotion classes:
- Angry (0)
- Disgust (1) 
- Fear (2)
- Happy (3)
- Sad (4)
- Surprised (5)
- Neutral (6)

## Available Models

### Tiny Models (192 embedding dimension)
- `vim_tiny_patch16_224_facial_emotion_rgb` - RGB only
- `vim_tiny_patch16_224_facial_emotion_thermal` - Thermal only
- `vim_tiny_patch16_224_facial_emotion_combined_early` - Combined with early fusion
- `vim_tiny_patch16_224_facial_emotion_combined_late` - Combined with late fusion

### Small Models (384 embedding dimension)
- `vim_small_patch16_224_facial_emotion_rgb` - RGB only
- `vim_small_patch16_224_facial_emotion_thermal` - Thermal only
- `vim_small_patch16_224_facial_emotion_combined_early` - Combined with early fusion
- `vim_small_patch16_224_facial_emotion_combined_late` - Combined with late fusion

## Training

### Basic Training Command

```bash
python train_facial_emotion.py \
    --data-path /path/to/your/dataset \
    --modality rgb \
    --model vim_tiny_patch16_224_facial_emotion_rgb \
    --batch-size 32 \
    --epochs 100 \
    --lr 1e-4 \
    --output_dir ./outputs/rgb_only
```

### Training Different Modalities

#### RGB Only
```bash
python train_facial_emotion.py \
    --data-path /path/to/your/dataset \
    --modality rgb \
    --model vim_tiny_patch16_224_facial_emotion_rgb \
    --batch-size 32 \
    --epochs 100 \
    --lr 1e-4 \
    --output_dir ./outputs/rgb_only
```

#### Thermal Only
```bash
python train_facial_emotion.py \
    --data-path /path/to/your/dataset \
    --modality thermal \
    --model vim_tiny_patch16_224_facial_emotion_thermal \
    --batch-size 32 \
    --epochs 100 \
    --lr 1e-4 \
    --output_dir ./outputs/thermal_only
```

#### Combined with Early Fusion
```bash
python train_facial_emotion.py \
    --data-path /path/to/your/dataset \
    --modality combined \
    --fusion-type early \
    --model vim_tiny_patch16_224_facial_emotion_combined_early \
    --batch-size 32 \
    --epochs 100 \
    --lr 1e-4 \
    --output_dir ./outputs/combined_early
```

#### Combined with Late Fusion
```bash
python train_facial_emotion.py \
    --data-path /path/to/your/dataset \
    --modality combined \
    --fusion-type late \
    --model vim_tiny_patch16_224_facial_emotion_combined_late \
    --batch-size 32 \
    --epochs 100 \
    --lr 1e-4 \
    --output_dir ./outputs/combined_late
```

## Key Parameters

### Dataset Parameters
- `--data-path`: Path to your dataset directory
- `--modality`: Choose from `rgb`, `thermal`, or `combined`
- `--fusion-type`: Choose from `early` or `late` (only for combined modality)

### Model Parameters
- `--model`: Model architecture to use
- `--input-size`: Input image size (default: 224)
- `--batch-size`: Batch size for training
- `--epochs`: Number of training epochs

### Training Parameters
- `--lr`: Learning rate (default: 1e-4)
- `--weight-decay`: Weight decay (default: 0.05)
- `--warmup-epochs`: Warmup epochs (default: 5)
- `--sched`: Learning rate scheduler (default: cosine)

### Augmentation Parameters
- `--mixup`: Mixup alpha (default: 0.8)
- `--cutmix`: Cutmix alpha (default: 1.0)
- `--color-jitter`: Color jitter factor (default: 0.3)
- `--aa`: AutoAugment policy

## Evaluation

To evaluate a trained model:

```bash
python train_facial_emotion.py \
    --data-path /path/to/your/dataset \
    --modality rgb \
    --model vim_tiny_patch16_224_facial_emotion_rgb \
    --resume /path/to/checkpoint.pth \
    --eval
```

## Model Architecture Details

### Single Modality (RGB/Thermal)
- Standard Vision Mamba architecture
- Processes single modality images
- Outputs 7-class emotion predictions

### Combined with Early Fusion
- Concatenates RGB and thermal images along channel dimension (6 channels)
- Single Vision Mamba processes the concatenated input
- More parameters due to increased input channels

### Combined with Late Fusion
- Separate Vision Mamba encoders for RGB and thermal
- Separate position embeddings for each modality
- Feature fusion layer combines RGB and thermal features
- More complex architecture but potentially better performance

## Performance Comparison

To compare the performance of different modalities:

1. Train models for each modality using the same hyperparameters
2. Compare validation accuracy and loss curves
3. Analyze confusion matrices for each emotion class
4. Consider computational efficiency and model size

## Tips for Best Performance

1. **Data Quality**: Ensure RGB and thermal image pairs are properly aligned
2. **Augmentation**: Use appropriate augmentations for each modality
3. **Learning Rate**: Start with 1e-4 and adjust based on convergence
4. **Batch Size**: Use the largest batch size that fits in your GPU memory
5. **Regularization**: Use mixup and cutmix for better generalization
6. **Model Size**: Start with tiny models for quick experiments, then scale up

## Troubleshooting

### Common Issues

1. **Dataset not found**: Ensure your dataset follows the required structure
2. **Memory issues**: Reduce batch size or use gradient accumulation
3. **Poor convergence**: Try different learning rates or adjust augmentation
4. **Mismatched image pairs**: Ensure RGB and thermal images have matching filenames

### Debugging

- Use `--eval` flag to test dataset loading
- Check model parameters with `print(model)`
- Monitor training logs for loss and accuracy trends

## Citation

If you use this code in your research, please cite:

```bibtex
@article{vision_mamba,
  title={Vision Mamba: Efficient Visual Representation Learning with Bidirectional State Space Model},
  author={...},
  journal={...},
  year={2024}
}
```

## License

This project is licensed under the same license as the original Vision Mamba repository. 