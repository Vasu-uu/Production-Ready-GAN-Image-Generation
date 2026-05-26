import os
import torch
from dataclasses import dataclass

@dataclass
class Config:
    # Directories
    DATA_DIR: str = "dataset"
    CHECKPOINT_DIR: str = "checkpoints"
    LOG_DIR: str = "logs"
    OUTPUT_DIR: str = "generated_images"

    # Dataset params
    IMAGE_SIZE: int = 64  # Options: 64, 128, 256
    CHANNELS: int = 3
    
    # Model architecture
    Z_DIM: int = 128  # Latent noise vector dimension
    FEATURES_G: int = 64  # Base feature map size for Generator
    FEATURES_D: int = 64  # Base feature map size for Discriminator
    
    # Training hyperparams
    BATCH_SIZE: int = 128
    NUM_EPOCHS: int = 100
    LEARNING_RATE_G: float = 2e-4
    LEARNING_RATE_D: float = 2e-4
    BETA1: float = 0.5
    BETA2: float = 0.999
    
    # Advanced techniques
    LABEL_SMOOTHING: float = 0.1  # Real labels will be 1.0 - LABEL_SMOOTHING
    GRADIENT_CLIPPING: float = 1.0
    
    # System
    DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"
    NUM_WORKERS: int = 2 if os.name == 'nt' else 4 # Lower on Windows for stability

    # Evaluation
    EVAL_FREQ: int = 5 # Calculate FID/IS every X epochs
    SAVE_FREQ: int = 5 # Save checkpoint every X epochs
    SAMPLE_SIZE: int = 64 # Number of images to generate for TensorBoard grid

config = Config()

# Create necessary directories
for directory in [config.DATA_DIR, config.CHECKPOINT_DIR, config.LOG_DIR, config.OUTPUT_DIR]:
    os.makedirs(directory, exist_ok=True)
