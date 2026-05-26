# 🎨 Production-Ready GAN Image Generation

A complete, production-ready Generative Adversarial Network (GAN) built from scratch using PyTorch. This project features a robust DCGAN architecture structured for scalability, including advanced training techniques like Spectral Normalization, Label Smoothing, Mixed Precision, and more.

## 🚀 Features

- **Dynamic Architecture**: Easily scale the Generator and Discriminator to support 64x64, 128x128, or 256x256 resolutions.
- **Advanced Training**:
  - Spectral Normalization for stable Discriminator training.
  - Label Smoothing to prevent Discriminator overconfidence.
  - Gradient Clipping.
  - Mixed Precision Training (`torch.cuda.amp`) for speed and lower VRAM usage.
- **Automated Pipeline**: Recursively loads any images (`.jpg`, `.png`, `.webp`) from a folder, resizing and augmenting them dynamically.
- **Evaluation**: Logs losses and visual samples directly to TensorBoard.
- **Interactive UI**: Includes a Gradio web interface for generating images from saved checkpoints.

## 📁 Project Structure

```text
GAN/
│── dataset/            # Place your training images here (subfolders are fine)
│── checkpoints/        # Saved model weights
│── generated_images/   # Output from training/inference
│── logs/               # TensorBoard logs
│── train.py            # Main training loop
│── generate.py         # CLI and Gradio UI for inference
│── model.py            # Generator & Discriminator PyTorch modules
│── dataset.py          # Custom PyTorch Dataset & DataLoader
│── utils.py            # Helper functions (saving, TensorBoard, etc.)
│── config.py           # Hyperparameters and paths
│── requirements.txt    # Python dependencies
│── README.md           # Documentation
```

## 🛠️ Installation

1. Ensure you have Python 3.8+ installed.
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
*(Note: If you have a CUDA-capable GPU, ensure you install the PyTorch version that matches your CUDA version from [pytorch.org](https://pytorch.org/get-started/locally/))*

## 🖼️ Dataset Preparation

1. Gather a large number of images (unlabeled).
2. Place all images inside the `dataset/` folder. Subdirectories are automatically searched.
   - Example: `dataset/cats/cat1.jpg`, `dataset/dogs/dog1.png`
3. (Optional) Adjust `IMAGE_SIZE` and `BATCH_SIZE` in `config.py` based on your GPU VRAM.

## 🏃‍♂️ Training

To start training, simply run:
```bash
python train.py
```

- **Checkpoints**: Saved in the `checkpoints/` directory every few epochs (configurable in `config.py`).
- **Monitoring**: Run TensorBoard to watch the loss curves and see image grids:
  ```bash
  tensorboard --logdir logs/
  ```

## 🎨 Inference (Generating Images)

Once trained, you can generate new images using the Command Line or the Gradio UI.

### 1. Gradio Web UI (Recommended)
Launch a clean web interface to upload a checkpoint and visually tweak generation settings:
```bash
python generate.py --ui
```

### 2. Command Line Interface
Generate a grid of images directly from the terminal:
```bash
python generate.py --num_images 16 --image_size 64 --checkpoint_path checkpoints/gen_latest.pth --seed 42 --truncation 0.8
```

## ⚙️ Hyperparameters (`config.py`)
All parameters are centralized in `config.py`. Key settings include:
- `IMAGE_SIZE`: Default 64. Change to 128 or 256 for higher resolution (requires more VRAM).
- `Z_DIM`: Size of the latent noise vector (default 128).
- `LEARNING_RATE_G` / `LEARNING_RATE_D`: Learning rates (default 2e-4).
- `LABEL_SMOOTHING`: Helps prevent discriminator overpowering (default 0.1).

## 💡 Troubleshooting & GPU VRAM
- **Out of Memory (OOM)**: Reduce `BATCH_SIZE` in `config.py`. If still OOM, ensure `IMAGE_SIZE` is 64.
- **Corrupted Images**: The `dataset.py` is configured to catch missing or truncated images. Ensure `Pillow` is up to date.
- **Mode Collapse**: If all generated images look identical, the GAN has collapsed. Try lowering the learning rate, adjusting `LABEL_SMOOTHING`, or using a smaller `BATCH_SIZE`.
