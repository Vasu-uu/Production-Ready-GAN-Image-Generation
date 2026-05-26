import os
from PIL import Image, ImageFile
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from config import config

# To handle potentially truncated/corrupted images
ImageFile.LOAD_TRUNCATED_IMAGES = True

class GANDataset(Dataset):
    """
    Custom Dataset for loading unlabeled images from a folder recursively.
    """
    def __init__(self, root_dir, image_size, transform=None):
        self.root_dir = root_dir
        self.image_paths = []
        self.transform = transform
        
        # Valid image extensions
        valid_extensions = {".jpg", ".jpeg", ".png", ".webp"}
        
        if os.path.exists(root_dir):
            # Recursively find all images
            for root, _, files in os.walk(root_dir):
                for file in files:
                    ext = os.path.splitext(file)[1].lower()
                    if ext in valid_extensions:
                        self.image_paths.append(os.path.join(root, file))

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        try:
            # Convert to RGB to ensure 3 channels (handles RGBA and Grayscale)
            image = Image.open(img_path).convert("RGB")
            
            if self.transform:
                image = self.transform(image)
                
            return image
        except Exception as e:
            # If an image is completely corrupted, return a zero tensor of the right shape
            import torch
            print(f"Warning: Failed to load {img_path}. Error: {e}")
            return torch.zeros((config.CHANNELS, config.IMAGE_SIZE, config.IMAGE_SIZE))


def get_data_loader(data_dir=config.DATA_DIR, batch_size=config.BATCH_SIZE, image_size=config.IMAGE_SIZE):
    """
    Creates a DataLoader with appropriate augmentations.
    """
    # Professional preprocessing pipeline
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5), # Slight augmentation
        # transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1), # Optional
        transforms.ToTensor(),
        # Normalize to [-1, 1] for Tanh activation in Generator
        transforms.Normalize(
            [0.5 for _ in range(config.CHANNELS)], 
            [0.5 for _ in range(config.CHANNELS)]
        )
    ])

    dataset = GANDataset(root_dir=data_dir, image_size=image_size, transform=transform)
    
    if len(dataset) == 0:
        print(f"Warning: No images found in {data_dir}. Please add images to train.")
        # If no images, we can't train, but we still return a dataloader to not crash initialization
        # The user will have to add images later.
        
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=True if config.DEVICE == "cuda" else False,
        drop_last=True if len(dataset) >= batch_size else False # Important for BatchNorm stability
    )
    
    return loader
