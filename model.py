import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm
from config import config

def initialize_weights(model):
    # Initializes weights according to the DCGAN paper
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.BatchNorm2d)):
            nn.init.normal_(m.weight.data, 0.0, 0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias.data, 0)

class Generator(nn.Module):
    def __init__(self, z_dim=config.Z_DIM, channels_img=config.CHANNELS, features_g=config.FEATURES_G, image_size=config.IMAGE_SIZE):
        super(Generator, self).__init__()
        
        # Calculate number of blocks based on image size. 
        # Starts from 4x4.
        # 64 -> 4 blocks (4->8->16->32->64)
        num_blocks = int(torch.log2(torch.tensor(image_size / 4)).item())
        
        layers = []
        # Input layer
        in_channels = z_dim
        out_channels = features_g * (2 ** (num_blocks - 1))
        
        layers.append(self._block(in_channels, out_channels, 4, 1, 0)) # 4x4
        
        # Intermediate layers
        for _ in range(num_blocks - 1):
            in_channels = out_channels
            out_channels = in_channels // 2
            layers.append(self._block(in_channels, out_channels, 4, 2, 1))
            
        # Final layer
        layers.append(nn.ConvTranspose2d(out_channels, channels_img, kernel_size=4, stride=2, padding=1))
        layers.append(nn.Tanh())
        
        self.gen = nn.Sequential(*layers)

    def _block(self, in_channels, out_channels, kernel_size, stride, padding):
        return nn.Sequential(
            nn.ConvTranspose2d(
                in_channels,
                out_channels,
                kernel_size,
                stride,
                padding,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(True),
        )

    def forward(self, x):
        return self.gen(x)

class Discriminator(nn.Module):
    def __init__(self, channels_img=config.CHANNELS, features_d=config.FEATURES_D, image_size=config.IMAGE_SIZE):
        super(Discriminator, self).__init__()
        
        num_blocks = int(torch.log2(torch.tensor(image_size / 4)).item())
        
        layers = []
        # Input layer
        in_channels = channels_img
        out_channels = features_d
        
        # Spectral norm helps with stability
        layers.append(spectral_norm(nn.Conv2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1)))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        
        # Intermediate layers
        for _ in range(num_blocks - 1):
            in_channels = out_channels
            out_channels = in_channels * 2
            layers.append(self._block(in_channels, out_channels, 4, 2, 1))
            
        # Final layer
        layers.append(spectral_norm(nn.Conv2d(out_channels, 1, kernel_size=4, stride=1, padding=0)))
        # Note: No Sigmoid here because we will use BCEWithLogitsLoss in train.py for numerical stability
        
        self.disc = nn.Sequential(*layers)

    def _block(self, in_channels, out_channels, kernel_size, stride, padding):
        return nn.Sequential(
            spectral_norm(nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride,
                padding,
                bias=False,
            )),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x):
        return self.disc(x)
