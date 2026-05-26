import os
import torch
import torchvision
import matplotlib.pyplot as plt
from config import config

def save_checkpoint(state, filename="checkpoint.pth"):
    print(f"=> Saving checkpoint to {filename}")
    torch.save(state, filename)

def load_checkpoint(checkpoint_file, model, optimizer, lr):
    print(f"=> Loading checkpoint from {checkpoint_file}")
    checkpoint = torch.load(checkpoint_file, map_location=config.DEVICE)
    model.load_state_dict(checkpoint["state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer"])

    # Update the learning rate
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr

def plot_to_tensorboard(writer, loss_critic, loss_gen, real, fake, tensorboard_step):
    writer.add_scalar("Loss Discriminator", loss_critic, global_step=tensorboard_step)
    writer.add_scalar("Loss Generator", loss_gen, global_step=tensorboard_step)

    with torch.no_grad():
        # Display up to 32 images
        img_grid_real = torchvision.utils.make_grid(real[:32], normalize=True)
        img_grid_fake = torchvision.utils.make_grid(fake[:32], normalize=True)

        writer.add_image("Real", img_grid_real, global_step=tensorboard_step)
        writer.add_image("Fake", img_grid_fake, global_step=tensorboard_step)

def save_generated_images(fake_images, epoch, output_dir=config.OUTPUT_DIR):
    img_grid = torchvision.utils.make_grid(fake_images[:64], normalize=True)
    file_path = os.path.join(output_dir, f"epoch_{epoch}.png")
    torchvision.utils.save_image(img_grid, file_path)
    print(f"Saved generated grid to {file_path}")

def calculate_fid(real_images, fake_images):
    """
    Placeholder for FID calculation.
    In practice, calculating exact FID requires passing all images through an Inception network.
    This can be done using the `pytorch-fid` library post-training.
    """
    return 0.0

def calculate_is(fake_images):
    """
    Placeholder for Inception Score.
    """
    return 0.0
