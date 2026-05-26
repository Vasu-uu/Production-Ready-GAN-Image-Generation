import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import os

from config import config
from dataset import get_data_loader
from model import Generator, Discriminator, initialize_weights
from utils import save_checkpoint, load_checkpoint, plot_to_tensorboard, save_generated_images

def train_fn(
    disc, gen, loader, opt_disc, opt_gen, criterion, 
    scaler_disc, scaler_gen, writer, tensorboard_step, epoch
):
    loop = tqdm(loader, leave=True, desc=f"Epoch {epoch}/{config.NUM_EPOCHS}")

    for batch_idx, real in enumerate(loop):
        real = real.to(config.DEVICE)
        cur_batch_size = real.shape[0]

        # Train Discriminator: max log(D(x)) + log(1 - D(G(z)))
        noise = torch.randn(cur_batch_size, config.Z_DIM, 1, 1).to(config.DEVICE)
        
        with torch.cuda.amp.autocast():
            fake = gen(noise)
            disc_real = disc(real).reshape(-1)
            
            # Label smoothing
            real_labels = torch.ones_like(disc_real) - config.LABEL_SMOOTHING
            loss_disc_real = criterion(disc_real, real_labels)
            
            disc_fake = disc(fake.detach()).reshape(-1)
            fake_labels = torch.zeros_like(disc_fake)
            loss_disc_fake = criterion(disc_fake, fake_labels)
            
            loss_disc = (loss_disc_real + loss_disc_fake) / 2

        opt_disc.zero_grad()
        scaler_disc.scale(loss_disc).backward()
        
        # Gradient Clipping for Discriminator
        scaler_disc.unscale_(opt_disc)
        torch.nn.utils.clip_grad_norm_(disc.parameters(), config.GRADIENT_CLIPPING)
        
        scaler_disc.step(opt_disc)
        scaler_disc.update()

        # Train Generator: max log(D(G(z)))
        with torch.cuda.amp.autocast():
            output = disc(fake).reshape(-1)
            # Generator wants discriminator to think it's real
            loss_gen = criterion(output, torch.ones_like(output))

        opt_gen.zero_grad()
        scaler_gen.scale(loss_gen).backward()
        
        # Gradient Clipping for Generator
        scaler_gen.unscale_(opt_gen)
        torch.nn.utils.clip_grad_norm_(gen.parameters(), config.GRADIENT_CLIPPING)
        
        scaler_gen.step(opt_gen)
        scaler_gen.update()

        # Update tqdm
        if batch_idx % 10 == 0:
            loop.set_postfix(
                loss_d=loss_disc.item(),
                loss_g=loss_gen.item(),
            )
            
            plot_to_tensorboard(writer, loss_disc.item(), loss_gen.item(), real, fake, tensorboard_step)
            tensorboard_step += 1
            
    return tensorboard_step, fake

def main():
    print("Initializing models...")
    disc = Discriminator().to(config.DEVICE)
    gen = Generator().to(config.DEVICE)

    # Initialize weights
    initialize_weights(disc)
    initialize_weights(gen)

    # Optimizers
    opt_disc = optim.Adam(disc.parameters(), lr=config.LEARNING_RATE_D, betas=(config.BETA1, config.BETA2))
    opt_gen = optim.Adam(gen.parameters(), lr=config.LEARNING_RATE_G, betas=(config.BETA1, config.BETA2))

    # Loss function - BCEWithLogitsLoss incorporates Sigmoid which is more numerically stable
    criterion = nn.BCEWithLogitsLoss()

    # Learning rate schedulers
    scheduler_disc = optim.lr_scheduler.StepLR(opt_disc, step_size=20, gamma=0.5)
    scheduler_gen = optim.lr_scheduler.StepLR(opt_gen, step_size=20, gamma=0.5)

    # Fixed noise for seeing progression
    fixed_noise = torch.randn(config.SAMPLE_SIZE, config.Z_DIM, 1, 1).to(config.DEVICE)

    writer = SummaryWriter(os.path.join(config.LOG_DIR, "gan_logs"))
    tensorboard_step = 0

    loader = get_data_loader()
    
    if loader is None or len(loader.dataset) == 0:
        print("No images to train on. Exiting.")
        return

    # Mixed precision scalers
    scaler_disc = torch.cuda.amp.GradScaler()
    scaler_gen = torch.cuda.amp.GradScaler()

    # Load checkpoint if exists
    checkpoint_path_gen = os.path.join(config.CHECKPOINT_DIR, "gen_latest.pth")
    checkpoint_path_disc = os.path.join(config.CHECKPOINT_DIR, "disc_latest.pth")
    if os.path.exists(checkpoint_path_gen) and os.path.exists(checkpoint_path_disc):
        load_checkpoint(checkpoint_path_gen, gen, opt_gen, config.LEARNING_RATE_G)
        load_checkpoint(checkpoint_path_disc, disc, opt_disc, config.LEARNING_RATE_D)
        print("Loaded previous checkpoints!")

    print(f"Starting training on {config.DEVICE}...")
    for epoch in range(1, config.NUM_EPOCHS + 1):
        tensorboard_step, last_fake = train_fn(
            disc, gen, loader, opt_disc, opt_gen, criterion, 
            scaler_disc, scaler_gen, writer, tensorboard_step, epoch
        )

        scheduler_disc.step()
        scheduler_gen.step()

        if epoch % config.EVAL_FREQ == 0:
            with torch.no_grad():
                fake = gen(fixed_noise)
                save_generated_images(fake, epoch)

        if epoch % config.SAVE_FREQ == 0:
            save_checkpoint(
                {"state_dict": gen.state_dict(), "optimizer": opt_gen.state_dict()},
                filename=os.path.join(config.CHECKPOINT_DIR, f"gen_epoch_{epoch}.pth")
            )
            save_checkpoint(
                {"state_dict": disc.state_dict(), "optimizer": opt_disc.state_dict()},
                filename=os.path.join(config.CHECKPOINT_DIR, f"disc_epoch_{epoch}.pth")
            )
            
            # Save latest as well
            save_checkpoint(
                {"state_dict": gen.state_dict(), "optimizer": opt_gen.state_dict()},
                filename=os.path.join(config.CHECKPOINT_DIR, "gen_latest.pth")
            )
            save_checkpoint(
                {"state_dict": disc.state_dict(), "optimizer": opt_disc.state_dict()},
                filename=os.path.join(config.CHECKPOINT_DIR, "disc_latest.pth")
            )

if __name__ == "__main__":
    main()
