import os
import argparse
import torch
import torchvision
import gradio as gr
from config import config
from model import Generator

def generate_images(num_images, image_size, checkpoint_path, seed, truncation):
    # Set seed
    torch.manual_seed(seed)
    
    # Initialize Generator
    # We dynamically pass image_size to ensure it builds the right model architecture
    gen = Generator(image_size=image_size).to(config.DEVICE)
    
    # Load checkpoint
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")
        
    checkpoint = torch.load(checkpoint_path, map_location=config.DEVICE)
    gen.load_state_dict(checkpoint["state_dict"])
    gen.eval()
    
    # Generate noise
    # Truncation trick: sample from truncated normal for better quality (less diversity)
    if truncation < 1.0:
        try:
            from scipy.stats import truncnorm
            noise_np = truncnorm.rvs(-truncation, truncation, size=(num_images, config.Z_DIM, 1, 1))
            noise = torch.tensor(noise_np, dtype=torch.float32).to(config.DEVICE)
        except ImportError:
            print("scipy not installed. Falling back to standard normal distribution for noise.")
            noise = torch.randn(num_images, config.Z_DIM, 1, 1).to(config.DEVICE)
    else:
        noise = torch.randn(num_images, config.Z_DIM, 1, 1).to(config.DEVICE)
        
    with torch.no_grad():
        fake_images = gen(noise)
        
    return fake_images

def save_images(fake_images, output_dir="generated_images"):
    os.makedirs(output_dir, exist_ok=True)
    img_grid = torchvision.utils.make_grid(fake_images, normalize=True)
    save_path = os.path.join(output_dir, "generated_grid.png")
    torchvision.utils.save_image(img_grid, save_path)
    print(f"Saved generated images to {save_path}")

def gradio_interface():
    def generate_ui(checkpoint_file, num_images, image_size, seed, truncation):
        try:
            # Checkpoint file might be a File object from gradio
            ckpt_path = checkpoint_file.name if hasattr(checkpoint_file, 'name') else checkpoint_file
            
            fake_images = generate_images(
                num_images=int(num_images), 
                image_size=int(image_size), 
                checkpoint_path=ckpt_path, 
                seed=int(seed), 
                truncation=float(truncation)
            )
            
            # Convert to PIL for Gradio
            img_grid = torchvision.utils.make_grid(fake_images, normalize=True)
            ndarr = img_grid.mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).to('cpu', torch.uint8).numpy()
            from PIL import Image
            im = Image.fromarray(ndarr)
            return im
        except Exception as e:
            return f"Error: {str(e)}"

    with gr.Blocks(title="GAN Image Generator") as demo:
        gr.Markdown("# 🎨 GAN Image Generator")
        gr.Markdown("Upload a trained generator checkpoint to create new images from random noise.")
        
        with gr.Row():
            with gr.Column():
                ckpt = gr.File(label="Upload Generator Checkpoint (.pth)")
                num_imgs = gr.Slider(minimum=1, maximum=64, value=16, step=1, label="Number of Images")
                img_size = gr.Dropdown(choices=["64", "128", "256"], value="64", label="Resolution")
                seed = gr.Number(value=42, label="Random Seed")
                trunc = gr.Slider(minimum=0.1, maximum=2.0, value=1.0, step=0.1, label="Truncation (Lower = better quality, less diverse)")
                btn = gr.Button("Generate Images", variant="primary")
                
            with gr.Column():
                output_image = gr.Image(label="Generated Images")
                
        btn.click(generate_ui, inputs=[ckpt, num_imgs, img_size, seed, trunc], outputs=output_image)
        
    demo.launch(share=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate images from a trained GAN")
    parser.add_argument("--ui", action="store_true", help="Launch Gradio UI")
    parser.add_argument("--num_images", type=int, default=16, help="Number of images to generate")
    parser.add_argument("--image_size", type=int, default=64, help="Image resolution")
    parser.add_argument("--checkpoint_path", type=str, default="checkpoints/gen_latest.pth", help="Path to generator checkpoint")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--truncation", type=float, default=1.0, help="Truncation trick parameter")
    
    args = parser.parse_args()
    
    if args.ui:
        print("Launching Gradio UI...")
        gradio_interface()
    else:
        print(f"Generating {args.num_images} images...")
        try:
            fake_imgs = generate_images(
                args.num_images, args.image_size, args.checkpoint_path, args.seed, args.truncation
            )
            save_images(fake_imgs)
        except Exception as e:
            print(f"Error during generation: {e}")
