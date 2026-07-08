import torch
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
import os
import sys
import numpy as np
import random

# Adjust path to your library
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

try:
    from improved_ddpm import UNet, ImprovedDiffusionScheduler, ImprovedTrainer, normalize_to_neg_one_to_one
except ImportError:
    print("Trying to import from 'ddpm_lib' as a fallback...")
    from improved_ddpm import UNet, ImprovedDiffusionScheduler, ImprovedTrainer, normalize_to_neg_one_to_one


# --- Configuration for Fashion-MNIST ---
SEED = 42
IMG_SIZE = 32           # Resize 28x28 Fashion-MNIST images to 32x32 for standard U-Net architectures
IMG_CHANNELS = 1        # Fashion-MNIST is grayscale
BATCH_SIZE = 128        # Can often use a larger batch size for smaller models
TIMESTEPS = 4000        # Reduced for a simpler dataset
MODEL_CHANNELS = 64     # Reduced model capacity for faster training
CHANNEL_MULT = (1, 2, 4) # 3 downsampling stages for 32->16->8->4
NUM_RES_BLOCKS = 2      # Reduced from 3
ATTENTION_RESOLUTIONS = (IMG_SIZE // 4,) # Attention at 8x8 resolution
LEARNING_RATE = 0.01    # Can sometimes use a slightly higher LR for smaller models
EPOCHS = 30             # Can achieve good results faster
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RESULTS_FOLDER = "./training_results_fashion_mnist_improved"
DATASET_PATH = "./data"

# --- Improved DDPM Specific Configs ---
MODEL_OUTPUT_TYPE = "both"
BETA_SCHEDULE_TYPE = "cosine"
VARIANCE_TYPE = "learned_range"
LOSS_TYPE = "hybrid"
LAMBDA_VLB = 0.001
OPTIMIZER_TYPE = "AdamW"
DROPOUT_RATE = 0.1 # Can reduce dropout for simpler models/datasets

def get_optimal_num_workers() -> int:
    if sys.platform == "linux":
        try:
            return min(8, len(os.sched_getaffinity(0)) // 2)
        except Exception: pass
    num_cpus = os.cpu_count()
    if num_cpus is not None: return min(4, num_cpus // 2 if num_cpus > 1 else 1)
    return 0

def set_seed(seed: int):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)

def main():
    set_seed(SEED)
    print(f"Using device: {DEVICE}")
    os.makedirs(RESULTS_FOLDER, exist_ok=True)

    # --- 1. Dataset ---
    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Lambda(normalize_to_neg_one_to_one)
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Lambda(normalize_to_neg_one_to_one)
    ])

    pin_memory_flag = (DEVICE == "cuda")
    num_dataloader_workers = get_optimal_num_workers()
    print(f"Using pin_memory: {pin_memory_flag}, num_workers: {num_dataloader_workers}")

    # Load Fashion-MNIST dataset
    train_dataset = datasets.FashionMNIST(root=DATASET_PATH, train=True, download=True, transform=train_transform)
    train_dataloader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=num_dataloader_workers, pin_memory=pin_memory_flag,
        persistent_workers=True if num_dataloader_workers > 0 else False
    )
    print(f"Loaded Fashion-MNIST training set with {len(train_dataset)} images.")

    val_dataset = datasets.FashionMNIST(root=DATASET_PATH, train=False, download=True, transform=val_transform)
    validation_dataloader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE * 2, shuffle=False,
        num_workers=num_dataloader_workers, pin_memory=pin_memory_flag
    )
    print(f"Loaded Fashion-MNIST validation set with {len(val_dataset)} images.")


    # --- 2. Initialize Model and Diffusion Scheduler ---
    unet_model = UNet(
        image_size=IMG_SIZE,
        in_channels=IMG_CHANNELS,     # Changed to 1
        model_channels=MODEL_CHANNELS,
        out_channels=IMG_CHANNELS,    # Changed to 1
        num_res_blocks=NUM_RES_BLOCKS,
        attention_resolutions=ATTENTION_RESOLUTIONS,
        channel_mult=CHANNEL_MULT,
        dropout=DROPOUT_RATE,
        time_embedding_dim=MODEL_CHANNELS * 4,
        num_heads=4,
        model_output_type=MODEL_OUTPUT_TYPE
    ).to(DEVICE)
    num_params = sum(p.numel() for p in unet_model.parameters() if p.requires_grad)
    print(f"U-Net ({MODEL_OUTPUT_TYPE} output) initialized with {num_params:,} trainable parameters.")

    diffusion_scheduler = ImprovedDiffusionScheduler(
        num_timesteps=TIMESTEPS,
        beta_schedule_type=BETA_SCHEDULE_TYPE,
        variance_type=VARIANCE_TYPE,
        device=DEVICE
    )

    # --- 3. Initialize Trainer ---
    trainer = ImprovedTrainer(
        model=unet_model,
        diffusion_scheduler=diffusion_scheduler,
        train_dataloader=train_dataloader,
        validation_dataloader=validation_dataloader,
        lr=LEARNING_RATE,
        epochs=EPOCHS,
        device=DEVICE,
        results_folder=RESULTS_FOLDER,
        optimizer_type=OPTIMIZER_TYPE,
        model_output_type=MODEL_OUTPUT_TYPE,
        loss_type=LOSS_TYPE,
        lambda_vlb=LAMBDA_VLB,
        log_every_n_steps=50,
        save_every_n_epochs=max(1, EPOCHS // 5),
        sample_every_n_epochs=max(1, EPOCHS // 5),
        num_samples_to_generate=16,
        image_channels_for_sampling=IMG_CHANNELS, # Pass channel info
        image_size_for_sampling=IMG_SIZE,
        use_amp=(True if DEVICE == "cuda" else False),
        grad_clip_norm=1.0
    )

    # --- 4. Start Training ---
    print(f"Starting Improved DDPM training on Fashion-MNIST...")
    trainer.train()
    print("Training complete.")

if __name__ == "__main__":
    main()
