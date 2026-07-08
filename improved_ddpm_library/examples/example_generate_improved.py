import torch
import os
import sys
import math

# Adjust path to your library
# sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
# More robustly, if this script is in 'examples' and 'improved_ddpm' is a sibling package:
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

try:
    # Assuming your library package is 'improved_ddpm' and __init__.py handles exports
    from improved_ddpm import UNet, ImprovedDiffusionScheduler, ImprovedDDPMSampler, save_image_grid, load_checkpoint
except ImportError:
    # Fallback if the user named their library package ddpm_lib (as in previous interactions)
    # Ensure ddpm_lib points to the *new* improved code.
    print("Trying to import from 'ddpm_lib' as a fallback...")
    from improved_ddpm import UNet, ImprovedDiffusionScheduler, ImprovedDDPMSampler, save_image_grid, load_checkpoint


# --- Configuration (MUST MATCH THE TRAINED MODEL'S CONFIGURATION) ---
IMG_SIZE = 32
IMG_CHANNELS = 3
# Timesteps used during training of the loaded checkpoint
TRAINED_TIMESTEPS = 4000 # Example, from "Improved DDPM" paper for better NLL
MODEL_CHANNELS = 128
CHANNEL_MULT = (1, 2, 2, 2) # Example: [C, 2C, 2C, 2C]
NUM_RES_BLOCKS = 3          # Example: 3 resblocks per stage
ATTENTION_RESOLUTIONS = (IMG_SIZE // 2, IMG_SIZE // 4) # e.g., (16, 8) for 32x32
MODEL_OUTPUT_TYPE = "both"  # Model was trained to output epsilon and v_params
TRAINED_BETA_SCHEDULE = "cosine" # Schedule used during training
TRAINED_VARIANCE_TYPE = "learned_range" # Variance type used during training
TRAINED_DROPOUT_RATE = 0.3 # Dropout used during training (less critical for inference if model saved in eval)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# --- IMPORTANT: Path to your trained "Improved DDPM" model checkpoint ---
CHECKPOINT_PATH = "./training_results_cifar10_improved_v3/checkpoints/model_epoch_50.pth" # Adjust this path

# --- Sampling Configuration ---
NUM_SAMPLES = 1000
SAMPLES_PER_BATCH = 16 # Adjust based on GPU memory
# For faster sampling, set NUM_SAMPLING_STEPS < TRAINED_TIMESTEPS
# The paper shows good results with as few as 50-250 steps [cite: 3, 15]
NUM_SAMPLING_STEPS = 250 # Example of faster sampling
OUTPUT_DIR = "./generated_samples_cifar10_improved"
OUTPUT_FILENAME = f"generated_samples_k{NUM_SAMPLING_STEPS}.png"

def main():
    print(f"Using device: {DEVICE}")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if not os.path.exists(CHECKPOINT_PATH):
        print(f"ERROR: Checkpoint file not found at {CHECKPOINT_PATH}")
        print("Please train a model first or provide the correct path.")
        return

    # --- 1. Initialize Model (with same params as training) ---
    unet_model = UNet(
        image_size=IMG_SIZE,
        in_channels=IMG_CHANNELS,
        model_channels=MODEL_CHANNELS,
        out_channels=IMG_CHANNELS, # Base output channels
        num_res_blocks=NUM_RES_BLOCKS,
        attention_resolutions=ATTENTION_RESOLUTIONS,
        channel_mult=CHANNEL_MULT,
        dropout=TRAINED_DROPOUT_RATE, # Use training dropout, though not active in eval mode
        time_embedding_dim=MODEL_CHANNELS * 4,
        num_heads=4,
        model_output_type=MODEL_OUTPUT_TYPE # Crucial: "epsilon_pred" or "both"
    ).to(DEVICE)

    # --- 2. Load Trained Weights ---
    try:
        # Assuming load_checkpoint can handle checkpoints from ImprovedTrainer
        # (which might save optimizer, scaler, etc.)
        print(f"Loading checkpoint from: {CHECKPOINT_PATH}")
        checkpoint_data = load_checkpoint(unet_model, CHECKPOINT_PATH, device=DEVICE, strict=True)
        print(f"Successfully loaded model weights from Trainer checkpoint.")
        if 'epoch' in checkpoint_data:
            print(f"Checkpoint from epoch: {checkpoint_data['epoch']}")
    except Exception as e_trainer_ckpt:
        print(f"Could not load as full Trainer checkpoint ({e_trainer_ckpt}), trying as raw model state_dict...")
        try:
            state_dict = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
            if 'model_state_dict' in state_dict: # Common pattern for saved checkpoints
                unet_model.load_state_dict(state_dict['model_state_dict'])
            elif 'module.' in list(state_dict.keys())[0]: # Handle DataParallel-wrapped models
                new_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
                unet_model.load_state_dict(new_state_dict)
            else: # Assume it's a raw state_dict
                unet_model.load_state_dict(state_dict)
            print(f"Successfully loaded model weights from raw state_dict.")
        except Exception as e_raw_ckpt:
            print(f"ERROR: Failed to load model weights from {CHECKPOINT_PATH}. Error: {e_raw_ckpt}")
            return

    unet_model.eval() # Set model to evaluation mode

    # --- 3. Initialize Diffusion Scheduler (matching training) ---
    diffusion_scheduler = ImprovedDiffusionScheduler( # Use the new scheduler
        num_timesteps=TRAINED_TIMESTEPS,          # Must match training
        beta_schedule_type=TRAINED_BETA_SCHEDULE, # Must match training
        variance_type=TRAINED_VARIANCE_TYPE,      # Must match training
        cosine_s=0.008,                           # If cosine schedule was used
        device=DEVICE
    )

    # --- 4. Initialize Sampler ---
    sampler = ImprovedDDPMSampler( # Use the new sampler
        model=unet_model,
        diffusion_scheduler=diffusion_scheduler,
        model_output_type=MODEL_OUTPUT_TYPE, # Inform sampler about model's output structure
        device=DEVICE
    )

    # --- 5. Generate Samples ---
    print(f"Generating {NUM_SAMPLES} samples using {NUM_SAMPLING_STEPS} steps (trained with {TRAINED_TIMESTEPS} steps)...")
    all_generated_images = sampler.sample(
        num_images=NUM_SAMPLES,
        image_shape=(IMG_CHANNELS, IMG_SIZE, IMG_SIZE), # Pass image_shape tuple
        num_sampling_steps=NUM_SAMPLING_STEPS,         # Enable faster sampling
        clip_final_output=True,
        verbose=True
    )

    # --- 6. Save Samples ---
    output_path_full = os.path.join(OUTPUT_DIR, OUTPUT_FILENAME)
    save_image_grid(
        all_generated_images, # Should be in [-1, 1] range from sampler
        output_path_full,
        nrow=int(math.sqrt(NUM_SAMPLES)),
        normalize_range=(-1, 1) # Tell save_image_grid the input range
    )
    print(f"Saved {NUM_SAMPLES} generated images to {output_path_full}")

if __name__ == "__main__":
    main()
