"""
Improved DDPM PyTorch Library
-----------------------------

This package provides the core components for building and training
Improved Denoising Diffusion Probabilistic Models (DDPMs) as described
by Nichol and Dhariwal, using PyTorch.
It includes support for learned variances, cosine noise schedules,
and faster sampling.
"""

from .model import UNet
from .diffusion import ImprovedDiffusionScheduler # Changed
from .sampler import ImprovedDDPMSampler     # Changed
from .trainer import ImprovedTrainer         # Changed
from .utils import (
    save_image_grid,
    normalize_to_neg_one_to_one,
    unnormalize_to_zero_to_one,
    get_default_device,
    load_checkpoint,
    save_checkpoint
)

__all__ = [
    "UNet",
    "ImprovedDiffusionScheduler", # Changed
    "ImprovedDDPMSampler",     # Changed
    "ImprovedTrainer",         # Changed
    "save_image_grid",
    "normalize_to_neg_one_to_one",
    "unnormalize_to_zero_to_one",
    "get_default_device",
    "load_checkpoint",
    "save_checkpoint"
]

__version__ = "0.2.0" # Incremented version for the update
