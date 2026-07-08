import torch
import torchvision
import os
import math
from typing import Optional, Union, Tuple, List, Dict, Any
from PIL import Image

def get_default_device() -> torch.device:
    """Gets the default device (CUDA if available, otherwise CPU)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def normalize_to_neg_one_to_one(img: torch.Tensor) -> torch.Tensor:
    """Normalizes a tensor image from [0, 1] to [-1, 1]."""
    return img * 2.0 - 1.0

def unnormalize_to_zero_to_one(img: torch.Tensor) -> torch.Tensor:
    """Unnormalizes a tensor image from [-1, 1] to [0, 1]."""
    return (img + 1.0) / 2.0

def save_image_grid(
    tensor: Union[torch.Tensor, List[torch.Tensor]],
    fp: Union[str, os.PathLike],
    nrow: int = 8,
    padding: int = 2,
    normalize_range: Optional[Tuple[float, float]] = None, # (min, max) for input tensor
    scale_each: bool = False,
    pad_value: float = 0.0,
    format: Optional[str] = None,
):
    """
    Saves a given Tensor into an image file.
    If given a mini-batch tensor, will save the tensor as a grid of images.
    Args:
        tensor (torch.Tensor or list): Image Pytorch tensor. If list of tensors,
            they are stacked along batch dimension. Shape (B, C, H, W).
        fp (str or os.PathLike): A filename or a file object.
        nrow (int): Number of images in each row of the grid.
        padding (int): Amount of padding.
        normalize_range (tuple, optional): Tuple (min, max) to normalize the input tensor.
                                         If None, assumes input is [0,1] or uses internal logic.
                                         If (-1,1) is provided, it will normalize to [0,1] first.
        scale_each (bool): If True, scale each image in the batch of images separately,
                           rather than the entire batch.
        pad_value (float): Value for padding.
        format (str, optional): Image format.
    """
    if isinstance(tensor, list):
        tensor = torch.stack(tensor, dim=0)

    if normalize_range is not None:
        min_val, max_val = normalize_range
        if min_val == -1.0 and max_val == 1.0: # Common case for diffusion models
            tensor = unnormalize_to_zero_to_one(tensor.clone()) # Make a copy before modifying
        else: # General normalization to [0,1]
             tensor = tensor.clone() # Make a copy
             tensor.sub_(min_val).div_(max_val - min_val)


    # Clamp to [0,1] just in case, after any normalization
    tensor = torch.clamp(tensor, 0.0, 1.0)

    grid = torchvision.utils.make_grid(
        tensor, nrow=nrow, padding=padding, normalize=False, # normalize is already handled
        scale_each=scale_each, pad_value=pad_value
    )
    # Add 0.5 after unnormalizing to [0, 255] to round to nearest integer
    ndarr = grid.mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).to("cpu", torch.uint8).numpy()
    im = Image.fromarray(ndarr)
    im.save(fp, format=format)


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    epoch: Optional[int] = None,
    loss: Optional[float] = None,
    filepath: str = "checkpoint.pth",
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
    **kwargs
):
    """Saves model and optionally optimizer, epoch, loss, and scaler state."""
    state: Dict[str, Any] = {
        'model_state_dict': model.state_dict(),
    }
    if optimizer:
        state['optimizer_state_dict'] = optimizer.state_dict()
    if epoch is not None:
        state['epoch'] = epoch
    if loss is not None:
        state['loss'] = loss
    if scaler:
        state['scaler_state_dict'] = scaler.state_dict()
    state.update(kwargs) # Add any other custom data

    torch.save(state, filepath)
    print(f"Checkpoint saved to {filepath}")


def load_checkpoint(
    model: torch.nn.Module,
    filepath: str,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
    device: Optional[Union[str, torch.device]] = None,
    strict: bool = True,
) -> Dict[str, Any]:
    """Loads model and optionally optimizer, epoch, loss, and scaler state."""
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"Checkpoint file not found: {filepath}")

    if device is None:
        device = get_default_device()

    checkpoint = torch.load(filepath, map_location=device)

    model.load_state_dict(checkpoint['model_state_dict'], strict=strict)
    print(f"Model weights loaded from {filepath}")

    if optimizer and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print("Optimizer state loaded.")
    elif optimizer:
        print("Optimizer state not found in checkpoint.")

    if scaler and 'scaler_state_dict' in checkpoint:
        scaler.load_state_dict(checkpoint['scaler_state_dict'])
        print("AMP Scaler state loaded.")
    elif scaler:
        print("AMP Scaler state not found in checkpoint.")

    # Return other saved items like epoch, loss for convenience
    other_info = {k: v for k, v in checkpoint.items() if k not in ['model_state_dict', 'optimizer_state_dict', 'scaler_state_dict']}
    return other_info


# Example usage
if __name__ == '__main__':
    # Test image saving
    dummy_images_neg1_1 = torch.rand(4, 3, 32, 32) * 2 - 1 # Range [-1, 1]
    dummy_images_0_1 = torch.rand(4, 3, 32, 32)      # Range [0, 1]

    os.makedirs("./temp_utils_test", exist_ok=True)
    save_image_grid(dummy_images_neg1_1, "./temp_utils_test/grid_neg1_1.png", nrow=2, normalize_range=(-1,1))
    save_image_grid(dummy_images_0_1, "./temp_utils_test/grid_0_1.png", nrow=2) # Assumes [0,1] if normalize_range is None
    print("Saved test image grids to ./temp_utils_test/")

    # Test checkpointing
    class SimpleModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(10,1)
        def forward(self,x):
            return self.linear(x)

    model1 = SimpleModel()
    opt1 = torch.optim.Adam(model1.parameters())
    save_checkpoint(model1, opt1, epoch=1, loss=0.5, filepath="./temp_utils_test/test_ckpt.pth", custom_data="test")

    model2 = SimpleModel()
    opt2 = torch.optim.Adam(model2.parameters())
    info = load_checkpoint(model2, "./temp_utils_test/test_ckpt.pth", optimizer=opt2)
    print("Loaded checkpoint info:", info)
    assert info['epoch'] == 1
    assert info['custom_data'] == "test"

    # Clean up
    # import shutil
    # shutil.rmtree("./temp_utils_test")