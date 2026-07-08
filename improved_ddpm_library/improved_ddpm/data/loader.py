# ddpm_lib/data/loader.py

from torchvision import transforms, datasets
from torch.utils.data import Dataset
import os

def load_cifar10(image_size=32, data_dir="./data", train=True) -> Dataset:
    transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])
    return datasets.CIFAR10(root=data_dir, train=train, download=True, transform=transform)

# You can add more dataset loaders here later
