import torch
from torchvision import datasets, transforms
from torchmetrics.image.fid import FrechetInceptionDistance
from torchvision.io import read_image
from torch.utils.data import DataLoader, Dataset
import os
from tqdm import tqdm

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class GeneratedImagesDataset(Dataset):
    def __init__(self, image_folder, image_size=299):
        self.paths = sorted([
            os.path.join(image_folder, f) for f in os.listdir(image_folder)
            if f.lower().endswith(('.png', '.jpg', '.jpeg'))
        ])
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.Lambda(lambda x: x[:3] if x.shape[0] == 1 else x),
            transforms.ConvertImageDtype(torch.float32),
            transforms.Normalize([0.5] * 3, [0.5] * 3),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = read_image(self.paths[idx]) / 255.0
        return self.transform(img)

def get_cifar10_loader(batch_size=64):
    transform = transforms.Compose([
        transforms.Resize((299, 299)),
        transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3),
    ])
    dataset = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False)

def compute_fid(real_loader, gen_loader):
    fid = FrechetInceptionDistance(feature=2048).to(DEVICE)

    for real_imgs, _ in tqdm(real_loader, desc="Real CIFAR-10"):
        fid.update(real_imgs.to(DEVICE), real=True)

    for gen_imgs in tqdm(gen_loader, desc="Generated Samples"):
        fid.update(gen_imgs.to(DEVICE), real=False)

    score = fid.compute().item()
    print(f"\n✅ FID Score: {score:.4f}")
    return score

if __name__ == "__main__":
    # Update this to your folder path
    GENERATED_FOLDER = "C:\Users\misbu\OneDrive\Desktop\improved_ddpm_library\improved_ddpm\generated_samples_cifar10_improved"

    # Dataloaders
    real_loader = get_cifar10_loader(batch_size=64)
    gen_dataset = GeneratedImagesDataset(GENERATED_FOLDER)
    gen_loader = DataLoader(gen_dataset, batch_size=64, shuffle=False)

    # Compute FID
    compute_fid(real_loader, gen_loader)
