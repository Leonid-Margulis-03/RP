"""CIFAR-10 dataloader at 64x64 for DINO linear-probe evaluation.

Returns (train_loader, test_loader) compatible with a ViT-Tiny/8 backbone
expecting 64x64x3 inputs normalized with ImageNet stats.

Uses torchvision.datasets.CIFAR10 (downloads from U-Toronto mirror) to avoid
the HF datasets / huggingface_hub URI-parser incompatibility seen on Colab.
"""

import os
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import CIFAR10


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# Cache location. /content is fine on Colab (ephemeral but fast); falls back to ~/.
_DEFAULT_ROOT = "/content/cifar10_data" if os.path.isdir("/content") else os.path.expanduser("~/.cache/cifar10_data")


def get_cifar10_dataloaders(seed: int = 0, rescale: int = 64, batch: int = 128,
                            num_workers: int = 4, root: str = _DEFAULT_ROOT):
    """Returns (train_loader, test_loader) for CIFAR-10 at `rescale` x `rescale`.

    Train transform: Resize + RandomHorizontalFlip + ToTensor + Normalize.
    Test  transform: Resize + ToTensor + Normalize.

    Mirrors Caron et al. 2021 B.2: light augmentation only, since the backbone
    is frozen and only the linear head trains.
    """
    torch.manual_seed(seed)
    os.makedirs(root, exist_ok=True)

    train_tf = transforms.Compose([
        transforms.Resize((rescale, rescale)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    test_tf = transforms.Compose([
        transforms.Resize((rescale, rescale)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    train_ds = CIFAR10(root=root, train=True,  download=True, transform=train_tf)
    test_ds  = CIFAR10(root=root, train=False, download=True, transform=test_tf)

    train_loader = DataLoader(
        train_ds, batch_size=batch, shuffle=True,
        num_workers=num_workers, drop_last=True, pin_memory=True,
        persistent_workers=(num_workers > 0),
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch, shuffle=False,
        num_workers=num_workers, drop_last=False, pin_memory=True,
        persistent_workers=(num_workers > 0),
    )

    return train_loader, test_loader
