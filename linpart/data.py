"""Images of the benchmarks and the augmentation of the training images."""
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import CenterCrop, Compose, InterpolationMode, Normalize, Resize, ToTensor

NORMALIZE = Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


def training_transform(size):
    """Resizes the shorter side and cuts out the central square."""
    return Compose([Resize(size, InterpolationMode.BICUBIC), CenterCrop(size), ToTensor(), NORMALIZE])


def evaluation_transform(size):
    """Resizes the whole image to a square."""
    return Compose([Resize((size, size), InterpolationMode.BICUBIC), ToTensor(), NORMALIZE])


class Images(Dataset):
    """Images of a split, in the order in which prepare.py listed them."""

    def __init__(self, metadata, split, transform):
        folder = Path(metadata)
        self.paths = [folder / path for path in json.loads((folder / f"{split}_images.json").read_text())]
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            return self.transform(image.convert("RGB")).half()  # half precision, for a faster transfer to the GPU


def make_loader(images, batch_size, workers, **options):
    return DataLoader(images, batch_size=batch_size, num_workers=workers, pin_memory=torch.cuda.is_available(),
                      persistent_workers=workers > 0, **options)


def augment(images, config):
    """Random flip and affine map of each image, with reflection padding.

    Also returns a mask [B, H, W] of the pixels that were not filled by reflection.
    """
    B, device = len(images), images.device
    flip = torch.rand(B, device=device) < config.aug_flip
    angle = (torch.rand(B, device=device) * 2 - 1) * math.radians(config.aug_degrees)
    x = (torch.rand(B, device=device) * 2 - 1) * config.aug_translation
    y = (torch.rand(B, device=device) * 2 - 1) * config.aug_translation
    low, high = config.aug_scale
    scale = torch.rand(B, device=device) * (high - low) + low
    cos, sin = torch.cos(angle) / scale, torch.sin(angle) / scale
    theta = torch.stack([torch.stack([cos, -sin, x], -1), torch.stack([sin, cos, y], -1)], 1)
    # The training step calls this function under autocast, which computes the grid in bfloat16 and thereby moves
    # the sampled positions by 0.3 pixels on average. All results of the paper were obtained in this way.
    grid = F.affine_grid(theta, images.shape, align_corners=False)
    images = torch.where(flip[:, None, None, None], images.flip(-1), images)
    images = F.grid_sample(images.float(), grid, padding_mode="reflection", align_corners=False)
    return images, (grid.abs() <= 1).all(-1)
