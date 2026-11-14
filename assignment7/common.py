"""Data, device selection, and reproducibility utilities."""

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parent


def setup(seed, requested="auto"):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu"
        )
    return torch.device(requested)


def dataset(data_dir, train, augment=False):
    operations = []
    if augment:
        operations.extend([
            transforms.RandomAffine(10, translate=(0.08, 0.08), scale=(0.92, 1.08)),
            transforms.RandomPerspective(distortion_scale=0.12, p=0.25),
        ])
    operations.append(transforms.ToTensor())
    return datasets.MNIST(data_dir, train=train, download=True,
                          transform=transforms.Compose(operations))


def loader(data, batch_size, shuffle=False, seed=42):
    return DataLoader(data, batch_size=batch_size, shuffle=shuffle, num_workers=0,
                      generator=torch.Generator().manual_seed(seed))


def test_loader(data_dir, batch_size, limit=None):
    data = dataset(data_dir, train=False)
    if limit is not None:
        if not 1 <= limit <= len(data):
            raise ValueError("limit-test must be between 1 and 10000")
        data = Subset(data, range(limit))
    return loader(data, batch_size)


def save_json(path, content):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n")


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()