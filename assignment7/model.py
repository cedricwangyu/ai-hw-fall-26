"""Checkpoint-compatible CNN with differentiable input normalization."""

import torch
from torch import nn


class MnistCNN(nn.Module):
    def __init__(self, dropout=0.25):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32),
            nn.ReLU(inplace=True), nn.Conv2d(32, 32, 3, padding=1),
            nn.ReLU(inplace=True), nn.MaxPool2d(2), nn.Dropout2d(dropout / 2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64),
            nn.ReLU(inplace=True), nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(inplace=True), nn.MaxPool2d(2), nn.Dropout2d(dropout),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(64 * 7 * 7, 128), nn.ReLU(inplace=True),
            nn.Dropout(dropout), nn.Linear(128, 10),
        )

    def forward(self, images):
        return self.classifier(self.features((images - 0.1307) / 0.3081))


def load_model(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = MnistCNN(checkpoint.get("dropout", 0.25)).to(device)
    model.load_state_dict(checkpoint["model_state"])
    return model.eval(), checkpoint