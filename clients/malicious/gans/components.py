"""Lightweight GAN building blocks used by malicious attacks."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.data import Dataset
from torchvision import transforms


@dataclass(frozen=True)
class GanShapeConfig:
    image_channels: int
    image_size: int
    latent_dim: int
    num_classes: int
    conditional: bool


def infer_image_channels(dataset: str, data_flag: str | None = None) -> int:
    if dataset == "mnist":
        return 1
    if dataset == "medmnist" and data_flag in {"octmnist", "organamnist"}:
        return 1
    return 3


class SimpleImageDataset(Dataset):
    def __init__(self, images, labels, transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform or transforms.ToTensor()
        self.to_pil_image = transforms.ToPILImage()

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = self.images[idx]
        label = self.labels[idx]
        image = self.to_pil_image(image)
        image = self.transform(image)
        return image, label


class ConditionalGenerator(nn.Module):
    def __init__(self, config: GanShapeConfig):
        super().__init__()
        self.config = config
        input_dim = config.latent_dim + config.num_classes
        if config.image_size == 28:
            self.start_size = 7
            self.project = nn.Linear(input_dim, 256 * self.start_size * self.start_size)
            self.layers = nn.Sequential(
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, config.image_channels, kernel_size=3, padding=1),
                nn.Tanh(),
            )
        else:
            self.start_size = 4
            self.project = nn.Linear(input_dim, 256 * self.start_size * self.start_size)
            self.layers = nn.Sequential(
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.ConvTranspose2d(64, config.image_channels, kernel_size=4, stride=2, padding=1),
                nn.Tanh(),
            )

    def forward(self, noise, labels):
        if labels.dim() == 1:
            labels = nn.functional.one_hot(labels, self.config.num_classes).float()
        labels = labels.to(noise.device)
        x = torch.cat([noise, labels], dim=1)
        x = self.project(x)
        x = x.view(x.size(0), 256, self.start_size, self.start_size)
        return self.layers(x)


class UnconditionalGenerator(nn.Module):
    def __init__(self, config: GanShapeConfig):
        super().__init__()
        self.config = config
        if config.image_size == 28:
            self.start_size = 7
            self.project = nn.Linear(config.latent_dim, 256 * self.start_size * self.start_size)
            self.layers = nn.Sequential(
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, config.image_channels, kernel_size=3, padding=1),
                nn.Tanh(),
            )
        else:
            self.start_size = 4
            self.project = nn.Linear(config.latent_dim, 256 * self.start_size * self.start_size)
            self.layers = nn.Sequential(
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.ConvTranspose2d(64, config.image_channels, kernel_size=4, stride=2, padding=1),
                nn.Tanh(),
            )

    def forward(self, noise):
        x = self.project(noise)
        x = x.view(x.size(0), 256, self.start_size, self.start_size)
        return self.layers(x)


class ImageDiscriminator(nn.Module):
    def __init__(self, config: GanShapeConfig, conditional: bool = False):
        super().__init__()
        self.config = config
        self.conditional = conditional
        self.image_channels = config.image_channels
        self.channels = config.image_channels + (config.num_classes if conditional else 0)
        channels = self.channels
        if config.image_size == 28:
            self.features = nn.Sequential(
                nn.Conv2d(channels, 64, kernel_size=4, stride=2, padding=1),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(128),
                nn.LeakyReLU(0.2, inplace=True),
            )
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(128 * 7 * 7, 1),
            )
        else:
            self.features = nn.Sequential(
                nn.Conv2d(channels, 64, kernel_size=4, stride=2, padding=1),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(128),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(256),
                nn.LeakyReLU(0.2, inplace=True),
            )
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(256 * 4 * 4, 1),
            )

    def forward(self, x, labels=None):
        if self.conditional and labels is not None:
            if labels.dim() == 1:
                labels = nn.functional.one_hot(labels, self.config.num_classes).float()
            labels = labels.to(x.device)
            labels = labels.view(labels.size(0), labels.size(1), 1, 1)
            labels = labels.expand(-1, -1, x.size(2), x.size(3))
            x = torch.cat([x, labels], dim=1)
        x = self.features(x)
        return self.classifier(x).squeeze(1)
