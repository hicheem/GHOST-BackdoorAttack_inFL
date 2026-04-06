"""Common utilities for lightweight malicious GAN implementations."""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod

import torch
import torch.nn.functional as F
from torch import nn, optim
from torch.utils.data import DataLoader

from clients.malicious.gans.components import (
    ConditionalGenerator,
    GanShapeConfig,
    ImageDiscriminator,
    SimpleImageDataset,
    UnconditionalGenerator,
    infer_image_channels,
)


class BaseGAN(ABC):
    def __init__(self, hlpr, mal_client_id=None):
        self.hlpr = hlpr
        self.device = torch.device(hlpr.params.device)
        self.dataset = hlpr.params.dataset
        self.data_flag = getattr(hlpr.params, "data_flag", None)
        self.mal_client_id = mal_client_id
        self.last_fid = None
        self.netGM = None

        image_size = 28 if ( self.dataset == "mnist" or self.dataset == "medmnist" ) else 32
        self.cfg = GanShapeConfig(
            image_channels=infer_image_channels(self.dataset, self.data_flag),
            image_size=image_size,
            latent_dim=100,
            num_classes=hlpr.task.num_classes,
            conditional=self.is_conditional(),
        )
        self.netG = self._build_generator().to(self.device)
        self.netD = ImageDiscriminator(self.cfg, conditional=self.is_conditional()).to(self.device)

    def is_conditional(self) -> bool:
        return self.hlpr.params.attack_type not in {"pisba", "badsfl"}

    def _build_generator(self):
        if self.is_conditional():
            return ConditionalGenerator(self.cfg)
        return UnconditionalGenerator(self.cfg)

    def _clone_local_classifier(self, local_model):
        self.netGM = copy.deepcopy(local_model).to(self.device).eval()
        if self.hlpr.params.attack_type == "badsfl":
            if self.dataset == "mnist":
                self.netGM.fc2 = nn.Linear(128, 2).to(self.device).eval()
            elif self.dataset in {"cifar10", "gtsrb", "cifar100"}:
                self.netGM.fc = nn.Linear(512, 2).to(self.device).eval()
        return self.netGM

    def _noise(self, batch_size):
        return torch.randn(batch_size, self.cfg.latent_dim, device=self.device)

    def _dataset_mean_std(self):
        if self.dataset == "mnist" or (self.dataset == "medmnist" and self.data_flag in {"octmnist", "organamnist"}):
            mean = torch.tensor([0.1307], device=self.device)
            std = torch.tensor([0.3081], device=self.device)
        elif self.dataset == "cifar10":
            mean = torch.tensor([0.4914, 0.4822, 0.4465], device=self.device)
            std = torch.tensor([0.2023, 0.1994, 0.2010], device=self.device)
        elif self.dataset == "gtsrb":
            mean = torch.tensor([0.3403, 0.3121, 0.3214], device=self.device)
            std = torch.tensor([0.2724, 0.2608, 0.2669], device=self.device)
        else:
            mean = torch.tensor([0.5] * self.cfg.image_channels, device=self.device)
            std = torch.tensor([0.5] * self.cfg.image_channels, device=self.device)
        return mean, std

    def _denormalize_real_inputs(self, x):
        if self.dataset == "mnist" or (self.dataset == "medmnist" and self.data_flag in {"octmnist", "organamnist"}):
            return x * 0.3081 + 0.1307
        if self.dataset == "cifar10":
            mean = torch.tensor([0.4914, 0.4822, 0.4465], device=x.device)[:, None, None]
            std = torch.tensor([0.2023, 0.1994, 0.2010], device=x.device)[:, None, None]
            return x * std + mean
        if self.dataset == "gtsrb":
            mean = torch.tensor([0.3403, 0.3121, 0.3214], device=x.device)[:, None, None]
            std = torch.tensor([0.2724, 0.2608, 0.2669], device=x.device)[:, None, None]
            return x * std + mean
        return x

    def _discriminator_normalize(self, x):
        mean = torch.tensor([0.5] * self.cfg.image_channels, device=x.device)[:, None, None]
        std = torch.tensor([0.5] * self.cfg.image_channels, device=x.device)[:, None, None]
        return (x - mean) / std

    def _prepare_real_for_discriminator(self, real_inputs):
        return self._discriminator_normalize(self._denormalize_real_inputs(real_inputs))

    def _normalize_for_classifier(self, fake):
        mean, std = self._dataset_mean_std()
        fake = ((fake + 1) / 2).clamp(0, 1)
        if fake.size(1) == 1:
            mean = mean.view(1, 1, 1)
            std = std.view(1, 1, 1)
        else:
            mean = mean.view(-1, 1, 1)
            std = std.view(-1, 1, 1)
        return (fake - mean) / std

    def _discriminator_inputs(self, real_inputs, fake_inputs, labels=None):
        if self.is_conditional():
            return (real_inputs, labels), (fake_inputs, labels)
        return real_inputs, fake_inputs

    def _sample_fake(self, batch_size, labels=None):
        if self.is_conditional():
            return self.netG(self._noise(batch_size), labels)
        return self.netG(self._noise(batch_size))

    def _prepare_real_batch(self, batch):
        real_inputs = batch.inputs.to(self.device)
        real_labels = batch.labels.to(self.device)
        if real_labels.dim() > 1:
            real_labels = real_labels.squeeze(dim=1)
        return real_inputs, real_labels

    def _classify_fake(self, fake):
        if self.netGM is None:
            return None, None
        if hasattr(self.netGM, "forward_wf"):
            return self.netGM.forward_wf(fake)
        return self.netGM(fake), None

    def generate_data(self, epoch, num_classes, num_samples_per_class, batch_size, return_loader):
        generated_data = []
        generated_labels = []

        for class_label in range(num_classes):
            samples = 0
            while samples < num_samples_per_class:
                current_batch = min(batch_size, num_samples_per_class - samples)
                labels = torch.full((current_batch,), class_label, dtype=torch.long, device=self.device)
                with torch.no_grad():
                    fake = self._sample_fake(current_batch, labels)
                    fake = ((fake + 1) / 2).clamp(0, 1)
                generated_data.append(fake.cpu())
                generated_labels.append(labels.cpu())
                samples += current_batch

        generated_data = torch.cat(generated_data, dim=0)
        generated_labels = torch.cat(generated_labels, dim=0)

        if return_loader:
            dataset = SimpleImageDataset(generated_data, generated_labels, transform=self.hlpr.task.transform_data_train)
            return DataLoader(dataset, batch_size=batch_size, shuffle=True)

        return generated_data, generated_labels

    def _train_discriminator_step(self, optimizer_d, criterion, real_inputs, fake_inputs):
        real_batch = real_inputs
        fake_batch = fake_inputs
        real_labels = None
        fake_real_labels = None
        if isinstance(real_inputs, tuple):
            real_batch, real_labels = real_inputs
        if isinstance(fake_inputs, tuple):
            fake_batch, fake_real_labels = fake_inputs

        fake_batch = fake_batch.detach()

        real_logits = self.netD(real_batch, real_labels)
        fake_logits = self.netD(fake_batch, fake_real_labels)
        real_targets = torch.ones_like(real_logits)
        fake_targets = torch.zeros_like(fake_logits)
        loss_d = criterion(real_logits, real_targets) + criterion(fake_logits, fake_targets)
        optimizer_d.zero_grad()
        loss_d.backward()
        optimizer_d.step()
        return loss_d.detach()

    def _generator_adv_loss(self, fake_inputs, labels, criterion, use_classifier_loss=True):
        adv_inputs = fake_inputs
        adv_labels = labels
        if self.is_conditional():
            adv_inputs = fake_inputs
            adv_labels = labels
        adv_logits = self.netD(adv_inputs, adv_labels if self.is_conditional() else None)
        loss = criterion(adv_logits, torch.ones_like(adv_logits))
        if use_classifier_loss and self.netGM is not None:
            classifier_inputs = self._normalize_for_classifier(fake_inputs)
            class_out, _ = self._classify_fake(classifier_inputs)
            if class_out is not None:
                loss = loss + torch.nn.CrossEntropyLoss()(class_out, labels)
        return loss

    @abstractmethod
    def train(self, epoch, user, local_model, attacker_train_loader):
        raise NotImplementedError
