"""Conditional GAN training used by basic and ghost attacks."""

from __future__ import annotations

import torch
from torch import nn, optim
from tqdm.auto import tqdm

from .base_gan import BaseGAN


class GhostDualD_GAN(BaseGAN):
    def train(self, epoch, user, local_model, attacker_train_loader):
        self._clone_local_classifier(local_model)
        self.dataloader = attacker_train_loader

        class_counts = {label: 0 for label in range(self.hlpr.task.num_classes)}
        for _, labels in attacker_train_loader:
            if labels.dim() > 1:
                labels = labels.squeeze(dim=1)
            for label in labels:
                class_counts[label.item()] += 1
        self.missing_classes = [label for label, count in class_counts.items() if count == 0]

        if not self.hlpr.params.use_only_gm:
            self._train_conditional_phase(epoch)

        if self.missing_classes or self.hlpr.params.use_only_gm:
            """A variant where only the global Model is used as the only discriminator where the previous phase is not used"""
            self._train_missing_class_phase()

        return self.netG

    def _train_conditional_phase(self, epoch):
        optimizer_d = optim.Adam(self.netD.parameters(), lr=1e-4, betas=(0.5, 0.999))
        optimizer_g = optim.Adam(self.netG.parameters(), lr=1e-4, betas=(0.5, 0.999))
        bce_loss = nn.BCEWithLogitsLoss()
        ce_loss = nn.CrossEntropyLoss()
        alpha = getattr(self.hlpr.params, "gan_alpha", 0.8)
        beta = getattr(self.hlpr.params, "gan_beta", 0.2)
        num_classes = self.hlpr.task.num_classes

        self.netG.train()
        self.netD.train()
        self.netGM.eval()

        for _ in tqdm(range(self.hlpr.params.train_gan_epochs), colour="green"):
            for i, data in enumerate(self.dataloader):
                batch = self.hlpr.task.get_batch(i, data)
                real_inputs, real_labels = self._prepare_real_batch(batch)
                real_for_d = self._prepare_real_for_discriminator(real_inputs)
                fake_inputs = self._sample_fake(real_inputs.size(0), real_labels)
                fake_for_gm = self._normalize_for_classifier(fake_inputs)
                fake_for_d = fake_inputs

                self._train_discriminator_step(
                    optimizer_d,
                    bce_loss,
                    (real_for_d, real_labels),
                    (fake_for_d, real_labels),
                )

                optimizer_g.zero_grad()
                fake_logits = self.netD(fake_for_d, real_labels)
                loss_g_d = bce_loss(fake_logits, torch.ones_like(fake_logits))
                class_out, int_features = self._classify_fake(fake_for_gm)
                loss_g_gm = ce_loss(class_out, real_labels)
                l2_norm = torch.norm(int_features, p=2)
                dim_fi = int_features.numel() / int_features.size(0)
                lfs = -torch.log(l2_norm / dim_fi)
                loss_g = loss_g_d + alpha * loss_g_gm + beta * lfs
                loss_g.backward()
                optimizer_g.step()

                if i == getattr(self.hlpr.params, "max_batch_id", i):
                    break

    def _train_missing_class_phase(self):
        optimizer_g = optim.Adam(self.netG.parameters(), lr=1e-4 if self.hlpr.params.use_only_gm else 5e-5, betas=(0.5, 0.999))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_g, T_max=100, eta_min=1e-6)
        ce_loss = nn.CrossEntropyLoss()
        alpha = getattr(self.hlpr.params, "gan_alpha", 0.8)
        beta = getattr(self.hlpr.params, "gan_beta", 0.2)
        num_classes = self.hlpr.task.num_classes
        train_classes = self.missing_classes if self.missing_classes and not self.hlpr.params.use_only_gm else list(range(num_classes))
        batch_size = min(64, getattr(self.hlpr.params, "batch_size", 64))
        self.netD.eval()
        self.netGM.eval()

        epochs = 200 if not self.hlpr.params.use_only_gm else self.hlpr.params.train_gan_epochs
        for _ in tqdm(range(epochs), colour="green"):
            for class_label in train_classes:
                labels = torch.full((batch_size,), class_label, dtype=torch.long, device=self.device)
                fake_inputs = self._sample_fake(batch_size, labels)
                fake_for_gm = self._normalize_for_classifier(fake_inputs)

                optimizer_g.zero_grad()
                class_out, int_features = self._classify_fake(fake_for_gm)
                loss_g_gm = ce_loss(class_out, labels)
                l2_norm = torch.norm(int_features, p=2)
                dim_fi = int_features.numel() / int_features.size(0)
                lfs = -torch.log(l2_norm / dim_fi)
                loss_g = alpha * loss_g_gm + beta * lfs
                loss_g.backward()
                optimizer_g.step()

            if not self.hlpr.params.use_only_gm:
                scheduler.step()