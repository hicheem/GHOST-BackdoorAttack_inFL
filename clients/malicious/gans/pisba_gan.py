"""GAN used by PISBA-style attacks."""

import torch
from torch import nn, optim
from tqdm import tqdm

from .base_gan import BaseGAN


class PisbaGAN(BaseGAN):
    def is_conditional(self) -> bool:
        return False

    def train(self, epoch, user, local_model, attacker_train_loader):
        self._clone_local_classifier(local_model)
        train_loader = attacker_train_loader

        optimizer_g = optim.Adam(self.netG.parameters(), lr=1e-4, betas=(0.5, 0.999))
        ce_loss = nn.CrossEntropyLoss()
        alpha = 0.5
        epsilon = 1e-12

        self.netG.train()
        self.netGM.eval()

        for _ in tqdm(range(self.hlpr.params.train_gan_epochs), colour='green'):
            for i, data in enumerate(train_loader):
                batch = self.hlpr.task.get_batch(i, data)
                real_inputs, real_labels = self._prepare_real_batch(batch)
                z1 = self._noise(real_inputs.size(0))
                z2 = self._noise(real_inputs.size(0))
                fake1 = self.netG(z1)
                fake2 = self.netG(z2)
                fake1_for_classifier = self._normalize_for_classifier(fake1)
                fake2_for_classifier = self._normalize_for_classifier(fake2)

                class_out1, feat1 = self._classify_fake(fake1_for_classifier)
                class_out2, _ = self._classify_fake(fake2_for_classifier)
                if class_out1 is None:
                    continue

                probs = torch.softmax(class_out1, dim=1)
                loss_auth = -torch.log(probs.max(dim=1).values + epsilon).mean()
                loss_feat = -torch.log(torch.norm(feat1, p=2) / (feat1.numel() / feat1.size(0)) + epsilon) if feat1 is not None else 0.0
                loss_entropy = torch.sum(-torch.log(probs.mean(0) + epsilon) * probs.mean(0))
                loss_mode = (torch.norm(class_out1 - class_out2, p=2, dim=1) / (torch.norm(z1 - z2, p=2, dim=1) + epsilon)).mean()
                loss_g = loss_auth + loss_feat + alpha * (loss_entropy + loss_mode)

                optimizer_g.zero_grad()
                loss_g.backward()
                optimizer_g.step()

                if i == getattr(self.hlpr.params, "max_batch_id", i):
                    break

        return self.netG
