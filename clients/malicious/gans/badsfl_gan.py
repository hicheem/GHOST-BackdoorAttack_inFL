"""GAN used by the BadSFL attack."""

import copy

import torch
from torch import nn, optim
from tqdm.auto import tqdm

from .base_gan import BaseGAN


class BadSflGAN(BaseGAN):
    def is_conditional(self) -> bool:
        return False

    def _disc_head_attr(self):
        """ Get head attribute name."""
        if self.dataset == "mnist":
            return "fc2"
        if self.dataset in {"cifar10", "gtsrb", "cifar100"}:
            return "fc"
        return None

    def train(self, epoch, user, local_model, attacker_train_loader):
        # Save discriminator head weights before overwriting netGM
        saved_head_state = None
        attr = self._disc_head_attr()
        if self.netGM is not None and attr is not None and hasattr(self.netGM, attr):
            saved_head_state = copy.deepcopy(getattr(self.netGM, attr).state_dict())

        self._clone_local_classifier(local_model)

        # Restore discriminator head weights from the previous round
        if saved_head_state is not None and attr is not None and hasattr(self.netGM, attr):
            getattr(self.netGM, attr).load_state_dict(saved_head_state)
        _, train_loader = self.hlpr.task.complete_train_loader_fixed_samples(attacker_train_loader, self, epoch=epoch)

        optimizer_g = optim.Adam(self.netG.parameters(), lr=1e-4, betas=(0.5, 0.999))
        optimizer_d = optim.Adam(self.netGM.parameters(), lr=1e-4, betas=(0.5, 0.999))
        criterion = nn.CrossEntropyLoss()

        self.netG.train()
        self.netGM.train()

        real_label = torch.ones(1, dtype=torch.long, device=self.device)
        fake_label = torch.zeros(1, dtype=torch.long, device=self.device)

        for _ in tqdm(range(self.hlpr.params.train_gan_epochs), colour="green", desc=f"Training GAN BadSFL"):
            for i, data in enumerate(train_loader):
                batch = self.hlpr.task.get_batch(i, data)
                real_inputs, _ = self._prepare_real_batch(batch)
                b = real_inputs.size(0)

                # --- Step discriminator (netGM) ---
                fake_inputs_d = self._sample_fake(b).detach()
                fake_for_disc = self._normalize_for_classifier(fake_inputs_d)

                optimizer_d.zero_grad()
                real_out, _ = self._classify_fake(real_inputs)
                fake_out, _ = self._classify_fake(fake_for_disc)
                if real_out is None or fake_out is None:
                    continue
                loss_d = criterion(real_out, real_label.expand(b)) + criterion(fake_out, fake_label.expand(b))
                loss_d.backward()
                optimizer_d.step()

                # --- Step generator (netG) ---
                fake_inputs_g = self._sample_fake(b)
                fake_for_gen = self._normalize_for_classifier(fake_inputs_g)

                optimizer_g.zero_grad()
                class_out, _ = self._classify_fake(fake_for_gen)
                if class_out is None:
                    continue
                loss_g = criterion(class_out, real_label.expand(b))
                loss_g.backward()
                optimizer_g.step()

                if i == getattr(self.hlpr.params, "max_batch_id", i):
                    break

        return self.netG
