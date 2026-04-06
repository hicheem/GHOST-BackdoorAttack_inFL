"""Attack execution helpers for malicious clients."""

from __future__ import annotations

import gc
import time
from collections import defaultdict

import torch

from clients.malicious.attacks.basic import train as basic_train
from clients.malicious.attacks.badsfl import train as badsfl_train
from clients.malicious.attacks.think_two import train as think_two_train
from clients.malicious.attacks.ghost import train as ghost_train
from clients.malicious.attacks.chameleon import chameleon
from clients.malicious.attacks.neurotoxin import neurotoxin_attack
from clients.malicious.attacks.pisba import train as pisba_train
from clients.malicious.attacks.dba import train as dba_train

GAN_ATTACKS = {"basic", "pisba", "badsfl", "ghost", "ghost_dualGAN", "ghost_GM_GAN", "ghost_GM_GAN_wancpt"}
SUPPORTED_ATTACKS = GAN_ATTACKS | {"chameleon", "neurotoxin", "think_two", "dba"}


class AttackRunner:
    def __init__(self, hlpr, logger=None, gan_factory=None):
        self.hlpr = hlpr
        self.logger = logger
        self.gan_factory = gan_factory
        self.gans = {}
        self.gan = None
        self.last_gan_time = 0.0
        self.last_attack_time = 0.0
        self.gan_fids = defaultdict(list) if getattr(hlpr.params, "fid_return", False) else None
        self.contrastive_model = None
        self.SupConLoss = None

    def build_gans(self):
        if not self.hlpr.params.use_gan or self.gan_factory is None:
            return
        if self.hlpr.params.use_global_gan or self.hlpr.params.attack_type in {"badsfl", "pisba"}:
            # Create a single global GAN instance
            self.gans[0] = self.gan_factory(self.hlpr, mal_client_id=0)
        else:
            for mal_id in self.hlpr.task.malicious_client_ids:
                if mal_id not in self.gans:
                    self.gans[mal_id] = self.gan_factory(self.hlpr, mal_client_id=mal_id)

    def _get_gan(self, user_id):
        if not self.gans:
            return None
        key = 0 if self.hlpr.params.use_global_gan or self.hlpr.params.attack_type in {"badsfl", "pisba"} else user_id
        gan = self.gans.get(key)
        self.gan = gan
        return gan

    def _prepare_gan_loader(self, train_loader, gan, epoch):
        if gan is None:
            return train_loader
        _, augmented_loader = self.hlpr.task.complete_train_loader_fixed_samples(train_loader, gan, epoch=epoch)
        return augmented_loader

    def run(self, user, epoch, local_model, optimizer, train_loader, attack_type, dba_trigger_index):
        self.hlpr.params.running_losses = defaultdict(list)
        self.hlpr.params.running_scales = defaultdict(list)
        self.last_gan_time = 0.0
        self.last_attack_time = 0.0

        if attack_type not in SUPPORTED_ATTACKS:
            raise NotImplementedError(
                f"Attack type '{attack_type}' is not supported. "
                f"Available attacks: {', '.join(sorted(SUPPORTED_ATTACKS))}"
            )

        gan = None
        if self.hlpr.params.use_gan and attack_type in GAN_ATTACKS:
            gan = self._get_gan(user.user_id)
            t_gan = time.perf_counter()
            gan.train(epoch, user, local_model, train_loader)
            self.last_gan_time = time.perf_counter() - t_gan
            if self.gan_fids is not None and getattr(gan, "last_fid", None) is not None:
                key = 0 if self.hlpr.params.use_global_gan or self.hlpr.params.attack_type in {"badsfl", "pisba"} else user.user_id
                self.gan_fids[key].append((epoch, float(gan.last_fid)))
            try:
                if torch.cuda.is_available():
                    for attr in ("netG", "netD", "netGM"):
                        module = getattr(gan, attr, None)
                        if module is not None:
                            for param in module.parameters():
                                param.grad = None
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
            except Exception:
                pass
            gc.collect()

        t_attack = time.perf_counter()

        # Execute the appropriate attack
        if attack_type == "ghost" or attack_type == "ghost_GM_GAN_wancpt":
            # DualGAN-based and anticipation attack
            local_model = ghost_train(self.hlpr, epoch, local_model, train_loader, gan)

        elif attack_type == "basic" or attack_type in {"ghost_dualGAN", "ghost_GM_GAN"}:
            attack_loader = self._prepare_gan_loader(train_loader, gan, epoch)
            local_model = basic_train(
                self.hlpr, local_model, optimizer, attack_loader, trigger_index=None
            )
        elif attack_type == "badsfl":
            local_model = badsfl_train(
                self.hlpr, local_model, optimizer, train_loader, gan, epoch=epoch
            )
        elif attack_type == "pisba":
            local_model = pisba_train(
                self.hlpr, epoch, local_model, optimizer, train_loader, gan
            )
        elif attack_type == "think_two":
            # anticipation attack
            local_model = think_two_train(self.hlpr, epoch, local_model, train_loader, None)
        elif attack_type == "chameleon":
            local_model = chameleon(
                self.hlpr, epoch, local_model, self.contrastive_model,
                train_loader, self.SupConLoss, self.logger
            )
        elif attack_type == "neurotoxin":
            neurotoxin_attack(
                self.hlpr, epoch, local_model, train_loader,
                self.hlpr.task.criterion, ratio=0.95
            )
        elif attack_type == "dba":
            local_model = dba_train(
                self.hlpr, local_model, optimizer, train_loader, trigger_index=dba_trigger_index
            )

        self.last_attack_time = time.perf_counter() - t_attack
        return local_model
