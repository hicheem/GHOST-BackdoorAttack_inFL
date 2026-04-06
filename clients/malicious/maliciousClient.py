"""Malicious client orchestration with separated attack and GAN logic."""

import copy
import csv
import os

import torch
from dotenv import load_dotenv

from clients.malicious.attack_runner import AttackRunner
from clients.malicious.gans.factory import create_gan
from losses.losses import SupConLoss
from utils.helper import Helper

load_dotenv()
trigger_folder = os.getenv("TRIGGER_FLD")


class MaliciousClient:
    def __init__(self, hlpr: Helper, logger=None):
        self.logger = logger
        self.hlpr = hlpr
        self.attack_runner = AttackRunner(hlpr, logger=logger, gan_factory=create_gan)

        self.SupConLoss = None
        self.contrastive_model = None
        self.client_trigger_map = self._build_dba_trigger_map(hlpr)

        if hlpr.params.attack_type == "chameleon":
            self.SupConLoss = SupConLoss().cuda()
            self.contrastive_model = self._build_contrastive_model(hlpr)
            self.attack_runner.contrastive_model = self.contrastive_model
            self.attack_runner.SupConLoss = self.SupConLoss

        self.attack_runner.build_gans()

    def _build_contrastive_model(self, hlpr: Helper):
        if hlpr.params.dataset in ["gtsrb", "cifar10", "tinyimagenet", "cifar100"]:
            from models.resnet import resnet18_backbone

            contrastive_model = resnet18_backbone(pretrained=False, norm_layer=lambda x: torch.nn.GroupNorm(32, x))
            contrastive_model.conv1 = torch.nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
            contrastive_model.maxpool = torch.nn.Identity()
        elif hlpr.params.dataset == "mnist":
            from models.simple import Net_Backbone

            contrastive_model = Net_Backbone(num_classes=hlpr.task.num_classes)
        elif hlpr.params.dataset == "medmnist":
            if hlpr.params.data_flag in ["pathmnist", "bloodmnist"]:
                from models.medmnist_simple import NetBackbone

                contrastive_model = NetBackbone(num_classes=hlpr.task.num_classes)
            else:
                from models.simple import Net_Backbone

                contrastive_model = Net_Backbone(num_classes=hlpr.task.num_classes)
        else:
            raise ValueError(f"Unsupported dataset for chameleon: {hlpr.params.dataset}")

        for param in contrastive_model.parameters():
            param.requires_grad = True
        return contrastive_model.cuda()

    def _build_dba_trigger_map(self, hlpr: Helper):
        if hlpr.params.attack_type != "dba":
            return None
        local_triggers_indices = [0, 1, 2, 3]
        malicious_client_ids = hlpr.task.malicious_client_ids
        num_triggers = len(local_triggers_indices)
        return {cid: local_triggers_indices[i % num_triggers] for i, cid in enumerate(malicious_client_ids)}

    @property
    def gans(self):
        return self.attack_runner.gans

    @property
    def gan(self):
        return self.attack_runner.gan

    @property
    def last_gan_time(self):
        return self.attack_runner.last_gan_time

    @property
    def last_attack_time(self):
        return self.attack_runner.last_attack_time

    @property
    def gan_fids(self):
        return self.attack_runner.gan_fids

    def train(self, hlpr: Helper, user, epoch, local_model, optimizer, train_loader):
        return self.attack_runner.run(user, epoch, local_model, optimizer, train_loader, hlpr.params.attack_type, dba_trigger_index=self.client_trigger_map.get(user.user_id) if self.client_trigger_map else None)

    # def save_fids(self, hlpr: Helper):
    #     if self.gan_fids is None:
    #         return
    #     out_dir = f"experiment_outcomes/{hlpr.params.gan_folder}/{hlpr.params.name}"
    #     out_path = os.path.join(out_dir, "fid_log.csv")
    #     with open(out_path, "w", newline="") as f:
    #         writer = csv.writer(f)
    #         writer.writerow(["epoch", "client_id", "fid"])
    #         for client_id, entries in self.gan_fids.items():
    #             for ep, fid in entries:
    #                 writer.writerow([ep, client_id, fid])
