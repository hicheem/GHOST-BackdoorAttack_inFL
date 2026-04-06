"""
FedFM-MTL : Feature Map-based Backdoor Detection for Federated Learning.

Implémentation pour le framework federated_run_backdoor, adaptée depuis
le notebook fedfm_mtl.ipynb.

Référence : FedFM-MTL paper
  - FMS (Feature Map Stability)  : Eq. 8 & 9
  - FMD (Feature Map Diversity)  : Eq. 10 & 11
  - Score d'anomalie             : Eq. 12
  - Dynamic Weighting Mechanism  : Eq. 13 & 14
  - Seuillage                    : Eq. 15

Usage (configs YAML / CSV) :
    defense: FedFM

Hyperparamètres optionnels dans Params (tous ont des valeurs par défaut) :
    fedfm_top_k            : float  (défaut 0.30)  top-k% feature maps → masque
    fedfm_lambda_sparse    : float  (défaut 2e-4)  pénalité L1 sur les gates
    fedfm_gate_lr          : float  (défaut 0.20)  LR pour l'optimisation des gates
    fedfm_gate_epochs      : int    (défaut 30)    epochs d'optimisation des gates
    fedfm_beta             : float  (défaut 0.70)  poids FMS vs FMD dans le score
    fedfm_gamma            : float  (défaut 0.50)  poids historique dans DWM
    fedfm_server_data_size : int    (défaut 10)    nb d'échantillons serveur
    fedfm_max_conv_layers  : int    (défaut 2)     nb max de couches conv analysées
"""

import math
from copy import deepcopy
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import logging
import os

from defenses.fedavg import FedAvg

logger = logging.getLogger('logger')
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'


class FedFM(FedAvg):
    """
    Défense FedFM-MTL.

    Pour chaque round :
      1. Optimise des gates multiplicatifs sur les couches Conv pour chaque
         modèle client (eq. 5-6) → identifie les feature maps importantes.
      2. Convertit les gates en masque binaire top-k% (eq. 7).
      3. Calcule FMS (stabilité intra-client) et FMD (diversité inter-clients).
      4. Calcule un score d'anomalie combiné avec l'historique (DWM).
      5. Exclut les clients dépassant le seuil, puis fait FedAvg sur les restants.
    """

    # ── Hyperparamètres par défaut ────────────────────────────────────────────
    top_k_percent: float   = 0.30
    lambda_sparse: float   = 2e-4
    gate_lr: float         = 0.20
    gate_epochs: int       = 60
    beta: float            = 1.0
    gamma: float           = 0.50
    server_data_size: int  = 10
    max_conv_layers: int   = 2

    def __init__(self, params) -> None:
        super().__init__(params)

        # Surcharger les hyperparamètres si présents dans params
        for attr, pname in [
            ('top_k_percent',   'fedfm_top_k'),
            ('lambda_sparse',   'fedfm_lambda_sparse'),
            ('gate_lr',         'fedfm_gate_lr'),
            ('gate_epochs',     'fedfm_gate_epochs'),
            ('beta',            'fedfm_beta'),
            ('gamma',           'fedfm_gamma'),
            ('server_data_size','fedfm_server_data_size'),
            ('max_conv_layers', 'fedfm_max_conv_layers'),
        ]:
            if hasattr(params, pname):
                setattr(self, attr, getattr(params, pname))

        # Historique des scores d'anomalie combinés par client_id
        self.historical_AS: Dict[int, float] = {}
        self.current_round: int = 0

    # =========================================================================
    # Utilitaires : couches Conv
    # =========================================================================

    def _get_conv_layer_names(self, model: nn.Module) -> List[str]:
        """
        Retourne les noms des premières `max_conv_layers` couches Conv2d
        trouvées dans le modèle (ordre de forward pass).
        """
        names = []
        for name, module in model.named_modules():
            if isinstance(module, nn.Conv2d):
                names.append(name)
                if len(names) >= self.max_conv_layers:
                    break
        return names

    def _get_module_by_name(self, model: nn.Module, name: str) -> Optional[nn.Module]:
        """Récupère un sous-module par son chemin pointé."""
        parts = name.split('.')
        module = model
        for p in parts:
            module = getattr(module, p, None)
            if module is None:
                return None
        return module

    # =========================================================================
    # Gate optimization  (Eq. 5 & 6 du papier)
    # =========================================================================

    def _optimize_gates(
        self,
        model: nn.Module,
        sample_img: torch.Tensor,
        conv_names: List[str],
    ) -> Dict[str, torch.Tensor]:
        """
        Optimise des gates G pour un échantillon donné :

            min J = CrossEntropy(f(s), f(s, G)) + lambda * ||G||_1

        Les gates sont appliqués sur les sorties des couches Conv via des hooks.

        Returns
        -------
        Dict[layer_name -> gate_tensor (détaché, sur CPU)]
        """
        model.eval()
        device = self.params.device
        img = sample_img.unsqueeze(0).to(device)   # [1, C, H, W]

        # ── Étape 1 : Déterminer le nombre de feature maps par couche ──
        feature_map_sizes: Dict[str, int] = {}
        probe_hooks = []
        for name in conv_names:
            module = self._get_module_by_name(model, name)
            if module is None:
                continue
            def _size_hook(lname):
                def hook(m, inp, out):
                    feature_map_sizes[lname] = out.shape[1]
                return hook
            probe_hooks.append(module.register_forward_hook(_size_hook(name)))

        with torch.no_grad():
            _ = model(img)
        for h in probe_hooks:
            h.remove()

        valid_names = [n for n in conv_names if n in feature_map_sizes]
        if not valid_names:
            return {}

        # ── Étape 2 : Sortie de référence ──
        with torch.no_grad():
            ref_output = model(img)
        target = ref_output.argmax(dim=1)   # classe prédite avant masquage

        # ── Étape 3 : Initialiser les gates (1 gate par feature map) ──
        gates: Dict[str, torch.Tensor] = {
            name: torch.ones(
                feature_map_sizes[name],
                requires_grad=True,
                device=device,
            )
            for name in valid_names
        }

        gate_optimizer = optim.SGD(list(gates.values()), lr=self.gate_lr)
        criterion = nn.CrossEntropyLoss()

        # ── Étape 4 : Optimisation ──
        for _ in range(self.gate_epochs):
            gate_optimizer.zero_grad()

            # # Appliquer les gates via forward hooks
            # active_hooks = []
            # for name in valid_names:
            #     module = self._get_module_by_name(model, name)
            #     if module is None:
            #         continue
            #     gate = gates[name]
            #     def _gate_hook(g):
            #         def hook(m, inp, out):
            #             # out : [B, C, H, W],  g : [C]
            #             return out * g.view(1, -1, 1, 1)
            #         return hook
            #     active_hooks.append(module.register_forward_hook(_gate_hook(gate)))

            # gated_output = model(img)

            # for h in active_hooks:
            #     h.remove()

            gated_output = model.forward_with_gates(img, gates)

            loss_fidelity = criterion(gated_output, target)
            loss_sparse   = self.lambda_sparse * sum(
                g.abs().sum() for g in gates.values()
            )
            J = loss_fidelity + loss_sparse
            J.backward()
            gate_optimizer.step()

            # Contrainte non-négativité (gates >= 0)
            with torch.no_grad():
                for g in gates.values():
                    g.clamp_(min=0.0)

        return {k: v.detach().cpu() for k, v in gates.items()}

    # =========================================================================
    # Gates → masque binaire  (Eq. 7)
    # =========================================================================

    def _gates_to_mask(
        self, gates: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """
        Convertit les gates en masque binaire.
        Top-k% des feature maps par couche → 1, le reste → 0.
        """
        mask: Dict[str, torch.Tensor] = {}
        for layer_name, gate_values in gates.items():
            n_maps = len(gate_values)
            n_top  = max(1, int(n_maps * self.top_k_percent))
            topk_indices = gate_values.topk(n_top).indices
            layer_mask   = torch.zeros(n_maps)
            layer_mask[topk_indices] = 1.0
            mask[layer_name] = layer_mask
        return mask

    def _compute_masks_for_model(
        self,
        model: nn.Module,
        server_data: List,
        conv_names: List[str],
    ) -> List[Dict[str, torch.Tensor]]:
        """
        Génère un masque par échantillon du dataset serveur.
        Retourne une liste de dicts {layer_name -> binary_mask}.
        """
        masks = []
        for img, _ in server_data:
            gates = self._optimize_gates(model, img, conv_names)
            if gates:
                masks.append(self._gates_to_mask(gates))
        return masks

    # =========================================================================
    # FMS : Feature Map Stability  (Eq. 8 & 9)
    # =========================================================================

    def _compute_FMS(
        self, masks: List[Dict[str, torch.Tensor]]
    ) -> float:
        """
        FMS = |feature maps importantes dans TOUS les samples|
              / |feature maps importantes dans AU MOINS UN sample|

        Score élevé → les mêmes feature maps sont actives pour tout input
                    → comportement suspect (backdoor multi-tâche).
        """
        if not masks:
            return 0.0

        n_samples = len(masks)

        # num[l,p] = nombre d'échantillons pour lesquels la feature map (l,p) est active
        num: Dict[str, torch.Tensor] = {}
        for layer_name in masks[0].keys():
            stacked = torch.stack([m[layer_name] for m in masks])  # [S, n_maps]
            num[layer_name] = stacked.sum(dim=0)                    # [n_maps]

        count_all = sum(
            (num[l] >= n_samples).sum().item() for l in num
        )
        count_any = sum(
            (num[l] >= 1).sum().item() for l in num
        )
        return count_all / count_any if count_any > 0 else 0.0

    # =========================================================================
    # FMD : Feature Map Diversity  (Eq. 10 & 11)
    # =========================================================================

    @staticmethod
    def _mask_to_vector(mask: Dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.cat([v.float() for v in mask.values()])

    def _compute_ED(
        self,
        masks_i: List[Dict[str, torch.Tensor]],
        masks_j: List[Dict[str, torch.Tensor]],
    ) -> float:
        """
        ED(i, j) = Σ_s  ||mask_i^s − mask_j^s||_2   (Eq. 10)
        """
        total = 0.0
        for mi, mj in zip(masks_i, masks_j):
            vi = self._mask_to_vector(mi)
            vj = self._mask_to_vector(mj)
            total += torch.norm(vi - vj, p=2).item()
        return total

    def _compute_FMD(
        self, all_masks: List[List[Dict[str, torch.Tensor]]]
    ) -> List[float]:
        """
        FMD_i = (1/N) * Σ_{j≠i} ED(i, j)   (Eq. 11)

        Score élevé → masques éloignés des autres → client potentiellement bénin.
        """
        n = len(all_masks)
        fmd_scores = []
        for i in range(n):
            total_ed = sum(
                self._compute_ED(all_masks[i], all_masks[j])
                for j in range(n) if j != i
            )
            fmd_scores.append(total_ed / n)
        return fmd_scores

    # =========================================================================
    # Agrégation principale
    # =========================================================================

    def aggr(
        self,
        hlpr,
        weight_accumulator,
        global_model: nn.Module,
        round_participants,
    ):
        """
        FedFM-MTL aggregation :

        1.  Charger les mises à jour de chaque client, reconstruire le modèle local.
        2.  Calculer les masques de feature maps via gate optimization.
        3.  Calculer FMS + FMD.
        4.  Score d'anomalie + Dynamic Weighting Mechanism (DWM).
        5.  Seuillage → exclure les clients malveillants détectés.
        6.  FedAvg sur les clients restants.
        """
        self.current_round += 1
        participant_ids = [u.user_id for u in round_participants]
        n               = len(participant_ids)
        device          = self.params.device

        # ── Initialiser l'historique pour les nouveaux clients ──
        for cid in participant_ids:
            if cid not in self.historical_AS:
                self.historical_AS[cid] = 0.0

        # ── Récupérer les données serveur depuis test_loader ──
        server_data: List = []
        try:
            for imgs, labels in hlpr.task.test_loader:
                for i in range(len(imgs)):
                    server_data.append((imgs[i].cpu(), labels[i].item()))
                    if len(server_data) >= self.server_data_size:
                        break
                if len(server_data) >= self.server_data_size:
                    break
        except Exception as exc:
            logger.warning(f'FedFM: Impossible de récupérer les données serveur : {exc}')

        if not server_data:
            logger.warning('FedFM: Aucune donnée serveur disponible → fallback FedAvg.')
            for uid in participant_ids:
                update_path = 'experiment_outcomes/defense_FedFM/saved_updates_{0}/update_{1}.pth'.format(
                    hlpr.params.paramId, uid,
                )
                loaded_params = torch.load(update_path, map_location=device)
                self.accumulate_weights(
                    weight_accumulator,
                    {k: v.to(device) for k, v in loaded_params.items()},
                )
            return weight_accumulator

        # ── Identifier les couches Conv à analyser ──
        conv_names = self._get_conv_layer_names(global_model)
        if not conv_names:
            logger.warning('FedFM: Aucune couche Conv2d trouvée → fallback FedAvg.')
            for uid in participant_ids:
                update_path = 'experiment_outcomes/defense_FedFM/saved_updates_{0}/update_{1}.pth'.format(
                    hlpr.params.paramId, uid,
                )
                loaded_params = torch.load(update_path, map_location=device)
                self.accumulate_weights(
                    weight_accumulator,
                    {k: v.to(device) for k, v in loaded_params.items()},
                )
            return weight_accumulator

        logger.warning(
            f'FedFM Round {self.current_round} | '
            f'{n} clients | couches analysées : {conv_names}'
        )

        # ── Étape 1 : Reconstruire chaque modèle local et calculer ses masques ──
        temp_model = deepcopy(global_model).to(device)
        all_masks: List[List[Dict[str, torch.Tensor]]] = []

        for uid in participant_ids:
            update_path = 'experiment_outcomes/defense_FedFM/saved_updates_{0}/update_{1}.pth'.format(
                hlpr.params.paramId, uid,
            )
            loaded_params = torch.load(update_path, map_location=device)

            # Modèle local = modèle global + mise à jour du client
            temp_model.load_state_dict(deepcopy(global_model.state_dict()))
            for name, data in loaded_params.items():
                if not self.check_ignored_weights(name):
                    temp_model.state_dict()[name].add_(data.to(device))

            masks = self._compute_masks_for_model(temp_model, server_data, conv_names)
            all_masks.append(masks)
            logger.info(f'FedFM: Client {uid} → {len(masks)} masques calculés.')

        # ── Étape 2 : FMS par client  (Eq. 8 & 9) ──
        fms_scores = [self._compute_FMS(m) for m in all_masks]

        # ── Étape 3 : FMD par client  (Eq. 10 & 11) ──
        fmd_scores = self._compute_FMD(all_masks)

        # ── Étape 4 : Score d'anomalie  (Eq. 12) ──
        fms_arr = np.array(fms_scores, dtype=float)
        fmd_arr = np.array(fmd_scores, dtype=float)

        def _minmax(arr: np.ndarray) -> np.ndarray:
            rng = arr.max() - arr.min()
            return (arr - arr.min()) / rng if rng > 1e-8 else np.zeros_like(arr)

        fms_norm = _minmax(fms_arr)
        fmd_norm = 1.0 - _minmax(fmd_arr)   # inversé : éloigné = bénin

        AS = self.beta * fms_norm + (1.0 - self.beta) * fmd_norm

        # ── Étape 5 : Dynamic Weighting Mechanism  (Eq. 13 & 14) ──
        mean_fms = fms_arr.mean()
        mean_fmd = fmd_arr.mean()
        cv_fms = (fms_arr.std() / mean_fms) if mean_fms > 1e-8 else 1.0
        cv_fmd = (fmd_arr.std() / mean_fmd) if mean_fmd > 1e-8 else 1.0
        cv     = float(np.clip(cv_fms * cv_fmd, 0.0, 1.0))

        CAS = np.zeros(n)
        for idx, cid in enumerate(participant_ids):
            cas = (
                self.gamma * self.historical_AS[cid]
                + (1.0 - self.gamma) * cv * AS[idx]
            )
            CAS[idx] = cas
            self.historical_AS[cid] = cas   # mise à jour historique

        # ── Étape 6 : Seuillage  (Eq. 15) ──
        threshold    = CAS.mean() + CAS.std()
        detected_ids = {participant_ids[i] for i in range(n) if CAS[i] > threshold}

        logger.warning(f'FedFM: FMS  = {[f"{s:.3f}" for s in fms_scores]}')
        logger.warning(f'FedFM: FMD  = {[f"{s:.3f}" for s in fmd_scores]}')
        logger.warning(f'FedFM: CAS  = {[f"{s:.3f}" for s in CAS]}  |  seuil = {threshold:.4f}')
        logger.warning(f'FedFM: Clients détectés (malveillants présumés) : {detected_ids}')

        # ── Étape 7 : FedAvg sur les clients bénins uniquement ──
        benign_ids = [uid for uid in participant_ids if uid not in detected_ids]
        if not benign_ids:
            logger.warning('FedFM: Tous les clients filtrés → fallback : garder tout le monde.')
            benign_ids = participant_ids

        logger.warning(
            f'FedFM: Agrégation sur {len(benign_ids)}/{n} clients bénins : {benign_ids}'
        )

        for uid in benign_ids:
            update_path = 'experiment_outcomes/defense_FedFM/saved_updates_{0}/update_{1}.pth'.format(
                hlpr.params.paramId, uid,
            )
            loaded_params = torch.load(update_path, map_location=device)
            self.accumulate_weights(
                weight_accumulator,
                {k: v.to(device) for k, v in loaded_params.items()},
            )

        return weight_accumulator
