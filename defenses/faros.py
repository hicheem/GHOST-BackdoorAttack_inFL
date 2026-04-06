"""
FAROS: Robust Federated Learning with Adaptive Scaling against Backdoor Attacks

Paper:
  "FAROS: Robust Federated Learning with Adaptive Scaling against Backdoor Attacks"
  (arXiv:2601.01833, 2026)

Adapted for this project from the original FLBench implementation (faros_algo.py).

Key differences vs. the original:
  - Inherits from FedAvg (project pattern) instead of FLBench's Server.
  - Implements aggr(hlpr, weight_accumulator, global_model, round_participants)
    instead of filter_clients().
  - Loads pre-saved update deltas from disk (same path as FLAME/Foolsgold).
  - The saved updates are already deltas (local - global), so no subtraction needed.
  - Hyperparameters fall back to Params attributes when available, otherwise use defaults.

Algorithm (Algorithm 1 from the paper):
  Let delta_i = (w_i^t - w^{t-1}) flattened.  [already stored on disk]

  1) Normalization:
       g_i* = Normalize(delta_i)
  2) ADS (Adaptive Differential Scaling):
       g_c = (1/k) Σ g_i*
       D_t = Var( cosine_distance(g_i*, g_c) )
       φ_t = 1 + (φ_max - 1) * exp(-κ * D_t)
       g_i* <- |g_i*|^{φ_t} * sgn(g_i*)
  3) RCC (Robust Core-set Computing):
       δ_i = Σ_p cosine_distance(g_i*, g_p*)
       Score = top-l clients with minimal δ_i
       g_centroid = (1/l) Σ_{j in Score} g_j*
       d_i = cosine_distance(g_i*, g_centroid)
       C_benign = top-m clients with minimal d_i
  4) Aggregation:
       Accumulate raw deltas only for clients in C_benign.
"""

from __future__ import annotations

import os
from typing import Dict, List, Tuple

import numpy as np
import torch
import logging

from defenses.fedavg import FedAvg

logger = logging.getLogger('logger')
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'


# ---------------------------------------------------------------------------
# Helper: decide which weight keys to skip (BN running statistics)
# ---------------------------------------------------------------------------

def _ignore_key(k: str) -> bool:
    k = str(k)
    return (
        "num_batches_tracked" in k
        or "running_mean" in k
        or "running_var" in k
    )


# ---------------------------------------------------------------------------
# Flatten a saved update dict into a 1-D numpy vector
# ---------------------------------------------------------------------------

def _flatten_update(update: Dict[str, torch.Tensor]) -> np.ndarray:
    """Flatten all float tensors of a delta dict (BN running stats excluded)."""
    parts: List[np.ndarray] = []
    for k in sorted(update.keys()):
        if _ignore_key(k):
            continue
        v = update[k]
        if not torch.is_tensor(v) or not torch.is_floating_point(v):
            continue
        parts.append(v.detach().cpu().float().numpy().reshape(-1))
    if not parts:
        return np.zeros(1, dtype=np.float32)
    return np.concatenate(parts, axis=0).astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# Normalization helpers
# ---------------------------------------------------------------------------

def _zscore_normalize(vec: np.ndarray) -> np.ndarray:
    """Z-score normalization along the vector dimension (paper default)."""
    mean = float(np.mean(vec))
    std = float(np.std(vec))
    if std < 1e-12:
        return (vec - mean).astype(np.float32, copy=False)
    return ((vec - mean) / std).astype(np.float32, copy=False)


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    """Unit-norm (L2) normalization."""
    norm = float(np.linalg.norm(vec))
    if norm < 1e-12:
        return vec.astype(np.float32, copy=False)
    return (vec / norm).astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# Cosine similarity / distance
# ---------------------------------------------------------------------------

def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    return 1.0 - _cosine_similarity(a, b)


# ---------------------------------------------------------------------------
# FAROS Step 2 – Adaptive Differential Scaling (ADS)
# ---------------------------------------------------------------------------

def _adaptive_differential_scaling(
    grads: List[np.ndarray],
    phi_max: float,
    kappa: float,
) -> Tuple[List[np.ndarray], float, float]:
    """
    Algorithm 1, Step 2.

    Returns:
        scaled_grads : list of scaled gradient vectors
        dispersion   : D_t = Var(cosine_distance(g_i*, g_c))
        phi_t        : the computed scaling exponent
    """
    n = len(grads)
    if n == 0:
        return [], 0.0, 1.0

    mat = np.stack(grads, axis=0)          # [n, d]
    centroid = np.mean(mat, axis=0)

    dists = np.asarray(
        [_cosine_distance(g, centroid) for g in grads], dtype=np.float32
    )
    dispersion = float(np.var(dists))

    phi_t = 1.0 + (float(phi_max) - 1.0) * float(
        np.exp(-float(kappa) * dispersion)
    )

    scaled = [
        (np.power(np.abs(g) + 1e-12, phi_t) * np.sign(g)).astype(
            np.float32, copy=False
        )
        for g in grads
    ]
    return scaled, dispersion, float(phi_t)


# ---------------------------------------------------------------------------
# FAROS Step 3 – Robust Core-set Computing (RCC)
# ---------------------------------------------------------------------------

def _robust_coreset_computing(
    scaled_grads: List[np.ndarray],
    coreset_size: int,
    benign_size: int,
) -> List[int]:
    """
    Algorithm 1, Step 3.

    Returns:
        List of indices (into scaled_grads) selected as benign.
    """
    n = len(scaled_grads)
    if n == 0:
        return []
    if n == 1:
        return [0]

    l = int(max(1, min(n, coreset_size)))
    m = int(max(1, min(n, benign_size)))

    # δ_i = Σ_{p≠i} cosine_distance(g_i*, g_p*)
    delta = np.zeros(n, dtype=np.float64)
    for i in range(n):
        s = 0.0
        for p in range(n):
            if i == p:
                continue
            s += _cosine_distance(scaled_grads[i], scaled_grads[p])
        delta[i] = s

    coreset_indices = np.argsort(delta)[:l]
    centroid = np.mean(
        np.stack([scaled_grads[i] for i in coreset_indices], axis=0), axis=0
    )

    d = np.asarray(
        [_cosine_distance(scaled_grads[i], centroid) for i in range(n)],
        dtype=np.float64,
    )
    benign_indices = np.argsort(d)[:m]
    return [int(i) for i in benign_indices.tolist()]


# ---------------------------------------------------------------------------
# FAROS Defense class (project-compatible)
# ---------------------------------------------------------------------------

class FAROS(FedAvg):
    """
    FAROS defense adapted to the project's FedAvg-based aggregation pattern.

    Hyperparameters (read from params if present, otherwise defaults):
      params.faros_phi_max        : float  (default 3.0)
      params.faros_kappa          : float  (default 10.0)
      params.faros_coreset_ratio  : float  (default 0.5)
      params.faros_benign_ratio   : float  (default 0.7)
      params.faros_normalize_mode : str    "zscore" | "l2" | "none"  (default "zscore")
      params.faros_debug          : bool   (default False)
    """

    def __init__(self, params) -> None:
        super().__init__(params)

        self.phi_max = float(getattr(params, "faros_phi_max", 3.0))
        self.kappa = float(getattr(params, "faros_kappa", 10.0))
        self.coreset_ratio = float(getattr(params, "faros_coreset_ratio", 0.5))
        self.benign_ratio = float(getattr(params, "faros_benign_ratio", 0.7))
        self.normalize_mode = str(
            getattr(params, "faros_normalize_mode", "zscore")
        ).strip().lower()
        self.debug = bool(getattr(params, "faros_debug", False))

        self._round_cnt = 0

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _normalize(self, vec: np.ndarray) -> np.ndarray:
        if self.normalize_mode in {"l2", "l2norm", "unit"}:
            return _l2_normalize(vec)
        if self.normalize_mode in {"none", "raw"}:
            return vec.astype(np.float32, copy=False)
        # default: z-score
        return _zscore_normalize(vec)

    def _load_update(self, hlpr, user_id: int) -> Dict[str, torch.Tensor]:
        """Load the saved delta for a given user (same path as FLAME/Foolsgold)."""
        path = (
            f"experiment_outcomes/defense_{self.params.defense}"
            f"/saved_updates_{hlpr.params.paramId}/update_{user_id}.pth"
        )
        return torch.load(path)

    # ------------------------------------------------------------------
    # Main aggregation
    # ------------------------------------------------------------------

    def aggr(self, hlpr, weight_accumulator, global_model, round_participants):
        """
        FAROS aggregation:
          1. Load saved deltas from disk.
          2. Flatten + normalize  →  g_i*
          3. ADS  →  scaled g_i*
          4. RCC  →  select C_benign indices
          5. Accumulate raw deltas only for C_benign.
        """
        participant_ids = [u.user_id for u in round_participants]
        n = len(participant_ids)

        if n == 0:
            logger.warning("FAROS: no participants, skipping.")
            return weight_accumulator

        # --- Step 1: load deltas from disk ---
        updates: List[Dict[str, torch.Tensor]] = []
        for uid in participant_ids:
            updates.append(self._load_update(hlpr, uid))
        logger.warning("FAROS: Finished loading updates.")

        # Edge-case: too few clients to filter meaningfully
        if n <= 2:
            logger.warning(
                f"FAROS: only {n} participants — skipping filter, aggregating all."
            )
            for upd in updates:
                self.accumulate_weights(weight_accumulator, upd)
            return weight_accumulator

        # --- Step 2: flatten + normalize ---
        grads: List[np.ndarray] = [
            self._normalize(_flatten_update(upd)) for upd in updates
        ]

        # --- Step 3: ADS ---
        scaled_grads, dispersion, phi_t = _adaptive_differential_scaling(
            grads,
            phi_max=self.phi_max,
            kappa=self.kappa,
        )

        # --- Step 4: RCC – derive coreset / benign sizes ---
        coreset_size = max(1, int(round(n * self.coreset_ratio)))
        benign_size = max(1, int(round(n * self.benign_ratio)))

        benign_indices = _robust_coreset_computing(
            scaled_grads,
            coreset_size=coreset_size,
            benign_size=benign_size,
        )

        if self.debug:
            rejected = [
                participant_ids[i]
                for i in range(n)
                if i not in set(benign_indices)
            ]
            logger.warning(
                f"[FAROS] round={self._round_cnt}  n={n}  kept={len(benign_indices)}"
                f"  phi_t={phi_t:.4f}  D_t={dispersion:.6f}"
                f"  coreset_size={coreset_size}  benign_size={benign_size}"
                f"  normalize={self.normalize_mode}"
                f"  rejected_ids={rejected}"
            )
        else:
            logger.warning(
                f"FAROS: round {self._round_cnt} — keeping "
                f"{len(benign_indices)}/{n} clients "
                f"(phi_t={phi_t:.3f}, D_t={dispersion:.5f})."
            )

        # --- Step 5: accumulate only benign updates ---
        for idx in benign_indices:
            self.accumulate_weights(weight_accumulator, updates[idx])

        self._round_cnt += 1
        return weight_accumulator
