# GHOST — Defenses

> Part of the **[GHOST](../README.md)** official implementation — GAN-Harnessed Optimization for Strategic Backdoor Persistence in Non-IID Federated Learning.

This module implements the aggregation defense mechanisms evaluated in GHOST.

## Structure

```
defenses/
├── fedavg.py        # Base FedAvg + in-aggregation rules (krum, trimmed_mean, median)
├── flame.py         # FLAME: HDBSCAN clustering + norm-clipping + noise injection
├── deepsight.py     # DeepSight: deep model inspection via activation analysis
├── foolsgold.py     # FoolsGold: contribution history-based sybil detection
├── fldetector.py    # FLDetector: model update anomaly scoring with SVM
├── rflbat.py        # RFLBAT: robust FL via batch adaptive trimming
├── fedfm.py         # FedFM: foundation model feature matching
├── faros.py         # FAROS: frequency-aware robust aggregation
└── utils.py         # Shared aggregation helpers (norm clipping, etc.)
```

## Two Aggregation Paths

| Path | Defenses | Update storage |
|------|----------|---------------|
| `run_fl_round` (in-memory) | `nodef`, `krum`, `multi_krum`, `trimmed_mean`, `median` | Python list |
| `run_fl_round_defense` (disk) | `FLAME`, `Deepsight`, `Foolsgold`, `FLDetector`, `FedFM`, `RFLBAT`, `FAROS` | `experiment_outcomes/defense_<name>/saved_updates_<paramId>/` |

Disk-based updates are deleted automatically after aggregation.

## Selecting a Defense

Set the `defense` column in your CSV:

```
nodef        → FedAvg (no defense)
krum         → Krum (single)
multi_krum   → Multi-Krum
trimmed_mean → Coordinate-wise trimmed mean
median       → Coordinate-wise median
FLAME        → FLAME (external)
Deepsight    → DeepSight (external)
Foolsgold    → FoolsGold (external)
FLDetector   → FLDetector (external)
FedFM        → FedFM (external)
RFLBAT       → RFLBAT (external)
FAROS        → FAROS (external)
```

## Adding a New Defense

1. Subclass `FedAvg` from `fedavg.py`.
2. Override `aggr(weights, hlpr)` with your aggregation logic.
3. Register the class name in `utils/helper.py` defense initialization.
4. If disk-based, add it to the `run_fl_round_defense` branch in `training.py`.
