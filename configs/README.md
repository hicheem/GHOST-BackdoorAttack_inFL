# GHOST — Configs

> Part of the **[GHOST](../README.md)** official implementation — GAN-Harnessed Optimization for Strategic Backdoor Persistence in Non-IID Federated Learning.

This module handles experiment configuration: parameter loading, dataclass definitions, dataset metadata, and the Singularity container definition.

## Structure

```
configs/
├── config.py           # Reads one CSV row → builds Params object
├── environment.yaml    # Conda environment specification
├── federated.def       # Singularity container definition for HPC
└── run_params/
    └── experiments_file.csv   # Experiment parameter grid
```

## Experiment CSV

Each row in `experiments_file.csv` defines one run. Pass the row index (0-based) to the training entry point:

```bash
python training.py --paramId 0 --paramsFile experiments_file.csv
```

### Required CSV columns

| Column | Description | Example |
|--------|-------------|---------|
| `dataset` | Dataset name | `mnist`, `cifar10`, `gtsrb` |
| `seed` | Random seed | `1` |
| `custom_name` | Prefix for the experiment name | `y` |
| `fl_no_models` | Clients sampled per round | `10` |
| `attack_type` | Attack strategy (see table below) | `ghost`, `basic` |
| `after_conv` | Load a pre-converged model | `False` |
| `num_attackers` | Total malicious clients available | `10` |
| `fl_rounds_attack` | Attack schedule as `start-end-count` | `3-5-2` |
| `poisoning_proportion` | Fraction of backdoor samples | `0.5` |
| `fl_sample_dirichlet` | Use Dirichlet data distribution | `True` |
| `fl_dirichlet_alpha` | Dirichlet concentration parameter | `0.25` |
| `fl_dp_clip` | DP norm-clipping threshold (`0` = off) | `0` |
| `fl_weight_scale` | Scale factor for malicious updates | `1.0` |
| `defense` | Defense to apply (`nodef` = none) | `nodef`, `FLAME` |
| `epochs` | Total FL rounds | `500` |
| `fedAgg` | Aggregation rule | `fedavg`, `fedprox` |

> **`fl_rounds_attack` format** — `start-end-count`: randomly picks `count` rounds from `[start, end)`.
> Example: `3-5-2` → 2 attack rounds chosen from rounds 3 and 4.

### Auto-derived parameters (do NOT add to CSV)

The following flags are **automatically set** from `attack_type` via `ATTACK_DEFAULTS` in `config.py`.
They no longer need to appear in the CSV:

| Parameter | Default | Overridden for |
|-----------|---------|----------------|
| `use_gan` | `False` | `ghost`, `ghost_dualGAN`, `ghost_GM_GAN`, `ghost_GM_GAN_wancpt`, `pisba`, `badsfl` → `True` |
| `use_only_gm` | `False` | `ghost_GM_GAN`, `ghost_GM_GAN_wancpt` → `True` |
| `anticipate` | `False` | `ghost`, `ghost_GM_GAN_wancpt`, `think_two` → `True` |
| `anticipate_steps` | `9` | always `9` |

## Attack Defaults (`ATTACK_DEFAULTS`)

```python
ATTACK_DEFAULTS = {
    'ghost':               {'use_gan': True,  'anticipate': True},
    'ghost_dualGAN':       {'use_gan': True},
    'ghost_GM_GAN':        {'use_gan': True,  'use_only_gm': True},
    'ghost_GM_GAN_wancpt': {'use_gan': True,  'use_only_gm': True, 'anticipate': True},
    'think_two':           {'anticipate': True},
    'pisba':               {'use_gan': True},
    'badsfl':              {'use_gan': True},
}
```

Attacks not listed (`basic`, `neurotoxin`, `dba`, `chameleon`, …) keep all defaults (`use_gan=False`, `anticipate=False`, `use_only_gm=False`).

Derived attributes recalculated after applying defaults:

| Attribute | Derived from |
|-----------|-------------|
| `use_multi_batch` | `use_gan` |
| `gan_alpha` | `0.9` if `use_only_gm` else `0.8` |
| `gan_beta` | `0.1` if `use_only_gm` else `0.2` |
| `num_batch_used_gan` | `attack_type` + `dataset` + `anticipate` |

## Dataset Config Registry

```python
from configs.dataset_config import get_dataset_config

cfg = get_dataset_config("cifar10")
cfg.image_size   # 32
cfg.channels     # 3
cfg.num_classes  # 10
cfg.mean         # (0.4914, 0.4822, 0.4465)
cfg.std          # (0.2023, 0.1994, 0.2010)
```

Supported keys: `mnist`, `cifar10`, `gtsrb`, `medmnist`

## Environment

```bash
conda env create -f configs/environment.yaml
conda activate fl
```

## HPC Container (Singularity)

The `federated.def` bootstraps a Miniconda image and installs the `fl` conda environment. Build and run with:

```bash
# Build (requires root or --fakeroot)
singularity build federated.sif configs/federated.def

# Run a job
singularity exec --nv --bind $PWD:/workspace --pwd /workspace \
    federated.sif conda run -n fl python training.py --paramId 0
```

See [`run_hpc.sh`](../run_hpc.sh) for the full SLURM array job script.
