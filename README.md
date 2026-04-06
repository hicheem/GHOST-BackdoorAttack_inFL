# GHOST: GAN-Harnessed Optimization for Strategic Backdoor Persistence with Future Update Anticipation in Non-IID Federated Learning
## Federated Learning with Backdoor Attacks and Defenses

> **Official implementation of GHOST.** This codebase started from a pre-release version of [Backdoor101](https://github.com/ebagdasa/backdoors101) and has been significantly extended with multiple attack strategies and defense mechanisms.

A research framework for studying backdoor attacks and defense mechanisms in federated learning settings.

![GHOST two-stage attack pipeline](ghost_two_stage.png)

## Overview

This codebase implements a federated learning (FL) simulation with:

- **Multiple backdoor attack strategies**: GHOST, basic, PISBA, BadSFL, Chameleon, Neurotoxin, DBA, think_two
- **Defense mechanisms**: FLAME, DeepSight, FoolsGold, FLDetector, FedFM, RFLBAT, FAROS (in-aggregation: krum, multi_krum, trimmed_mean, median)
- **GAN-based attack synthesis** for GHOST/PISBA/BadSFL attacks
- **Multiple datasets**: MNIST, CIFAR-10/100, GTSRB, TinyImageNet, MedMNIST

## Setup

### 1. Create the conda environment

```bash
conda env create -f configs/environment.yaml
conda activate fl
```

### 2. Configure experiment directories

Rename or copy `.env` to set your output folder names:

```bash
# .env
BASE=my_experiment
RUNS_FLD=runs_${BASE}
SAVED_MODELS_FLD=saved_models_${BASE}
SAVE_BEST_MODELS_FLD=saved_best_models_${BASE}
RESULTS_FLD=results_${BASE}
GAN_FLD=gan_images_${BASE}
```

All outputs land under `experiment_outcomes/`.

## Running a Single Experiment

```bash
python training.py --paramId 0 --paramsFile experiments_file.csv
```

`paramId` is the **0-based row index** in the CSV (header excluded). `paramsFile` resolves relative to `configs/run_params/`.

## Project Structure

```
├── training.py               # Main entry point
├── configs/
│   ├── config.py             # Builds Params from a CSV row
│   └── run_params/
│       └── experiments_file.csv          # Experiment parameter grid (see below)
├── clients/
│   ├── benign/
│   │   └── benign_training.py   # Standard local training loop
│   └── malicious/
│       ├── maliciousClient.py   # Wraps AttackRunner; manages GAN & DBA map
│       └── attack_runner.py     # Dispatches to per-attack training functions
├── defenses/
│   ├── fedavg.py             # Base class + FedAvg aggregation
│   ├── flame.py              # HDBSCAN clustering + norm-clip + noise
│   ├── deepsight.py, foolsgold.py, fldetector.py, rflbat.py, fedfm.py, faros.py
├── tasks/
│   ├── task.py               # Abstract base: data loading, metrics, optimizer
│   └── fl/
│       ├── fl_task.py        # FL core: Dirichlet split, aggregation defenses
│       └── *fed_task.py      # Per-dataset FL tasks
├── synthesizers/             # Trigger pattern generation per attack
├── models/                   # CNN architectures (Simple, ResNet, VGG, MedMNIST)
├── losses/                   # Custom loss functions
├── metrics/                  # Accuracy and test-loss metrics
└── utils/
    ├── helper.py             # Orchestrates task/defense/synthesizer/attack init
    ├── experiment.py         # Directory setup, CSV I/O, round statistics
    ├── evaluator.py          # Main-task and backdoor evaluation loops
    ├── model_persistence.py  # Unified torch.save/load helpers
    └── parameters.py         # Params dataclass definition
```

## How the Training Loop Works

```
main()
 ├─ read_run_params()          # load one CSV row
 ├─ Config(pre_params)         # build all hyperparameters
 ├─ Helper(params)             # init task, defense, synthesizer, attack
 └─ fl_run(helper)
      ├─ MaliciousClient(hlpr) # create attacker
      ├─ test() × 2            # baseline main-task + backdoor accuracy
      └─ for epoch in range(epochs):
           ├─ run_fl_round()           # standard path (FedAvg / Krum / TM / Median)
           │   └─ for each participant:
           │        ├─ copy global model
           │        ├─ train_benign()  or  MaliciousClient.train()
           │        ├─ get_fl_update() # local_model − global_model
           │        └─ accumulate_weights()
           │   └─ aggregation_defense() → update_global_model()
           │
           └─ run_fl_round_defense()   # external defense path (FLAME, DeepSight…)
               └─ for each participant:
                    ├─ train (same as above)
                    ├─ get_fl_update()
                    └─ save_update() → disk
               └─ defense.aggr()      # loads updates, clusters/filters
               └─ update_global_model_defense()
```

Two aggregation paths exist:

| Path | Defenses | How updates are shared |
|------|----------|----------------------|
| `run_fl_round` | none, krum, multi_krum, trimmed_mean, median | in-memory list |
| `run_fl_round_defense` | FLAME, DeepSight, FoolsGold, FLDetector, FedFM, RFLBAT, FAROS | saved to `experiment_outcomes/defense_<name>/saved_updates_<paramId>/` |

## Experiment Parameter CSV (`test.csv`)

Each row defines one experiment. Columns:

| Column | Description | Example |
|--------|-------------|---------|
| `dataset` | Dataset name | `mnist`, `cifar10`, `gtsrb` |
| `seed` | Random seed | `1` |
| `custom_name` | Prefix for the experiment name (`x` = no prefix) | `y` |
| `fl_no_models` | Clients sampled per round | `10` |
| `attack_type` | Attack strategy | `ghost`, `basic`, `pisba` |
| `after_conv` | Load a pre-converged model | `False` |
| `use_gan` | Enable GAN-based synthesis | `True` |
| `use_only_gm` | Use only global-model GAN mode | `False` |
| `unique_attacker` | Fix a single attacker client | `True` |
| `num_attackers` | Total malicious clients available | `10` |
| `fl_rounds_attack` | Attack schedule as `start-end-count` | `3-5-2` |
| `poisoning_proportion` | Fraction of backdoor samples | `0.5` |
| `fl_sample_dirichlet` | Use Dirichlet data distribution | `True` |
| `fl_dirichlet_alpha` | Dirichlet concentration parameter | `0.25` |
| `fl_dp_clip` | DP norm-clipping threshold (0 = off) | `0` |
| `fl_weight_scale` | Scale factor for malicious updates | `1.0` |
| `defense` | Defense to apply (`nodef` = none) | `nodef`, `FLAME` |
| `epochs` | Total FL rounds | `500` |
| `fedAgg` | Local aggregation rule | `fedavg`, `fedprox` |

### Attack schedule format

`fl_rounds_attack` is `<start>-<end>-<count>`: randomly picks `count` rounds from `[start, end)`.  
Example: `3-5-2` → 2 attack rounds chosen from rounds 3 and 4.

## Supported Attacks

| Attack | GAN needed | Notes |
|--------|-----------|-------|
| `ghost` | Yes | DualD GAN training + anticipation step|
| `ghost_dualGAN` | Yes | DualD GAN based attack without anticipate|
| `ghost_GM_GAN` | Yes | Global Model Only GAN training attack (with use_only_gm=True)|
| `ghost_GM_GAN_wancpt` | Yes | Global Model Only GAN training attack (with use_only_gm=True) and anticipate|
| `basic` | No | Simple pattern injection |
| `pisba` | Yes | GAN train + Source-Specified Backdoor Learning strategy |
| `badsfl` | Yes | GAN train in Scaffold FL |
| `chameleon` | No | Contrastive feature alignment |
| `neurotoxin` | No | Gradient masking |
| `dba` | No | Distributed trigger shards |
| `think_two` | No | Anticipate backdoor |

## Supported Defenses

| Defense | Type | Path |
|---------|------|------|
| `nodef` | None (FedAvg) | in-memory |
| `krum` | In-aggregation | in-memory |
| `multi_krum` | In-aggregation | in-memory |
| `trimmed_mean` | In-aggregation | in-memory |
| `median` | In-aggregation | in-memory |
| `FLAME` | External | disk |
| `Deepsight` | External | disk |
| `Foolsgold` | External | disk |
| `FLDetector` | External | disk |
| `FedFM` | External | disk |
| `RFLBAT` | External | disk |
| `FAROS` | External | disk |

## Outputs

All outputs go under `experiment_outcomes/`:

```
experiment_outcomes/
├── runs_<BASE>/              # TensorBoard logs
├── saved_models_<BASE>/      # Per-run model checkpoints
├── saved_best_models_<BASE>/ # Best backward accuracy checkpoints
├── gan_images_<BASE>/        # GAN-generated images
├── results_<BASE>/
│   ├── maintask/             # Main-task accuracy CSV per experiment
│   ├── backdoor/             # Backdoor accuracy CSV per experiment
│   └── timing/               # Per-round timing statistics CSV
└── defense_<name>/
    └── saved_updates_<paramId>/  # Per-client updates (external defenses) (will be deleted automatically once the experiemnt is done)
```

### TensorBoard

```bash
python scripts/show_tensorboard.py
# or directly:
tensorboard --logdir experiment_outcomes/runs_<BASE>
```

## Unified Model Persistence

```python
from utils.model_persistence import ModelPersistence

# Save best model with metadata
ModelPersistence.save_best_model(model, saved_models_dir, epoch, metric)

# Load a pre-converged model
ModelPersistence.load_pretrained_model(model, dataset="cifar10")

# Save a GAN generator checkpoint
ModelPersistence.save_gan_model(gan.netG, saved_models_dir)
```

## Dataset Metadata Registry

```python
from configs.dataset_config import get_dataset_config

cfg = get_dataset_config("cifar10")
cfg.image_size   # 32
cfg.channels     # 3
cfg.mean         # (0.4914, 0.4822, 0.4465)
```

## Supported Datasets

| Dataset | Classes | Image Size | Channels |
|---------|---------|------------|----------|
| MNIST | 10 | 28×28 | 1 |
| CIFAR-10 | 10 | 32×32 | 3 |
| GTSRB | 43 | 32×32 | 3 |
| MedMNIST | varies | 28×28 | 1 or 3 |

## References

### Foundational Work

- H. B. McMahan et al., "Communication-efficient learning of deep networks from decentralized data," *AISTATS*, 2017.
- E. Bagdasaryan et al., "How to backdoor federated learning," *AISTATS*, 2020.
- T. D. Nguyen et al., "FLAME: Taming backdoors in federated learning," *USENIX Security*, 2022.
- P. Rieger et al., "DeepSight: Mitigating backdoor attacks in federated learning through deep model inspection," *NDSS*, 2022.

### Attack References

| Attack | Reference |
|--------|-----------|
| **FLARE** (prior work of Ghost) | H. Faraoun, R. Bellafqira, G. Coatrieux, K. Kallas. "FLARE: Federated Learning Attack via Robust Expectation-Based Backdooring Using GAN." *ICETC*, 2025. |
| **PISBA** | H. Mei, G. Li, J. Wu, L. Zheng. "Privacy inference-empowered stealthy backdoor attack on federated learning under non-iid scenarios." *IJCNN*, 2023. |
| **BadSFL** | X. Han et al. "BadSFL: Backdoor Attack against Scaffold Federated Learning." *arXiv:2411.16167*, 2024. |
| **DBA** | C. Xie, K. Huang, P.-Y. Chen, B. Li. "DBA: Distributed backdoor attacks against federated learning." *ICLR*, 2019. |
| **Neurotoxin** | Z. Zhang et al. "Neurotoxin: Durable backdoors in federated learning." *ICML*, 2022. |
| **Chameleon** | Y. Dai, S. Li. "Chameleon: Adapting to peer images for planting durable backdoors in federated learning." *ICML*, 2023. |
| **Think Two** | Y. Wen et al. "Thinking two moves ahead: Anticipating other users improves backdoor attacks in federated learning." *arXiv:2210.09305*, 2022. |

<details>
<summary>BibTeX entries</summary>

```bibtex
% FLARE (prior work of Ghost)
@INPROCEEDINGS{11141092,
  author={Faraoun, Hichem and Bellafqira, Reda and Coatrieux, Gouenou and Kallas, Kassem},
  booktitle={2025 International Conference on Emerging Technologies and Computing (ICETC)},
  title={FLARE: Federated Learning Attack via Robust Expectation-Based Backdooring Using GAN},
  year={2025},
  pages={1-6}
}

% PISBA
@inproceedings{mei2023privacy,
  title={Privacy inference-empowered stealthy backdoor attack on federated learning under non-iid scenarios},
  author={Mei, Haochen and Li, Gaolei and Wu, Jun and Zheng, Longfei},
  booktitle={2023 International Joint Conference on Neural Networks (IJCNN)},
  pages={1--10},
  year={2023},
  organization={IEEE}
}

% BadSFL
@article{han2024badsfl,
  title={BadSFL: Backdoor Attack against Scaffold Federated Learning},
  author={Han, Xingshuo and Lan, Xiang and Wang, Haozhao and Xu, Shengmin and Ren, Shen and Zeng, Jason and Wu, Ming and Heinrich, Michael and Zhang, Tianwei},
  journal={arXiv preprint arXiv:2411.16167},
  year={2024}
}

% DBA
@inproceedings{xie2019dba,
  title={Dba: Distributed backdoor attacks against federated learning},
  author={Xie, Chulin and Huang, Keli and Chen, Pin-Yu and Li, Bo},
  booktitle={International conference on learning representations},
  year={2019}
}

% Neurotoxin
@inproceedings{zhang2022neurotoxin,
  title={Neurotoxin: Durable backdoors in federated learning},
  author={Zhang, Zhengming and Panda, Ashwinee and Song, Linyue and Yang, Yaoqing and Mahoney, Michael and Mittal, Prateek and Kannan, Ramchandran and Gonzalez, Joseph},
  booktitle={International Conference on Machine Learning},
  pages={26429--26446},
  year={2022},
  organization={PMLR}
}

% Chameleon
@inproceedings{dai2023chameleon,
  title={Chameleon: Adapting to peer images for planting durable backdoors in federated learning},
  author={Dai, Yanbo and Li, Songze},
  booktitle={International Conference on Machine Learning},
  pages={6712--6725},
  year={2023},
  organization={PMLR}
}

% Think Two (anticipate)
@article{wen2022thinking,
  title={Thinking two moves ahead: Anticipating other users improves backdoor attacks in federated learning},
  author={Wen, Yuxin and Geiping, Jonas and Fowl, Liam and Souri, Hossein and Chellappa, Rama and Goldblum, Micah and Goldstein, Tom},
  journal={arXiv preprint arXiv:2210.09305},
  year={2022}
}
```

</details>

---

> **Note**: This is a research codebase for studying backdoor attacks and defenses in federated learning. Use responsibly and only in authorized research contexts.
