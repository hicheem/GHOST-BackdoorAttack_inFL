# GHOST — Utils

> Part of the **[GHOST](../README.md)** official implementation — GAN-Harnessed Optimization for Strategic Backdoor Persistence in Non-IID Federated Learning.

Core utilities that orchestrate the GHOST federated learning framework.

## Structure

```
utils/
├── helper.py            # Central orchestrator: init task, defense, synthesizer, attack
├── experiment.py        # Directory setup, per-round CSV statistics, run naming
├── evaluator.py         # Main-task and backdoor evaluation loops
├── model_persistence.py # Unified torch.save / torch.load helpers
├── parameters.py        # Params dataclass — all hyperparameters in one place
├── attack.py            # Attack utility functions (scale weights, etc.)
├── utils.py             # Miscellaneous helpers (seeding, logging, etc.)
└── min_norm_solvers.py  # Frank-Wolfe solver used by multi-objective attacks
```

## Key Components

### `Helper`

The central dependency-injection object passed everywhere:

```python
from utils.helper import Helper

hlpr = Helper(params)
hlpr.task        # Task (data loaders, model, optimizer)
hlpr.defense     # Aggregation defense instance
hlpr.synthesizer # Trigger synthesizer instance
hlpr.params      # Full Params dataclass
```

### `Evaluator`

```python
from utils.evaluator import Evaluator

# Runs on the test set; returns (main_task_acc, backdoor_acc)
main_acc, back_acc = hlpr.evaluator.evaluate(hlpr, model, epoch)
```

### `ModelPersistence`

```python
from utils.model_persistence import ModelPersistence

ModelPersistence.save_best_model(model, path, epoch, metric)
ModelPersistence.load_pretrained_model(model, dataset="cifar10")
ModelPersistence.save_gan_model(gan.netG, path)
```

### `Params` Dataclass

Defined in `parameters.py` — a single dataclass populated from one CSV row. All modules receive this object through `helper.params`.

### `Experiment`

Manages output directory creation and per-round CSV logging:

```python
hlpr.experiment.log_round(epoch, main_acc, back_acc, timing)
```
