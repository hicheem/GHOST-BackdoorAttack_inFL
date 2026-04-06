# GHOST — Models

> Part of the **[GHOST](../README.md)** official implementation — GAN-Harnessed Optimization for Strategic Backdoor Persistence in Non-IID Federated Learning.

CNN architectures used as victim models in the GHOST federated learning experiments.

## Available Models

| File | Architecture | Default Dataset |
|------|-------------|-----------------|
| `simple.py` | Small CNN (2 conv + 2 fc) | MNIST |
| `resnet.py` | ResNet-18 / ResNet-34 | CIFAR-10, GTSRB |
| `vgg.py` | VGG-11 / VGG-16 | CIFAR-100, GTSRB |
| `medmnist_simple.py` | Lightweight CNN | MedMNIST |
| `model.py` | Base model wrapper with FL helpers | all |

## Model Selection

The model is selected automatically based on the `dataset` column in the CSV (`configs/run_params/`). Selection logic lives in `tasks/task.py → build_model()`.

## FL Helper Methods (`model.py`)

```python
model.get_fl_update(global_model)   # Returns (local − global) parameter delta
model.apply_fl_update(update, lr)   # Applies a delta to current weights
model.copy_params(source_model)     # Deep-copies all parameters from source
```

## Loading a Pre-Trained Model

```python
from utils.model_persistence import ModelPersistence

ModelPersistence.load_pretrained_model(model, dataset="cifar10")
```

Pre-trained checkpoints should be placed in `experiment_outcomes/saved_best_models_<BASE>/`.
