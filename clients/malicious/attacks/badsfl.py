"""BadSFL Attack: Split Federated Learning backdoor attack.

BadSFL (Backdoor Attack via Split Federated Learning) uses GAN-generated
synthetic data to augment the training process, improving backdoor persistence.
The attack leverages the split learning paradigm where the attacker can inject
backdoors through carefully crafted synthetic samples.
"""

from utils.helper import Helper
from clients.malicious._core_training import train_backdoor_model


def train(hlpr: Helper, model, optimizer, train_loader, gan=None, epoch=0, trigger_index=None):
    """
    Train attack model using BadSFL strategy.

    Args:
        hlpr: Helper object with task and params
        model: Model to train
        optimizer: Optimizer for training
        train_loader: Training data loader
        gan: GAN model for data augmentation (already trained using BadSFL strategy)
        epoch: Current training epoch
        trigger_index: Index of trigger pattern to use

    Returns:
        Trained attack model with backdoor
    """
    # Augment training data with GAN samples if available
    if gan is not None and hlpr.params.use_gan:
        _, augmented_loader = hlpr.task.complete_train_loader_fixed_samples(
            train_loader,
            gan,
            epoch=epoch
        )

    # Use standard backdoor training procedure
    return train_backdoor_model(hlpr, model, optimizer, augmented_loader, trigger_index=None)
