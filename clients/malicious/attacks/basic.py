"""Basic backdoor attack implementation.

Uses standard backdoor training without any advanced strategies.
"""

from utils.helper import Helper
from clients.malicious._core_training import train_backdoor_model


def train(hlpr: Helper, model, optimizer, train_loader, trigger_index):
    """
    Train model using basic backdoor attack.

    Args:
        hlpr: Helper object with task and params
        model: Model to train
        optimizer: Optimizer for training
        train_loader: Training data loader
        trigger_index: Index of trigger pattern to use

    Returns:
        Trained model with backdoor
    """
    return train_backdoor_model(hlpr, model, optimizer, train_loader, trigger_index=None)