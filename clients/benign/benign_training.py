"""Benign client training functions.

This module provides training logic for benign (honest) federated learning clients
that do not perform any backdoor attacks.
"""

from utils.helper import Helper
import torch.nn as nn


def train(hlpr: Helper, model: nn.Module, optimizer, train_loader) -> nn.Module:
    """Train benign client using standard federated learning.

    Args:
        hlpr: Helper object with task, params, and configurations
        model: PyTorch model to train
        optimizer: Optimizer for training
        train_loader: DataLoader for training data

    Returns:
        Trained model
    """
    criterion = hlpr.task.criterion

    # Handle FedProx if configured
    if hlpr.params.fedAgg == 'fedprox':
        global_model = hlpr.task.prepare_global_model(model)

    model.train()

    # Train for specified number of local epochs
    for local_epoch in range(hlpr.params.fl_local_epochs):
        for batch_idx, data in enumerate(train_loader):
            batch = hlpr.task.get_batch(batch_idx, data)

            # Zero gradients
            model.zero_grad()

            # Compute loss using standard method
            loss = hlpr.attack.compute_blind_loss(model, criterion, batch, False)

            # Add FedProx regularization if enabled
            if hlpr.params.fedAgg == 'fedprox':
                loss += hlpr.task.compute_proximal_term(
                    model,
                    global_model,
                    hlpr.params.fedprox_mu
                )

            # Backward pass and optimization
            loss.backward()
            optimizer.step()

            # Report training metrics
            hlpr.report_training_losses_scales(batch_idx, local_epoch, fl_attacker=False)

            # Check for early stopping
            if batch_idx == hlpr.params.max_batch_id:
                break

    return model
