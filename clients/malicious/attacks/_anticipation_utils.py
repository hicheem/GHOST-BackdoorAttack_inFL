"""Shared utilities for anticipatory attacks (ghost and think_two).

This module contains common functionality used by anticipatory attack
strategies to simulate federated learning rounds and optimize for
persistence across aggregation.
"""

import torch
from utils.helper import Helper


def simulate_federated_update(
    hlpr: Helper,
    epoch: int,
    anticipate_i: int,
    anticipate_model,
    params: dict,
    buffers: dict,
    anticipate_data
) -> dict:
    """
    Simulate a federated learning update step.

    This function simulates what benign clients would do in a federated
    learning round, allowing the attacker to anticipate future model states.

    Args:
        hlpr: Helper object
        epoch: Current epoch
        anticipate_i: Anticipation step index
        anticipate_model: Model for functional calls
        params: Current model parameters
        buffers: Current model buffers
        anticipate_data: Data loader for simulation

    Returns:
        Updated parameters after simulation
    """
    lr = hlpr.params.lr * hlpr.params.gamma ** epoch

    def compute_loss(params, inputs, targets):
        prediction = torch.func.functional_call(
            anticipate_model,
            params,
            (inputs,)
        )
        return torch.nn.functional.cross_entropy(prediction, targets)

    # Simulate training on anticipate data
    for i, data in enumerate(anticipate_data):
        batch = hlpr.task.get_batch(i, data)

        # Perform local epochs of SGD
        for _ in range(hlpr.params.fl_local_epochs):
            grads = torch.func.grad(compute_loss)(params, batch.inputs, batch.labels)
            grads_values = list(grads.values())
            params_values = list(params.values())
            params_values = [p - g * lr for p, g in zip(params_values, grads_values)]
            params = dict(zip(params.keys(), params_values))

        # Control number of batches based on configuration
        if hlpr.params.use_multi_batch:
            if hlpr.params.dataset in ["cifar10", "gtsrb"]:
                if anticipate_i <= 1:
                    if i == hlpr.params.num_batch_used_gan:
                        break
                elif anticipate_i > 1:
                    if i == 0:
                        break
            elif hlpr.params.dataset in ["mnist", "medmnist"]:
                if i == 10:
                    break
        else:
            break

    return params
