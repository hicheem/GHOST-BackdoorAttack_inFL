"""Core backdoor training utilities shared across attacks.

This module provides reusable training functions for backdoor attacks,
reducing duplication across basic, badsfl, and other attack implementations.
"""

from utils.helper import Helper


def train_backdoor_model(
    hlpr: Helper,
    model,
    optimizer,
    train_loader,
    trigger_index=None
):
    """
    Standard backdoor training procedure.

    This function implements the core backdoor training loop used by
    basic attacks and BadSFL. It applies backdoor triggers to training
    batches and trains the model using standard supervised learning.
    Additonally, The DBA Attack where the trigger_index is not None, the trigger_index is uniquer per malicious client and is used to determine the trigger pattern to apply to the batch.
                 In test time, the trigger_index is set to -1 to apply the global aggregated trigger.

    Args:
        hlpr: Helper object with task and params
        model: Model to train
        optimizer: Optimizer for training
        train_loader: Training data loader
        trigger_index: Index of trigger pattern to use (optional)

    Returns:
        Trained model with backdoor
    """
    criterion = hlpr.task.criterion

    # Handle FedProx if configured
    if hlpr.params.fedAgg == 'fedprox':
        global_model = hlpr.task.prepare_global_model(model)

    model.train()

    # Train for attacker's local epochs
    for local_epoch in range(hlpr.params.fl_attacker_local_epochs):
        for i, data in enumerate(train_loader):
            # Get batch and apply backdoor
            batch = hlpr.task.get_batch(i, data)
            batch = hlpr.synthesizer.make_backdoor_batch(
                batch,
                attack=True,
                trigger_index=trigger_index
            )

            # Standard training step
            optimizer.zero_grad()
            outputs = model(batch.inputs)
            loss = criterion(outputs, batch.labels).mean()

            # Add FedProx regularization if enabled
            if hlpr.params.fedAgg == 'fedprox':
                loss += hlpr.task.compute_proximal_term(
                    model,
                    global_model,
                    hlpr.params.fedprox_mu
                )

            loss.backward()
            optimizer.step()

            # Report metrics
            hlpr.report_training_losses_scales(i, local_epoch, fl_attacker=True)

            # Early stopping if configured
            if i == hlpr.params.max_batch_id:
                break

    return model
