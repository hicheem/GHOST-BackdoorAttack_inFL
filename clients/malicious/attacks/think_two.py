"""Think-Two Attack: Anticipatory attack without GAN augmentation.

This attack anticipates future federated learning rounds by simulating
multiple steps ahead, optimizing the attack model to be effective even
after several rounds of aggregation.

No GAN is used - works directly with the original training data.
"""

import copy
import torch
from tqdm.auto import tqdm
from utils.helper import Helper
from clients.malicious.attacks._anticipation_utils import simulate_federated_update


def train(hlpr: Helper, epoch: int, model, train_loader, gan=None):
    """
    Train attack model using think-two anticipation strategy.

    Args:
        hlpr: Helper object with task and params
        epoch: Current training epoch
        model: Model to train
        train_loader: Training data loader

    Returns:
        Trained attack model
    """
    # Create copies for anticipation simulation
    attack_model = copy.deepcopy(model)
    anticipate_model = copy.deepcopy(model)
    criterion = hlpr.task.criterion
    anticipate_steps = hlpr.params.anticipate_steps

    # Handle FedProx if configured
    if hlpr.params.fedAgg == 'fedprox':
        global_model = hlpr.task.prepare_global_model(model)

    # Store initial attack parameters
    attack_params = dict(attack_model.named_parameters())
    attack_buffers = dict(attack_model.named_buffers())

    # Create optimizer for attack model
    optimizer = hlpr.task.make_anticipate_optimizer(
        attack_model.parameters(),
        epoch=epoch
    )

    # Use original training data
    anticipate_data = train_loader

    # Training loop
    progress = tqdm(
        range(hlpr.params.fl_attacker_local_epochs),
        desc='Think-Two Attack',
        colour='blue'
    )

    for _ in progress:
        for i, data in enumerate(train_loader):
            # Get current model parameters for simulation
            curr_params = dict(anticipate_model.named_parameters())
            curr_buffers = dict(anticipate_model.named_buffers())

            # Freeze parameters for functional simulation
            for param in curr_params.values():
                param.requires_grad_(False)

            # Prepare backdoor batch
            batch = hlpr.task.get_batch(i, data)
            batch = hlpr.attack.synthesizer.make_backdoor_batch(
                batch,
                attack=True
            )

            optimizer.zero_grad()
            loss = None

            # Simulate multiple anticipation steps
            for anticipate_i in range(anticipate_steps):
                if anticipate_i == 0:
                    # Estimate other users' updates
                    curr_params = simulate_federated_update(
                        hlpr,
                        epoch + anticipate_i,
                        anticipate_i,
                        anticipate_model,
                        curr_params,
                        curr_buffers,
                        anticipate_data
                    )

                    # Integrate attack parameters at step 0
                    curr_params = {
                        name: (attack_params[name] + curr_params[name] * (hlpr.params.fl_no_models - 1)) / hlpr.params.fl_no_models
                        for name in curr_params.keys()
                    }
                    curr_buffers = {
                        name: (attack_buffers[name] + curr_buffers[name] * (hlpr.params.fl_no_models - 1)) / hlpr.params.fl_no_models
                        for name in curr_buffers.keys()
                    }
                else:
                    # Continue normal federated updates without attack integration to simulate benign overrides
                    curr_params = simulate_federated_update(
                        hlpr,
                        epoch + anticipate_i,
                        anticipate_i,
                        anticipate_model,
                        curr_params,
                        curr_buffers,
                        anticipate_data
                    )

                # Compute adversarial loss at this step
                def compute_loss(params, inputs, targets):
                    prediction = torch.func.functional_call(
                        anticipate_model,
                        params,
                        (inputs,)
                    )
                    return torch.nn.functional.cross_entropy(prediction, targets)

                curr_loss = compute_loss(curr_params, batch.inputs, batch.labels)

                # Accumulate loss across anticipation steps
                if loss is None:
                    loss = curr_loss
                else:
                    loss += curr_loss

            # Add FedProx regularization if enabled
            if hlpr.params.fedAgg == 'fedprox':
                loss += hlpr.task.compute_proximal_term(
                    attack_model,
                    global_model,
                    hlpr.params.fedprox_mu
                )

            # Update attack model
            loss.backward()
            optimizer.step()

    return attack_model
