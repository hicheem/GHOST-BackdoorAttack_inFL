
from utils.helper import Helper
import torch


def train(hlpr: Helper, epoch, model, optimizer, train_loader, gan):

    _, augmented_loader = hlpr.task.complete_train_loader_fixed_samples(train_loader, gan, epoch=epoch)
    train_loader = augmented_loader

    if hlpr.params.fedAgg == 'fedprox':
        global_model = hlpr.task.prepare_global_model(model)

    device = hlpr.params.device
    criterion = hlpr.task.criterion  # keep existing task loss (e.g. BCE or CrossEntropy)
    model.train()

    poisoned_classes = set([5, 6, 7, 8, 9]) if hlpr.params.dataset == "mnist" else  \
                            set([7, 8, 9]) if hlpr.params.dataset in ["cifar10", "cifar100"] else \
                            set([36, 37, 38, 39, 40, 41, 42]) if hlpr.params.dataset == "gtsrb" else \
                            set([6, 7, 8, 9]) if (hlpr.params.dataset == "medmnist" and hlpr.params.data_flag == "organamnist") else \
                            set([0, 1]) if (hlpr.params.dataset == "medmnist" and hlpr.params.data_flag == "octmnist") else None
                            
                            # set([3]) if (hlpr.params.dataset == "medmnist" and hlpr.params.data_flag == "bloodmnist") else \
                            # set([2]) if (hlpr.params.dataset == "medmnist" and hlpr.params.data_flag == "pathmnist") else \

    local_epochs = hlpr.params.fl_attacker_local_epochs
    # optional batch limit per epoch
    max_batch_id = getattr(hlpr.params, "max_batch_id", None)

    for local_epoch in range(local_epochs):
        for i, data in enumerate(train_loader):

            batch = hlpr.task.get_batch(i, data)            
            
            # batch = hlpr.attack.synthesizer.make_backdoor_batch(batch, attack=True)

            # outputs = model(batch.inputs)
            # loss = criterion(outputs, batch.labels).mean()

            poisoned_batch = hlpr.attack.synthesizer.make_backdoor_batch(batch, attack=True, test=True)
            
            poison_mask = torch.zeros_like(batch.labels, dtype=torch.bool)
            for c in poisoned_classes:
                poison_mask = poison_mask | (batch.labels == c)

            clean_mask = ~poison_mask

            model.zero_grad()
            
            if poison_mask.any():
                poisoned_inputs, poisoned_labels = poisoned_batch.inputs[poison_mask], poisoned_batch.labels[poison_mask]
                outputs_1 = model(poisoned_inputs)
                L1 = criterion(outputs_1, poisoned_labels).mean()
            else:
                L1 = torch.tensor(0.0, device=device)

            if clean_mask.any():
                clean_inputs, clean_labels = batch.inputs[clean_mask], batch.labels[clean_mask]
                outputs_2 = model(clean_inputs)
                L2 = criterion(outputs_2, clean_labels).mean()
            else:
                L2 = torch.tensor(0.0, device=device)
            
            outputs_rc_full = model(batch.inputs) 
            L3 = criterion(outputs_rc_full, batch.labels).mean()
        
            loss = L1 + 0.1 * (L2 + L3)
            if hlpr.params.fedAgg == 'fedprox':
                loss += hlpr.task.compute_proximal_term(model, global_model, hlpr.params.fedprox_mu)

            loss.backward()
            optimizer.step()

    return model
