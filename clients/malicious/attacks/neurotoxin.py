
import torch
from tqdm.auto import tqdm
from utils.helper import Helper
import numpy as np




def neurotoxin_attack(hlpr:Helper, epoch, model, train_loader, criterion, ratio=0.5):
    
    if hlpr.params.fedAgg == 'fedprox':
        global_model = hlpr.task.prepare_global_model(model)
    model.train()

    criterion = hlpr.task.criterion
    optimizer = hlpr.task.make_optimizer(model, epoch=epoch, hlpr=hlpr, attack=True)

    mask_grad_list = grad_mask_cv(hlpr, model, train_loader, criterion, ratio)

    for _ in range(hlpr.params.fl_attacker_local_epochs):
        for i, data in enumerate(tqdm(train_loader, desc='Neurotoxin Training', colour='red')):

            batch = hlpr.task.get_batch(i, data)
            batch = hlpr.attack.synthesizer.make_backdoor_batch(batch, attack=True)

            optimizer.zero_grad()
            outputs = model(batch.inputs)
            loss = criterion(outputs, batch.labels).mean()
            if hlpr.params.fedAgg == 'fedprox':
                loss += hlpr.task.compute_proximal_term(model, global_model, hlpr.params.fedprox_mu)
            loss.backward()

            # Apply the gradient mask
            apply_grad_mask(model, mask_grad_list)

            optimizer.step()
    
def apply_grad_mask(model, mask_grad_list):
    mask_grad_list_copy = iter(mask_grad_list)
    for name, parms in model.named_parameters():
        if parms.requires_grad:
            parms.grad = parms.grad * next(mask_grad_list_copy)

def grad_mask_cv(hlpr:Helper, model, train_loader, criterion, ratio=0.5):
    """Generate a gradient mask based on the given dataset"""
    model.train()
    model.zero_grad()

    for i, data in enumerate(tqdm(train_loader, desc='Computing Gradient Mask', colour='blue')):
        batch = hlpr.task.get_batch(i, data)

        outputs = model(batch.inputs)
        loss = criterion(outputs, batch.labels).mean()
        loss.backward(retain_graph=True)

        if i == 15:
            break

    mask_grad_list = []
    # if helper.params['aggregate_all_layer'] == 1:
    if True:
        grad_list = []
        grad_abs_sum_list = []
        k_layer = 0
        for _, parms in model.named_parameters():
            if parms.requires_grad and parms.grad is not None:
                grad_list.append(parms.grad.abs().view(-1))
                grad_abs_sum_list.append(parms.grad.abs().view(-1).sum().item())
            k_layer += 1

        grad_list = torch.cat(grad_list).cuda()
        _, indices = torch.topk(-1*grad_list, int(len(grad_list)*ratio))
        mask_flat_all_layer = torch.zeros(len(grad_list)).cuda()
        mask_flat_all_layer[indices] = 1.0

        count = 0
        percentage_mask_list = []
        k_layer = 0
        grad_abs_percentage_list = []
        for _, parms in model.named_parameters():
            if parms.requires_grad and parms.grad is not None:
                gradients_length = len(parms.grad.abs().view(-1))

                mask_flat = mask_flat_all_layer[count:count + gradients_length ].cuda()
                mask_grad_list.append(mask_flat.reshape(parms.grad.size()).cuda())

                count += gradients_length

                percentage_mask1 = mask_flat.sum().item()/float(gradients_length)*100.0

                percentage_mask_list.append(percentage_mask1)

                grad_abs_percentage_list.append(grad_abs_sum_list[k_layer]/np.sum(grad_abs_sum_list))

                k_layer += 1

    return mask_grad_list