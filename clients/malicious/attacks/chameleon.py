
import torch
from utils.helper import Helper
import copy
from tqdm.auto import tqdm

def chameleon(hlpr: Helper, epoch, local_model, contrastive_model, train_loader, SupConLoss, logger):
    
    target_model = copy.deepcopy(local_model)
    target_model_copy = copy.deepcopy(target_model)

    if hlpr.params.fedAgg == 'fedprox':
        global_model = hlpr.task.prepare_global_model(local_model)

    ### This is for calculating distances
    target_params_variables = dict()
    for name, param in target_model_copy.named_parameters():
        target_params_variables[name] = target_model_copy.state_dict()[name].clone().detach().requires_grad_(False)

    
    model = local_model
    ## Synchronize LR and models
    for params in model.named_parameters():
        params[1].requires_grad = True

    optimizer = hlpr.task.make_optimizer(model, epoch=epoch)

    model.train()
    contrastive_model.copy_params(model.state_dict())

    poison_lr = 0.005
    momentum_contrastive=0.9
    decay_contrastive=0.0005
    milestones_conrtastive = [3, 5, 7, 9]
    lr_gamma_contrastive = 0.1
    retrain_no_times = 10
    step_lr = True

    contrastive_loss_scale_weight = 6
    contrastive_loss_down_scale_weight = 1
    contrastive_loss_weight = 1

    poison_optimizer_contrastive = torch.optim.SGD(filter(lambda p:p.requires_grad, contrastive_model.parameters()), lr=poison_lr,
                                               momentum=momentum_contrastive,
                                               weight_decay=decay_contrastive)
    scheduler_contrastive = torch.optim.lr_scheduler.MultiStepLR(poison_optimizer_contrastive,
                                                             milestones=milestones_conrtastive,
                                                             gamma=lr_gamma_contrastive)

    try:
        contrastive_progress = tqdm(range(1, retrain_no_times + 1), colour='green')
        for internal_epoch in contrastive_progress:
            
            for i, data in enumerate(train_loader):
                
                batch = hlpr.task.get_batch(i, data)
                batch = hlpr.attack.synthesizer.make_backdoor_batch(batch, attack=True)

                poison_optimizer_contrastive.zero_grad()
                outputs = contrastive_model(batch.inputs)
                contrastive_loss, nan_loss = SupConLoss(outputs, batch.labels,                                                
                                                scale_weight = contrastive_loss_scale_weight,
                                                down_scale_weight = contrastive_loss_down_scale_weight,
                                                helper=hlpr)
                
                loss = contrastive_loss_weight * contrastive_loss
                if not nan_loss:
                    loss.backward()
                    # tqdm.write(f'Contrastive Loss: {contrastive_loss.item()}')
                    poison_optimizer_contrastive.step()
                if step_lr:
                    scheduler_contrastive.step()
                    # logger.info(f'Current lr: {scheduler_contrastive.get_lr()}')
                else:
                    logger.info('Nan Loss ignore batch index {}'.format(i))

    
    except ValueError:
        logger.info('Converged earlier') 
    
    model.copy_params(contrastive_model.state_dict())

    for params in model.named_parameters():
        if ((hlpr.params.dataset == 'cifar10' or hlpr.params.dataset == 'gtsrb' or hlpr.params.dataset == 'cifar100') and params[0] != 'fc.weight' and params[0] != 'fc.bias') or (hlpr.params.dataset == 'mnist' and params[0] != 'fc2.weight' and params[0] != 'fc2.bias'):
            params[1].requires_grad = False
    
    # poison_optimizer = torch.optim.SGD(filter(lambda p:p.requires_grad, model.parameters()), lr=poison_lr,
    #                                            momentum=helper.params.momentum,
    #                                            weight_decay=helper.params.decay)
    poison_optimizer = hlpr.task.make_optimizer(model, epoch=epoch, hlpr=hlpr, attack=True)

    # scheduler = torch.optim.lr_scheduler.MultiStepLR(poison_optimizer,
    #                                                          milestones=helper.params['milestones'],
    #                                                          gamma=helper.params['lr_gamma'])
    retrain_no_times = 3
    criterion = hlpr.task.make_criterion()

    try:
        train_progress = tqdm(range(1, retrain_no_times + 1))
        for internal_epoch in range(1, retrain_no_times + 1):
            # if step_lr:
            #     scheduler.step()
            #     logger.info(f'Current lr: {scheduler.get_lr()}')

            for i, data in enumerate(train_loader):

                batch = hlpr.task.get_batch(i, data)
                batch = hlpr.attack.synthesizer.make_backdoor_batch(batch, attack=True)

                poison_optimizer.zero_grad()

                outputs = model(batch.inputs)
                class_loss = criterion(outputs, batch.labels).mean()
                # distance_loss = model_dist_norm_var(model, target_params_variables)
                # alpha_loss = 1
                # loss = class_loss + alpha_loss * (1 - alpha_loss) * distance_loss
                loss = class_loss

                if hlpr.params.fedAgg == 'fedprox':
                    loss += hlpr.task.compute_proximal_term(model, global_model, hlpr.params.fedprox_mu)

                loss.backward()
                poison_optimizer.step()
            # print("loss", loss)
        
    except ValueError:
        logger.info('Converged earlier')


    return model