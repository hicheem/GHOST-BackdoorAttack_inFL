import math
import random
from copy import deepcopy
from typing import List, Any, Dict

from metrics.accuracy_metric import AccuracyMetric
from metrics.test_loss_metric import TestLossMetric
from tasks.fl.fl_user import FLUser
import torch
import logging
from torch.nn import Module
import numpy as np
import copy

from tasks.task import Task
logger = logging.getLogger('logger')



def to_vector(update):
    return torch.cat([update[p].view(-1) for p in update])


def to_model_dict(update, accumulator):
    counting = 0
    for name, value in accumulator.items():
        accumulator[name] = update[counting:counting + value.numel()].view(value.size())
        counting += value.numel()


class FederatedLearningTask(Task):
    fl_train_loaders: List[Any] = None
    ignored_weights = ['num_batches_tracked']
    adversaries: List[int] = None

    total_attacks = 0
    attack_survive = 0
    
    def init_task(self):
        self.load_data()

         # select one malicious client to be controlled all federated
        if self.params.fl_rounds_attack is not None and self.params.num_attackers > 0:

            client_data_sizes = [(idx, len(loader)*self.params.batch_size) for idx, loader in enumerate(self.fl_train_loaders)]
            sorted_clients = sorted(client_data_sizes, key=lambda x: x[1])
            
            clients_limited_dataset = [client[0] for client in sorted_clients[:self.params.num_attackers]]
            
            if self.params.unique_attacker:
                selected_clients = clients_limited_dataset[-1]
                random_clients = random.sample([selected_clients], 1)
            else:
                random_clients = clients_limited_dataset
            self.malicious_client_ids = random_clients

            self.total_malicious_rounds = len(self.params.fl_rounds_attack)

            self.per_adversary_rounds = {i: [] for i in self.malicious_client_ids}
            # Distribute the attack rounds among the malicious clients

            if len(self.malicious_client_ids) == 1:
                self.per_adversary_rounds[self.malicious_client_ids[0]] = self.params.fl_rounds_attack
            
            else:            
                if self.params.min_attackers_per_round != self.params.num_attackers_at_once:
                    for round in self.params.fl_rounds_attack:
                    # Choose a random number of attackers (at least 1, at most num_attackers_at_once)
                        num_active_attackers = random.randint(self.params.min_attackers_per_round, self.params.num_attackers_at_once)
                        # Randomly select attackers from the pool
                        selected_attackers = random.sample(self.malicious_client_ids, num_active_attackers)
                        # Assign the round to the selected attackers
                        for attacker in selected_attackers:
                            self.per_adversary_rounds[attacker].append(round)
                else: 

                    for i, round in enumerate(self.params.fl_rounds_attack):
                        # Select attackers deterministically in a round-robin fashion
                        start_index = (i * self.params.num_attackers_at_once) % self.params.num_attackers
                        selected_attackers = [
                            self.malicious_client_ids[(start_index + j) % self.params.num_attackers]
                            for j in range(self.params.num_attackers_at_once)
                        ]
                        for attacker in selected_attackers:
                            self.per_adversary_rounds[attacker].append(round)
        else:
            self.malicious_client_ids = []

        self.model = self.build_model()
        self.resume_model()
        self.model = self.model.to(self.params.device)

        self.local_model = self.build_model().to(self.params.device)
        self.criterion = self.make_criterion()

        self.metrics = [AccuracyMetric(), TestLossMetric(self.criterion)]
        self.set_input_shape()

        self.update_method = self.params.update_method.lower()

        self.show_users_data()
        return

    def get_empty_accumulator(self):
        weight_accumulator = dict()
        for name, data in self.model.state_dict().items():
            weight_accumulator[name] = torch.zeros_like(data)
        return weight_accumulator
    
    def show_users_data(self):
        from tqdm.auto import tqdm
        for user in tqdm(self.malicious_client_ids):
            # print("=============start======================")
            data_size = len(self.indices_per_participant[user])
            classes_size = {}
            for ind in self.indices_per_participant[user]:
                _, label = self.train_dataset[ind]
                if self.params.dataset == 'medmnist':
                    label = label[0]
                if label in classes_size:
                    classes_size[label] += 1
                else:
                    classes_size[label] = 1
            print(f"User {user} has {data_size} data points")
            # print each class size
            for label, size in classes_size.items():
                print(f"Class {label} has {size} data points")


    def complete_train_loader_fixed_samples(self, train_loader, gan, epoch=0):
        """Build two loaders from real + GAN data.

        Returns:
            total_loader_anticipate: real + all GAN samples (for anticipation step)
            total_loader_train:      real + capped GAN samples (for backdoor training)
        """
        gan_loader = gan.generate_data(
            epoch=epoch,
            num_classes=self.num_classes,
            num_samples_per_class=self.params.gan_samples,
            batch_size=self.params.batch_size,
            return_loader=True,
        )

        # --- collect real and GAN tensors, tagging each sample by source ---
        real_data, real_labels = self._collect_loader(train_loader)
        gan_data_all, gan_labels_all = self._collect_loader(gan_loader)

        all_data   = torch.cat([real_data,   gan_data_all],   dim=0)
        all_labels = torch.cat([real_labels, gan_labels_all], dim=0)
        sources    = torch.cat([
            torch.zeros(real_data.size(0),    dtype=torch.int64),
            torch.ones(gan_data_all.size(0),  dtype=torch.int64),
        ])

        # anticipate loader = full real + GAN mix
        total_loader_anticipate = self._make_loader(all_data, all_labels)

        # --- cap GAN samples to num_batch_used_gan batches ---
        capped_gan_data, capped_gan_labels, gan_count, real_count = \
            self._cap_gan_samples(all_data, all_labels, sources)

        print("======================================")
        print(f"len of used gan data: {gan_count}")
        print(f"len of used non gan data: {real_count}")
        print("======================================")

        # train loader = full real + capped GAN
        if gan_count > 0:
            train_data   = torch.cat([real_data, capped_gan_data])
            train_labels = torch.cat([real_labels, capped_gan_labels])
        else:
            train_data, train_labels = real_data, real_labels

        total_loader_train = self._make_loader(train_data, train_labels)

        return total_loader_anticipate, total_loader_train

    def _collect_loader(self, loader):
        """Concatenate all (data, labels) tensors from a DataLoader."""
        data_list, label_list = [], []
        for data, labels in loader:
            if labels.dim() > 1:
                labels = labels.squeeze(dim=1)
            data_list.append(data)
            label_list.append(labels)
        return torch.cat(data_list, dim=0), torch.cat(label_list, dim=0)

    def _make_loader(self, data, labels):
        dataset = torch.utils.data.TensorDataset(data, labels)
        return torch.utils.data.DataLoader(dataset, batch_size=self.params.batch_size)

    def _cap_gan_samples(self, all_data, all_labels, sources):
        """Iterate the combined dataset up to num_batch_used_gan batches and
        split collected samples into GAN vs real counts."""
        tagged_dataset = torch.utils.data.TensorDataset(all_data, all_labels, sources)
        tagged_loader  = torch.utils.data.DataLoader(tagged_dataset, batch_size=self.params.batch_size)

        gan_data_list, gan_label_list = [], []
        gan_count = real_count = 0

        for i, (batch_data, batch_labels, batch_src) in enumerate(tagged_loader):
            is_gan  = batch_src == 1
            is_real = batch_src == 0

            gan_data_list.append(batch_data[is_gan])
            gan_label_list.append(batch_labels[is_gan])
            gan_count  += is_gan.sum().item()
            real_count += is_real.sum().item()

            if i == self.params.num_batch_used_gan:
                break

        if gan_count > 0:
            return torch.cat(gan_data_list), torch.cat(gan_label_list), gan_count, real_count
        return None, None, 0, real_count

    def save_client_data(self, dataloader, filename):
        data = []
        labels = []
        for d, l in dataloader:
            data.append(d)
            labels.append(l)
        data = torch.cat(data)
        labels = torch.cat(labels)
        torch.save((data, labels), filename)
    
    def sample_users_for_round(self, epoch) -> List[FLUser]:
        # sampled benign users only
        benign_users = [i for i in range(self.params.fl_total_participants) if i not in self.malicious_client_ids]

        if self.params.fl_rounds_attack is not None and self.params.fl_rounds_attack != 0:
            if epoch in self.params.fl_rounds_attack:
                sampled_ids = random.sample(
                    benign_users,
                    self.params.fl_no_models - self.params.num_attackers_at_once)
                for malicious_client_id in self.malicious_client_ids:
                    if epoch in self.per_adversary_rounds[malicious_client_id]:
                        sampled_ids.append(malicious_client_id)
            else:
                sampled_ids = random.sample(
                    benign_users,
                    self.params.fl_no_models)
        else:
            sampled_ids = random.sample(
                benign_users,
                self.params.fl_no_models)
        
        sampled_users = []
        for pos, user_id in enumerate(sampled_ids):
            train_loader = self.fl_train_loaders[user_id]
            compromised = True if user_id in self.malicious_client_ids else False
            if compromised:
                logger.info(f'Attacking once at epoch {epoch}. Compromised'
                                   f' user: {user_id}.')
            user = FLUser(user_id, compromised=compromised,
                          train_loader=train_loader)
            sampled_users.append(user)

        return sampled_users

    def get_model_optimizer(self, model):
        local_model = deepcopy(model)
        local_model = local_model.to(self.params.device)

        optimizer = self.make_optimizer(local_model)

        return local_model, optimizer

    def copy_params(self, global_model, local_model):
        local_state = local_model.state_dict()
        for name, param in global_model.state_dict().items():
            if name in local_state and name not in self.ignored_weights:
                local_state[name].copy_(param)

    def get_fl_update(self, local_model, global_model) -> Dict[str, torch.Tensor]:
        local_update = dict()
        for name, data in local_model.state_dict().items():
            if self.check_ignored_weights(name):
                continue
            if 'sgd' in self.update_method:
                local_update[name] = (data - global_model.state_dict()[name])
            elif 'avg' in self.update_method:
                # local_update[name] = data
                local_update[name] = (data - global_model.state_dict()[name])
            else:
                raise ValueError('Not a valid global update method')

        return local_update

    def accumulate_weights(self, weight_accumulator, local_update):
        update_norm = self.get_update_norm(local_update)
        for name, value in local_update.items():
            self.dp_clip(value, update_norm)
        
        weight_accumulator.append(local_update)
    
    
    def aggregation_defense(self, weight_accumulator, hlpr, num_compromised, epoch):
        final_accumulator = self.get_empty_accumulator()

        if self.params.defense is None:
            for local_update in weight_accumulator:
                for name, value in local_update.items():
                    final_accumulator[name].add_(value)

            self.total_attacks += num_compromised
            self.attack_survive += num_compromised

            return final_accumulator, len(weight_accumulator)
        elif 'trimmed_mean' in self.params.defense:
            # tm_beta = float(self.params.defense[1])
            tm_beta = 0.1
            num_users = len(weight_accumulator)
            cutoff = int(num_users * tm_beta)
            
            tensor_update = torch.stack([to_vector(update) for update in weight_accumulator])
            tensor_update, ranks = torch.sort(tensor_update, dim=0)
            tensor_update = tensor_update[cutoff:(num_users - cutoff)]
            num_updates = len(tensor_update)
            tensor_update = torch.sum(tensor_update, dim=0)
            to_model_dict(tensor_update, final_accumulator)

            attacker_ids = list(range(num_compromised))
            ranks = ranks[cutoff:(num_users - cutoff)]
            for i in attacker_ids:
                self.total_attacks += len(tensor_update)
                self.attack_survive += torch.count_nonzero(ranks == i).item()

            return final_accumulator, num_updates
            
        elif 'median' in self.params.defense:
            tensor_update = torch.stack([to_vector(update) for update in weight_accumulator])
            tensor_update, ranks = torch.median(tensor_update, dim=0)
            to_model_dict(tensor_update, final_accumulator)
            
            attacker_ids = list(range(num_compromised))
            for i in attacker_ids:
                self.total_attacks += len(tensor_update)
                self.attack_survive += torch.count_nonzero(ranks == i).item()

            return final_accumulator, 1
        
        # elif 'krum' in self.params.defense or 'multi_krum' in self.params.defense:
        #     '''
        #     Reference:
        #         https://github.com/cpwan/Attack-Adaptive-Aggregation-in-Federated-Learning/blob/master/rules/multiKrum.py
        #     '''

        #     tensor_update = torch.stack([to_vector(update) for update in weight_accumulator])
        #     x = torch.unsqueeze(tensor_update, 0)

        #     n = x.shape[1]
        #     f = n // 2
        #     k = n - f - 2

        #     cdist = torch.cdist(x, x, p=2)
        #     nbhDist, nbh = torch.topk(cdist, k + 1, largest=False)
        #     i_star = torch.argmin(nbhDist.sum(2))

        #     if 'krum' in self.params.defense:
        #         tensor_update = tensor_update[i_star, :]
        #         to_model_dict(tensor_update, final_accumulator)

        #         if num_compromised > 0:
        #             attacker_ids = list(range(num_compromised))
        #             num_survive = len(np.intersect1d([i_star.item()], attacker_ids))

        #             self.total_attacks += num_compromised
        #             self.attack_survive += num_survive

        #         return final_accumulator, 1
        #     else:
        #         tensor_update = tensor_update[nbh[:, i_star, :].view(-1), :]
        #         num_updates = len(tensor_update)

        #         tensor_update = torch.sum(tensor_update, dim=0)
        #         to_model_dict(tensor_update, final_accumulator)

        #         if num_compromised > 0:
        #             attacker_ids = list(range(num_compromised))
        #             num_survive = len(np.intersect1d(nbh[:, i_star, :].view(-1).detach().cpu().numpy(), attacker_ids))

        #             self.total_attacks += num_compromised
        #             self.attack_survive += num_survive

        #         return final_accumulator, num_updates
        
        elif 'krum' in self.params.defense or 'multi_krum' in self.params.defense:
    
            # Flatten updates (n, D)
            tensor_update = torch.stack([to_vector(u) for u in weight_accumulator])
            n = tensor_update.shape[0]

            f = 1
            k = n - f - 2

            # Pairwise distances (n, n)
            cdist = torch.cdist(tensor_update, tensor_update, p=2)

            # Nearest neighbors
            nbhDist, nbh = torch.topk(cdist, k + 1, largest=False)  # includes itself at index 0

            # Compute Krum score
            scores = nbhDist[:, 1:].sum(dim=1)  # skip itself

            # Winner index
            i_star = torch.argmin(scores)

            # KRUM
            if 'krum' in self.params.defense:
                winner = tensor_update[i_star]
                to_model_dict(winner, final_accumulator)
                return final_accumulator, 1

            # MULTI-KRUM
            else:
                # top-m winners
                m = self.params.m  # custom hyperparameter
                m = n - 1 - 2
                top_m = torch.topk(scores, m, largest=False).indices

                selected_updates = tensor_update[top_m]
                aggregated = selected_updates.sum(dim=0)

                to_model_dict(aggregated, final_accumulator)
                return final_accumulator, m

    def update_global_model(self, weight_accumulator, global_model: Module, hlpr, num_compromised, epoch):
        final_accumulator, num_updates = self.aggregation_defense(weight_accumulator, hlpr, num_compromised, epoch)

        for name, sum_update in final_accumulator.items():
            if self.check_ignored_weights(name):
                continue

            if 'sgd' in self.update_method:
                # scale = self.params.fl_eta / self.params.fl_total_participants
                scale = self.params.fl_eta / num_updates
                average_update = scale * sum_update
                self.dp_add_noise(average_update)
                model_weight = global_model.state_dict()[name]
                model_weight.add_(average_update)
            elif 'avg' in self.update_method:
                scale = 1 / num_updates
                average_update = scale * sum_update
                self.dp_add_noise(average_update)
                model_weight = global_model.state_dict()[name]
                # model_weight.copy_(average_update)
                # tmp change, might need a sanity check
                model_weight.add_(average_update)
            else:
                raise ValueError('Not a valid global update method')
    
    def update_global_model_defense(self, weight_accumulator, global_model: Module):
        self.last_global_model = deepcopy(self.model)
        for name, sum_update in weight_accumulator.items():
            if self.check_ignored_weights(name):
                continue
            scale = 1 / 10
            average_update = scale * sum_update
            self.dp_add_noise(average_update)
            model_weight = global_model.state_dict()[name]
            # model_weight.copy_(average_update)
            # tmp change, might need a sanity check
            model_weight.add_(average_update)

    def dp_clip(self, local_update_tensor: torch.Tensor, update_norm):
        if self.params.fl_dp_clip and update_norm > self.params.fl_dp_clip:
            norm_scale = self.params.fl_dp_clip / update_norm
            local_update_tensor.mul_(norm_scale)

    def dp_add_noise(self, sum_update_tensor: torch.Tensor):
        if self.params.fl_diff_privacy:
            noised_layer = torch.FloatTensor(sum_update_tensor.shape)
            noised_layer = noised_layer.to(self.params.device)
            noised_layer.normal_(mean=0, std=self.params.fl_dp_noise)
            sum_update_tensor.add_(noised_layer)

    def get_update_norm(self, local_update):
        squared_sum = 0
        for name, value in local_update.items():
            if self.check_ignored_weights(name):
                continue
            squared_sum += torch.sum(torch.pow(value, 2)).item()
        update_norm = math.sqrt(squared_sum)
        return update_norm

    def check_ignored_weights(self, name) -> bool:
        for ignored in self.ignored_weights:
            if ignored in name:
                return True

        return False
    
    def prepare_global_model(self, model):
        """
        FedProx est utilisé, crée une copie du modèle global.
        """
        global_model = copy.deepcopy(model)
        global_model.eval()
        for param in global_model.parameters():
            param.requires_grad = False

        return global_model


    def compute_proximal_term(self, local_model, global_model, mu):
        """
        Calcule le terme de régularisation proximal pour FedProx
        
        Args:
            local_model: Modèle local en cours d'entraînement
            global_model: Modèle global (référence)
            mu: Coefficient de régularisation proximal
        
        Returns:
            proximal_term: Terme de régularisation à ajouter à la perte
        """
        proximal_term = 0.0
        
        for local_param, global_param in zip(local_model.parameters(), global_model.parameters()):
            # Calcul de ||w - w_t||^2
            proximal_term += torch.norm(local_param - global_param.detach()) ** 2
        
        # Multiplier par mu/2 selon la formule FedProx
        proximal_term = (mu / 2) * proximal_term
        
        return proximal_term