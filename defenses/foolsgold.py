import torch
import logging
import os
import numpy as np
import sklearn.metrics.pairwise as smp
from defenses.fedavg import FedAvg

logger = logging.getLogger('logger')

class Foolsgold(FedAvg):

    def save_history(self, userID = None, paramId=None):
        folderpath = f'foolsgold_{paramId}'
        if not os.path.exists(folderpath):
            os.makedirs(folderpath)
        history_name = '{0}/history_{1}.pth'.format(folderpath, userID)
        update_name = f'experiment_outcomes/defense_{self.params.defense}/saved_updates_{paramId}/update_{userID}.pth'
        model = torch.load(update_name)
        if os.path.exists(history_name):
            loaded_params = torch.load(history_name)
            history = dict()
            for name, data in loaded_params.items():
                if self.check_ignored_weights(name):
                    continue
                history[name] = data + model[name]
            torch.save(history, history_name)
        else:
            torch.save(model, history_name)

    def aggr(self, hlpr, weight_accumulator, _, round_participants):
        for user in round_participants:
            self.save_history(userID = user.user_id, paramId=hlpr.params.paramId)

        layer_name = 'fc2' if 'MNIST' in self.params.task else 'fc'
        epsilon = 1e-5
        folderpath = f'foolsgold_{hlpr.params.paramId}'
        # Load params
        his = []
        for user in round_participants:
            history_name = '{0}/history_{1}.pth'.format(folderpath, user.user_id)
            his_i_params = torch.load(history_name)
            for name, data in his_i_params.items():
                if layer_name in name:
                    his = np.append(his, (data.cpu().numpy()).flatten())
        his = np.reshape(his, (self.params.fl_no_models, -1))
        logger.info("FoolsGold: Finish loading history updates")
        cs = smp.cosine_similarity(his) - np.eye(self.params.fl_no_models)
        maxcs = np.max(cs, axis=1) + epsilon
        for i in range(self.params.fl_no_models):
            for j in range(self.params.fl_no_models):
                if i == j:
                    continue
                if maxcs[i] < maxcs[j]:
                    cs[i][j] = cs[i][j] * maxcs[i] / maxcs[j]
        logger.info("FoolsGold: Calculate max similarities")
        # Pardoning
        wv = 1 - (np.max(cs, axis=1))
        wv[wv > 1] = 1
        wv[wv < 0] = 0

        # Rescale so that max value is wv
        wv = wv / np.max(wv)
        wv[(wv == 1)] = .99
    
        # Logit function
        wv = (np.log((wv / (1 - wv)) + epsilon) + 0.5)
        wv[(np.isinf(wv) + wv > 1)] = 1
        wv[(wv < 0)] = 0
        
        # Federated SGD iteration
        logger.info(f"FoolsGold: Accumulation with lr {wv}")
        for i, user in enumerate(round_participants):
            update_name = f'experiment_outcomes/defense_{self.params.defense}/saved_updates_{hlpr.params.paramId}/update_{user.user_id}.pth'
            update_params = torch.load(update_name)
            update_norm = hlpr.task.get_update_norm(update_params)
            for name, data in update_params.items():
                if self.check_ignored_weights(name):
                    continue
                hlpr.task.dp_clip(data, update_norm)
                weight_accumulator[name].add_((wv[i]*data).to(self.params.device))
        return weight_accumulator