from tasks.batch import Batch
from tasks.task import Task
from utils.parameters import Params
# from clients.maliciousClient import MaliciousClient


class Synthesizer:
    params: Params
    task: Task

    def __init__(self, task: Task):
        self.task = task
        self.params = task.params
        self.small_trigger = self.params.small_trigger
    
    def set_mal_client(self, mal_client):
        self.mal_client = mal_client

    def make_backdoor_batch(self, batch: Batch, test=False, attack=True, clean_labels=False, trigger_index=None) -> Batch:

        # Don't attack if only normal loss task.
        if (not attack) or (self.params.loss_tasks == ['normal'] and not test):
            return batch

        if test:
            attack_portion = batch.batch_size
        else:
            attack_portion = round(
                batch.batch_size * self.params.poisoning_proportion)
            if attack_portion < 1:
                attack_portion = 1

        backdoored_batch = batch.clone()
        self.apply_backdoor(backdoored_batch, attack_portion, clean_labels=clean_labels, trigger_index=trigger_index)

        return backdoored_batch

    def apply_backdoor(self, batch, attack_portion, clean_labels, trigger_index):
        """
        Modifies only a portion of the batch (represents batch poisoning).

        :param batch:
        :return:
        """
        self.synthesize_inputs(batch=batch, attack_portion=attack_portion, trigger_index=trigger_index)
        if not clean_labels:
            self.synthesize_labels(batch=batch, attack_portion=attack_portion)

        return

    def synthesize_inputs(self, batch, attack_portion=None, trigger_index=None):
        raise NotImplemented

    def synthesize_labels(self, batch, attack_portion=None):
        raise NotImplemented
