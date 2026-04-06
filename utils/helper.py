import importlib
import logging
import os
import random
from collections import defaultdict
from copy import deepcopy
from shutil import copyfile
from typing import Union
import csv
from tensorboard.backend.event_processing import event_accumulator


import numpy as np
import torch
import yaml
from torch.utils.tensorboard import SummaryWriter

from utils.attack import Attack
from synthesizers.synthesizer import Synthesizer
from tasks.fl.fl_task import FederatedLearningTask
from tasks.task import Task
from utils.parameters import Params
from utils.utils import create_logger, create_table
from dotenv import load_dotenv
load_dotenv()

runs_folder = os.getenv('RUNS_FLD')
saved_models_folder = os.getenv('SAVED_MODELS_FLD')
results_folder = os.getenv('RESULTS_FLD')

logger = logging.getLogger('logger')


class Helper:
    params: Params = None
    task: Union[Task, FederatedLearningTask] = None
    synthesizer: Synthesizer = None
    attack: Attack = None
    tb_writer: SummaryWriter = None

    def __init__(self, params):
        self.params = Params(**params)

        self.times = {'backward': list(), 'forward': list(), 'step': list(),
                      'scales': list(), 'total': list(), 'poison': list()}
        if self.params.random_seed is not None:
            self.fix_random(self.params.random_seed)

        self.make_folders()
        self.make_task()
        if self.params.defense is not None and self.params.defense not in ['krum', 'multi_krum', 'trimmed_mean', 'median']:
            self.make_defense()
        self.make_synthesizer()
        self.attack = Attack(self.params, self.synthesizer)

        if 'neural_cleanse' in self.params.loss_tasks:
            self.nc = True

        if 'spectral_evasion' in self.params.loss_tasks \
            or 'latent' in self.params.loss_tasks \
            or 'feature' in self.params.loss_tasks:
            self.attack.fixed_model = deepcopy(self.task.model)

        self.best_acc = .0

    def make_task(self):
        name_lower = self.params.task.lower()
        name_cap = self.params.task
        if self.params.fl:
            module_name = f'tasks.fl.{name_lower}_task'
            path = f'tasks/fl/{name_lower}_task.py'
        else:
            module_name = f'tasks.{name_lower}_task'
            path = f'tasks/{name_lower}_task.py'
        try:
            task_module = importlib.import_module(module_name)
            task_class = getattr(task_module, f'{name_cap}Task')
        except (ModuleNotFoundError, AttributeError):
            raise ModuleNotFoundError(f'Your task: {self.params.task} should '
                                      f'be defined as a class '
                                      f'{name_cap}'
                                      f'Task in {path}')
        self.task = task_class(self.params)
    
    def make_defense(self):
        # self.params.defense = self.params.defense[0]
        name_lower = self.params.defense.lower()
        name_cap = self.params.defense
        module_name = f'defenses.{name_lower}'
        try:
            defense_module = importlib.import_module(module_name)
            defense_class = getattr(defense_module, f'{name_cap}')
        except (ModuleNotFoundError, AttributeError):
            raise ModuleNotFoundError(f'Your defense: {self.params.defense} should '
                                      f'be one of the follow: FLAME, Deepsight, \
                                        Foolsgold, FLDetector, RFLBAT, FedFM, FedAvg', 'FAROS')
        self.defense = defense_class(self.params)

    def make_synthesizer(self):
        if self.params.synthesizer is None or self.params.synthesizer == 'None':
            self.synthesizer = None
            return
        name_lower = self.params.synthesizer.lower()
        name_cap = self.params.synthesizer
        module_name = f'synthesizers.{name_lower}_synthesizer'
        try:
            synthesizer_module = importlib.import_module(module_name)
            task_class = getattr(synthesizer_module, f'{name_cap}Synthesizer')
        except (ModuleNotFoundError, AttributeError):
            raise ModuleNotFoundError(
                f'The synthesizer: {self.params.synthesizer}'
                f' should be defined as a class '
                f'{name_cap}Synthesizer in '
                f'synthesizers/{name_lower}_synthesizer.py')
        self.synthesizer = task_class(self.task)

    def make_folders(self):
        log = create_logger()
        if self.params.log:
            try:
                os.makedirs(f'experiment_outcomes/{saved_models_folder}', exist_ok=True)
                os.mkdir(self.params.folder_path)
            except FileExistsError:
                log.info('Folder already exists')

            fh = logging.FileHandler(
                filename=f'{self.params.folder_path}/log.txt')
            formatter = logging.Formatter('%(asctime)s - %(name)s '
                                          '- %(levelname)s - %(message)s')
            fh.setFormatter(formatter)
            log.addHandler(fh)

            import sys
            log.addHandler(logging.StreamHandler(sys.stdout))

            log.warning(f'Logging to: {self.params.folder_path}')

            with open(f'{self.params.folder_path}/params.yaml.txt', 'w') as f:
                yaml.dump(self.params, f)

        if self.params.tb:
            # wr = SummaryWriter(log_dir=f'runs/{self.params.name}_{self.params.current_time}')
            wr = SummaryWriter(log_dir=f'experiment_outcomes/{runs_folder}/{self.params.name}')
            self.tb_writer = wr
            params_dict = self.params.to_dict()
            table = create_table(params_dict)
            self.tb_writer.add_text('Model Params', table)

    def save_model(self, model=None, epoch=0, val_acc=0):

        if self.params.save_model:
            logger.info(f"Saving model to {self.params.folder_path}.")
            model_name = '{0}/model_last.pt.tar'.format(self.params.folder_path)
            saved_dict = {'state_dict': model.state_dict(),
                          'epoch': epoch,
                          'lr': self.params.lr,
                          'params_dict': self.params.to_dict()}
            self.save_checkpoint(saved_dict, False, model_name)
            if epoch in self.params.save_on_epochs:
                logger.info(f'Saving model on epoch {epoch}')
                self.save_checkpoint(saved_dict, False,
                                     filename=f'{model_name}.epoch_{epoch}')
            if val_acc > self.best_acc:
                self.save_checkpoint(saved_dict, False, f'{model_name}.best')
                self.best_acc = val_acc
    
    def save_update(self, model=None, userID = 0):
        folderpath = f'experiment_outcomes/defense_{self.params.defense}/saved_updates_{self.params.paramId}'
        update_name = '{0}/update_{1}.pth'.format(folderpath, userID)
        torch.save(model, update_name)

    def save_checkpoint(self, state, is_best, filename='checkpoint.pth.tar'):
        if not self.params.save_model:
            return False
        torch.save(state, filename)

        if is_best:
            copyfile(filename, 'model_best.pth.tar')

    def flush_writer(self):
        if self.tb_writer:
            self.tb_writer.flush()

    def plot(self, x, y, name):
        if self.tb_writer is not None:
            self.tb_writer.add_scalar(tag=name, scalar_value=y, global_step=x)
            self.flush_writer()
        else:
            return False

    def report_training_losses_scales(self, batch_id, epoch, extra_info=None, fl_attacker=False):
        if fl_attacker:
            total_batches = len(self.task.train_loader)
            losses = [f'{x}: {np.mean(y):.2f}'
                    for x, y in self.params.running_losses.items()]
            scales = [f'{x}: {np.mean(y):.2f}'
                    for x, y in self.params.running_scales.items()]
            logger.warning(
                f'Epoch: {epoch:3d}. '
                f'Batch: {batch_id:5d}/{total_batches}. '
                f' Losses: {losses}.'
                f' Scales: {scales}')
        if not self.params.report_train_loss or \
                batch_id % self.params.log_interval != 0:
            return
        total_batches = len(self.task.train_loader)
        losses = [f'{x}: {np.mean(y):.2f}'
                  for x, y in self.params.running_losses.items()]
        scales = [f'{x}: {np.mean(y):.2f}'
                  for x, y in self.params.running_scales.items()]
        logger.info(
            f'Epoch: {epoch:3d}. '
            f'Batch: {batch_id:5d}/{total_batches}. '
            f' Losses: {losses}.'
            f' Scales: {scales}')
        for name, values in self.params.running_losses.items():
            self.plot(epoch * total_batches + batch_id, np.mean(values),
                      f'Train/Loss_{name}')
        for name, values in self.params.running_scales.items():
            self.plot(epoch * total_batches + batch_id, np.mean(values),
                      f'Train/Scale_{name}')

        if extra_info is not None:
            for name, values in extra_info.items():
                self.plot(epoch * total_batches + batch_id, values,
                        f'Train/{name}')

        self.params.running_losses = defaultdict(list)
        self.params.running_scales = defaultdict(list)

    @staticmethod
    def fix_random(seed=1):
        from torch.backends import cudnn

        logger.info('Setting random_seed seed for reproducible results.')
        random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        cudnn.deterministic = False
        cudnn.enabled = True
        cudnn.benchmark = True
        np.random.seed(seed)

        return True
    

    def export_metric_to_csv(self, task_type, paramId):
        """
        Export a specific metric to a CSV file.
        
        Args:
            hlpr: Helper object containing TensorBoard writer
            task_type: Either 'maintask' or 'backdoor'
            filename: Output CSV filename
        """
        if self.tb_writer is None:
            logger.warning("No TensorBoard writer found. Cannot export results.")
            return

        event_acc = event_accumulator.EventAccumulator(self.tb_writer.get_logdir())
        event_acc.Reload()

        # List all the available tags
        available_tags = event_acc.Tags()

        filename = f'experiment_outcomes/{results_folder}/{task_type}/' + self.params.name + f'_{task_type}.csv'

        # Define the metric name based on task type
        if task_type.lower() == 'maintask':
            metric_name = 'Maintask/Accuracy_Top-1'
        elif task_type.lower() == 'backdoor':
            metric_name = 'Backdoor/Accuracy_Top-1'
        else:
            logger.error(f"Invalid task_type: {task_type}. Must be 'maintask' or 'backdoor'.")
            return

        logger.info(f"Exporting {metric_name} from {self.tb_writer.get_logdir()} to {filename}")

        # Check if 'scalars' exist in tags
        if 'scalars' in available_tags:
            if metric_name in available_tags['scalars']:
                logger.info(f"Extracting values for: {metric_name}")
                
                # Open CSV file for writing
                with open(filename, mode='w', newline='') as file:
                    writer = csv.writer(file)
                    # Write the header
                    writer.writerow(['Step', 'Value'])
                    
                    # Extract scalar values and write to CSV
                    for scalar_event in event_acc.Scalars(metric_name):
                        writer.writerow([scalar_event.step, scalar_event.value])

                logger.info(f'{metric_name} results exported to {filename}')
            else:
                logger.warning(f"Tag '{metric_name}' not found in the log.")
        else:
            logger.warning("No scalar tags found in the TensorBoard log.")


    def export_all_results_to_csv(self, paramId: int):
        """
        Export both maintask and backdoor results to separate CSV files.
        """

        self.setup_results_directory()

        self.export_metric_to_csv('maintask', paramId)
        self.export_metric_to_csv('backdoor', paramId)
    
    def setup_results_directory(self):
        """
        Create and configure the results directory.
        """
        import os
        results_dir = f"experiment_outcomes/{results_folder}"
        if not os.path.exists(results_dir):
            os.makedirs(results_dir)
            logger.info(f"Created results directory: {results_dir}")

        main_task_dir = os.path.join(results_dir, "maintask")
        if not os.path.exists(main_task_dir):
            os.makedirs(main_task_dir)
            logger.info(f"Created maintask directory: {main_task_dir}")

        backdoor_dir = os.path.join(results_dir, "backdoor")
        if not os.path.exists(backdoor_dir):
            os.makedirs(backdoor_dir)
            logger.info(f"Created backdoor directory: {backdoor_dir}")

        return results_dir
