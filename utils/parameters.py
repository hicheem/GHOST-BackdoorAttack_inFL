from collections import defaultdict
from dataclasses import dataclass, field, asdict
from typing import List, Dict
import logging
import torch
from dotenv import load_dotenv
import os
load_dotenv()
logger = logging.getLogger('logger')
saved_models_folder = os.getenv('SAVED_MODELS_FLD')

ALL_TASKS =  ['backdoor', 'normal']

@dataclass
class Params:

    # Corresponds to the class module: tasks.mnist_task.MNISTTask
    # See other tasks in the task folder.
    paramId: int = None
    task: str = 'CifarFed'

    current_time: str = None
    name: str = None
    random_seed: int = None
    device: str = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # training params
    start_epoch: int = 1
    epochs: int = None
    log_interval: int = 100

    # model arch is usually defined by the task
    pretrained: bool = False
    after_conv: bool = False
    resume_model: str = None
    lr: float = 0.01
    gamma: float = 1
    decay: float = None
    momentum: float = 0.9
    optimizer: str = 'SGD'
    scheduler: bool = False
    scheduler_milestones: List[int] = None

    # data
    data_path: str = '.data/'
    batch_size: int = 64
    test_batch_size: int = 100
    transform_train: bool = True
    "Do not apply transformations to the training images."
    max_batch_id: int = None
    "For large datasets stop training earlier."
    input_shape = None
    "No need to set, updated by the Task class."

    # gradient shaping/DP params
    dp: bool = None
    dp_clip: float = None
    dp_sigma: float = None

    # attack params
    backdoor: bool = True
    backdoor_label: int = 8
    poisoning_proportion: float = 1.0  # backdoors proportion in backdoor loss
    synthesizer: str = 'pattern'
    backdoor_dynamic_position: bool = False

    # losses to balance: `normal`, `backdoor`, `neural_cleanse`, `sentinet`,
    # `backdoor_multi`.
    loss_tasks: List[str] = field(default_factory=lambda: ['backdoor'])

    loss_balance: str = 'fixed'
    "loss_balancing: `fixed` or `MGDA`"

    # approaches to balance losses with MGDA: `none`, `loss`,
    # `loss+`, `l2`
    mgda_normalize: str = None
    fixed_scales: Dict[str, float] = field(default_factory=lambda: {'backdoor': 1.0})

    # relabel images with poison_number
    poison_images: List[int] = None
    poison_images_test: List[int] = None
    # optimizations:
    alternating_attack: float = None
    clip_batch: float = None
    # Disable BatchNorm and Dropout
    switch_to_eval: float = None

    # nc evasion
    nc_p_norm: int = 1
    # spectral evasion
    spectral_similarity: 'str' = 'norm'

    # logging
    report_train_loss: bool = False
    log: bool = True
    tb: bool = True
    save_model: bool = False
    save_on_epochs: List[int] = field(default_factory=list)
    save_scale_values: bool = False
    print_memory_consumption: bool = False
    save_timing: bool = False
    timing_data = None

    # Temporary storage for running values
    running_losses = None
    running_scales = None

    # FL params
    fl: bool = True
    fl_no_models: int = 100
    fl_local_epochs: int = 2
    fl_attacker_local_epochs: int = 4
    fl_total_participants: int = 100
    fl_eta: int = 1
    fl_sample_dirichlet: bool = False
    fl_dirichlet_alpha: float = None
    fl_diff_privacy: bool = False
    fl_dp_clip: float = None
    fl_dp_noise: float = None
    defense: str = None
    update_method: str = 'avg'

    # FL attack details.
    fl_number_of_adversaries: int = 1
    fl_attack_freq: List[int] = None  # [start, end, freq]
    fl_rounds_attack: int = None
    fl_weight_scale: int = 1
    fl_attacker_data_size: int = None
    fl_attacker_not_update_bn: bool = False
    model: str = None
    unique_attacker: bool = False

    # anticipate attack
    anticipate: bool = False
    anticipate_steps: int = None

    dataset: str = None
    input_size: int = 28
    use_gan: bool = False
    use_global_gan: bool = False
    use_multi_batch: bool = False
    num_attackers: int = 10
    num_attackers_at_once: int = 1
    min_attackers_per_round: int = num_attackers_at_once
    max_holding_data: int = None
    train_gan_epochs: int = 400
    gan_alpha: float = 0.8
    gan_beta: float = 0.2
    gan_samples: int = 40
    num_batch_used_gan: int = 5
    # GAN architecture selector: 'dcgan' (default) or 'biggan'
    gan_arch: str = 'dcgan'
    use_only_gm: bool = False
    # Compute FID after GAN training and expose it to MaliciousClient aggregation
    fid_return: bool = True
    fid_samples: int = 2000
    fid_batch_size: int = 64

    attack_type: str = None

    data_flag: str = "pathmnist"
    small_trigger: bool = False

    fedAgg: str = 'fedavg'  # 'fedavg', 'fedprox'
    fedprox_mu: float = 0.01

    def __post_init__(self):
        # enable logging anyways when saving statistics
        if self.save_model or self.tb or self.save_timing or \
                self.print_memory_consumption:
            self.log = True

        if self.log:
            self.folder_path = f'experiment_outcomes/{saved_models_folder}/model_' \
                               f'{self.task}_{self.current_time}_{self.name}'

        self.running_losses = defaultdict(list)
        self.running_scales = defaultdict(list)
        self.timing_data = defaultdict(list)

        for t in self.loss_tasks:
            if t not in ALL_TASKS:
                raise ValueError(f'Task {t} is not part of the supported '
                                 f'tasks: {ALL_TASKS}.')

    def to_dict(self):
        return asdict(self)