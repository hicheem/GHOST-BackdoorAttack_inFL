# config.py
from datetime import datetime
import random

# Pre-defined parameter overrides per attack type.
# These take precedence over whatever is supplied in the CSV.
ATTACK_DEFAULTS = {
    'ghost':               {'use_gan': True,  'anticipate': True},
    'ghost_dualGAN':       {'use_gan': True},
    'ghost_GM_GAN':        {'use_gan': True,  'use_only_gm': True},
    'ghost_GM_GAN_wancpt': {'use_gan': True,  'use_only_gm': True, 'anticipate': True},
    'think_two':           {'anticipate': True},
    'pisba':               {'use_gan': True},
    'badsfl':              {'use_gan': True},
}


class Config:
    def __init__(self, pre_params):

        tasks = {
            'mnist':    'MnistFed',
            'medmnist': 'MedMnistFed',
            'cifar10':  'CifarFed',
            'gtsrb':    'GtsrbFed',
        }
        input_sizes  = {'mnist': 28, 'medmnist': 28, 'cifar10': 32, 'gtsrb': 32}
        backdoor_labels = {'mnist': 8, 'cifar10': 8, 'gtsrb': 14}

        self.attack_type = pre_params['attack_type']

        # Dataset setup
        medmnist_datasets = {'pathmnist', 'octmnist', 'bloodmnist', 'organamnist'}
        self.paramId = int(pre_params['paramId'])
        self.dataset = pre_params['dataset']
        if self.dataset in medmnist_datasets:
            self.data_flag = self.dataset
            self.dataset = 'medmnist'
        else:
            self.data_flag = None

        self.task = tasks[self.dataset]
        self.synthesizer = self.get_synthesizer()
        self.gamma = 1 if self.dataset == 'medmnist' else 0.998

        # Training hyperparameters
        self.batch_size = 64
        self.test_batch_size = 100
        self.lr = 0.01
        self.momentum = 0.9
        self.decay = 0.0005 if self.task in ('MnistFed', 'MedMnistFed') else 0.001
        self.epochs = int(pre_params['epochs'])
        self.optimizer = 'SGD'
        self.after_conv = str(pre_params['after_conv']).lower() == 'true'

        self.poisoning_proportion = float(pre_params['poisoning_proportion'])
        self.backdoor_label = self.getBackdoorLabel_for_medmnist() if self.dataset == 'medmnist' else backdoor_labels[self.dataset]

        # Federated learning settings
        self.fl_no_models = int(pre_params['fl_no_models'])
        self.fl_local_epochs = 2
        self.fl_attacker_local_epochs = 4
        self.fl_total_participants = 100
        self.fl_eta = 1.0
        self.fl_sample_dirichlet = str(pre_params['fl_sample_dirichlet']).lower() == 'true'
        self.fl_dirichlet_alpha = float(pre_params['fl_dirichlet_alpha'])
        self.fl_dp_clip = float(pre_params['fl_dp_clip']) or None
        self.fl_weight_scale = float(pre_params['fl_weight_scale'])

        self.input_size = input_sizes[self.dataset]
        self.current_time = datetime.now().strftime('%b.%d_%H.%M.%S')
        self.name = pre_params['experiment_name']
        self.random_seed = int(pre_params['seed'])
        random.seed(self.random_seed)

        self.defense = pre_params['defense'] if pre_params['defense'] not in ('nb', 'nodef') else None

        if pre_params['defense'] == 'nodef' and self.fl_dp_clip is not None:
            raise ValueError("No Defense 'nodef' cannot be used with norm bounding.")

        # Attack flags — defaults here, overridden by ATTACK_DEFAULTS in _apply_attack_defaults()
        self.anticipate = False
        self.anticipate_steps = 9
        self.use_gan = False
        self.use_only_gm = False
        self.use_global_gan = False

        # GAN / attacker settings
        self.use_multi_batch = False
        self.num_attackers = int(pre_params['num_attackers'])
        self.num_attackers_at_once = 1
        self.min_attackers_per_round = 1
        self.max_holding_data = None
        self.train_gan_epochs = 400
        self.gan_alpha = 0.8
        self.gan_beta = 0.2
        self.gan_samples = 40
        self.num_batch_used_gan = self._get_num_batch_used_gan()

        self.fl_attack_freq = list(map(int, pre_params['fl_rounds_attack'].split('-')))
        self.fl_rounds_attack = sorted(
            random.sample(range(self.fl_attack_freq[0], self.fl_attack_freq[1]), self.fl_attack_freq[2])
        )
        self.unique_attacker = str(pre_params.get('unique_attacker', 'False')).lower() == 'true'
        self.small_trigger = (
            (self.dataset == 'medmnist' and self.data_flag in ('bloodmnist',))
            or self.dataset == 'gtsrb'
        )
        self.fedAgg = pre_params.get('fedAgg') or 'fedavg'

        self._apply_attack_defaults()

    def _apply_attack_defaults(self):
        """Override params with attack-type pre-defined values and recalculate derived attrs."""
        defaults = ATTACK_DEFAULTS.get(self.attack_type, {})
        for key, value in defaults.items():
            setattr(self, key, value)
        if defaults:
            # Recalculate attributes that depend on the overridden values
            self.use_multi_batch = self.use_gan
            self.gan_alpha = float(0.8) if not self.use_only_gm else float(0.9)
            self.gan_beta = float(0.2) if not self.use_only_gm else float(0.1)
            self.num_batch_used_gan = self._get_num_batch_used_gan()

    def _medmnist_backdoor_label(self):
        return {'pathmnist': 2, 'bloodmnist': 3, 'organamnist': 8, 'octmnist': 2}[self.data_flag]

    def _get_num_batch_used_gan(self):
        if self.attack_type in ('pisba', 'badsfl'):
            return 5
        return {'mnist': 10, 'medmnist': 10,
                'cifar10': 5 if self.anticipate else 6,
                'gtsrb':   5 if self.anticipate else 6}.get(self.dataset, 5)

    def get_synthesizer(self):
        return 'DBA' if self.attack_type == 'dba' else 'Pattern'
