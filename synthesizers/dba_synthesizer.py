import random

import torch
from torchvision.transforms import transforms, functional

from synthesizers.synthesizer import Synthesizer
from tasks.task import Task
import copy

transform_to_image = transforms.ToPILImage()
transform_to_tensor = transforms.ToTensor()


class DBASynthesizer(Synthesizer):
    # pattern_tensor: torch.Tensor = torch.tensor([
    #     [1., 0., 1.],
    #     [-10., 1., -10.],
    #     [-10., -10., 0.],
    #     [-10., 1., -10.],
    #     [1., 0., 1.]
    # ])
    "Just some random 2D pattern."

    x_top = 3
    "X coordinate to put the backdoor into."
    y_top = 23
    "Y coordinate to put the backdoor into."

    mask_value = -10
    "A tensor coordinate with this value won't be applied to the image."

    resize_scale = (5, 10)
    "If the pattern is dynamically placed, resize the pattern."

    mask: torch.Tensor = None
    "A mask used to combine backdoor pattern with the original image."

    pattern: torch.Tensor = None
    "A tensor of the `input.shape` filled with `mask_value` except backdoor."

    def __init__(self, task: Task):
        super().__init__(task)

        if self.small_trigger and self.params.attack_type not in ['dba']:
            self.pattern_tensor = torch.tensor([
                [1., 0.],
                [-10., 1.],
            ])
        else:
            if self.params.dataset in ['cifar10', 'cifar100']:
                self.pattern_coords = {
                    0: [(0,0), (0,1), (0,2), (0,3), (0,4), (0,5)],
                    1: [(0,9), (0,10), (0,11), (0,12), (0,13), (0,14)],
                    2: [(4,0), (4,1), (4,2), (4,3), (4,4), (4,5)],
                    3: [(4,9), (4,10), (4,11), (4,12), (4,13), (4,14)],
                }
            elif self.params.dataset in ['mnist', 'gtsrb']:
                self.pattern_coords = {
                    0: [(0, 0), (0, 1), (0, 2), (0, 3)],
                    1: [(0, 7), (0, 8), (0, 9), (0, 10)],
                    2: [(4, 0), (4, 1), (4, 2), (4, 3)],
                    3: [(4, 7), (4, 8), (4, 9), (4, 10)],
                }
    
    def make_pattern_from_coords(self, trigger_ids):
        """
        trigger_ids: list of trigger indices, e.g. [0] or [0,1,2,3]
        """
        full_image = torch.zeros(self.params.input_shape)
        full_image.fill_(self.mask_value)

        for tid in trigger_ids:
            for (x, y) in self.pattern_coords[tid]:
                full_image[:, x, y] = 1.0  # or any trigger value you want

        self.mask = (full_image != self.mask_value).float().to(self.params.device)
        self.pattern = self.task.normalize(full_image).to(self.params.device)


    def make_pattern(self, pattern_tensor, x_top, y_top):
        full_image = torch.zeros(self.params.input_shape)
        full_image.fill_(self.mask_value)

        x_bot = x_top + pattern_tensor.shape[0]
        y_bot = y_top + pattern_tensor.shape[1]

        if x_bot >= self.params.input_shape[1] or \
                y_bot >= self.params.input_shape[2]:
            raise ValueError(f'Position of backdoor outside image limits:'
                             f'image: {self.params.input_shape}, but backdoor'
                             f'ends at ({x_bot}, {y_bot})')

        full_image[:, x_top:x_bot, y_top:y_bot] = pattern_tensor

        self.mask = 1 * (full_image != self.mask_value).to(self.params.device)
        self.pattern = self.task.normalize(full_image).to(self.params.device)

    def synthesize_inputs(self, batch, attack_portion=None, trigger_index=-1):
        if trigger_index == -1:
            trigger_ids = list(self.pattern_coords.keys())
        else:
            trigger_ids = [trigger_index]
        
        self.make_pattern_from_coords(trigger_ids)
        pattern, mask = self.pattern, self.mask

        batch.inputs[:attack_portion] = (1 - mask) * \
                                    batch.inputs[:attack_portion] + \
                                    mask * pattern

        return

    def synthesize_labels(self, batch, attack_portion=None):
        batch.labels[:attack_portion].fill_(self.params.backdoor_label)

        return

    def get_pattern(self):
        if self.params.backdoor_dynamic_position:
            resize = random.randint(self.resize_scale[0], self.resize_scale[1])
            pattern = self.pattern_tensor
            if random.random() > 0.5:
                pattern = functional.hflip(pattern)
            image = transform_to_image(pattern)
            pattern = transform_to_tensor(
                functional.resize(image,
                    resize, interpolation=0)).squeeze()

            x = random.randint(0, self.params.input_shape[1] \
                               - pattern.shape[0] - 1)
            y = random.randint(0, self.params.input_shape[2] \
                               - pattern.shape[1] - 1)
            self.make_pattern(pattern, x, y)

        return self.pattern, self.mask
