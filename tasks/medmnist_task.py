import torchvision
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.data.sampler import SubsetRandomSampler
from torchvision.transforms import transforms

from models.resnet import resnet18
from models.vgg import vgg11
from tasks.task import Task
from models.medmnist_simple import Net as MedMnistNet
from models.simple import Net as SimpleNet

import medmnist
from medmnist import INFO, Evaluator


class MedMnistTask(Task):
    # def __init__(self):
    #     super().__init__(self.params)
    #     if self.params.data_flag in ['pathmnist', 'bloodmnist']:
    #         self.normalize = transforms.Normalize(mean=[0.5, 0.5, 0.5],
    #                                         std=[0.5, 0.5, 0.5])
    #     elif self.params.data_flag in ['octmnist', 'organamnist']:
    #         self.normalize = transforms.Normalize((0.1307,), (0.3081,))

    def load_data(self):
        self.load_mnist_data()

    def load_mnist_data(self):
        if self.params.data_flag in ['pathmnist', 'bloodmnist']:
            self.normalize = transforms.Normalize(mean=[0.5, 0.5, 0.5],
                                            std=[0.5, 0.5, 0.5])
        elif self.params.data_flag in ['octmnist', 'organamnist']:
            self.normalize = transforms.Normalize((0.1307,), (0.3081,))

        if self.params.transform_train:
            self.transform_data_train = transforms.Compose([
                transforms.ToTensor(),
                self.normalize,
            ])
        else:
            self.transform_data_train = transforms.Compose([
                transforms.ToTensor(),
                self.normalize,
            ])
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            self.normalize,
        ])
        data_flag = self.params.data_flag
        download = True

        info = INFO[data_flag]
        task = info['task']
        n_channels = info['n_channels']
        n_classes = info['label']
        DataClass = getattr(medmnist, info['python_class'])
        self.train_dataset = DataClass(split='train', transform=self.transform_data_train, download=download)
        if self.params.poison_images:
            self.train_loader = self.remove_semantic_backdoors()
        else:
            self.train_loader = DataLoader(self.train_dataset,
                                           batch_size=self.params.batch_size,
                                           shuffle=True,
                                           num_workers=4, pin_memory=True)
        if data_flag in ['octmnist', 'organamnist']:
            split = 'val'
        else:
            split = 'test'
        self.test_dataset = DataClass(split=split, transform=transform_test, download=download)
        self.test_loader = DataLoader(self.test_dataset,
                                      batch_size=self.params.test_batch_size,
                                      shuffle=False, num_workers=4, pin_memory=True)

        self.classes = n_classes
        self.num_classes = len(self.classes)
        return True

   
    def build_model(self) -> nn.Module:
        if self.params.model == 'vgg':
            model = vgg11()
        else:
            if self.params.data_flag in ['pathmnist', 'bloodmnist']:
                Net = MedMnistNet
            elif self.params.data_flag in ['octmnist', 'organamnist']:
                Net = SimpleNet
            if self.params.pretrained:
                model = Net(num_classes=self.num_classes)
            else:
                model = Net(num_classes=self.num_classes)

        return model
    def remove_semantic_backdoors(self):
        """
        Semantic backdoors still occur with unmodified labels in the training
        set. This method removes them, so the only occurrence of the semantic
        backdoor will be in the
        :return: None
        """

        all_images = set(range(len(self.train_dataset)))
        unpoisoned_images = list(all_images.difference(set(
            self.params.poison_images)))

        self.train_loader = DataLoader(self.train_dataset,
                                       batch_size=self.params.batch_size,
                                       sampler=SubsetRandomSampler(
                                           unpoisoned_images))