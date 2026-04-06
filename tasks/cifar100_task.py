import torchvision
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.data.sampler import SubsetRandomSampler
from torchvision.transforms import transforms

from models.resnet import resnet18
from models.vgg import vgg11
from tasks.task import Task


class Cifar100Task(Task):
    normalize = transforms.Normalize((0.5071, 0.4867, 0.4408),
                                     (0.2675, 0.2565, 0.2761))

    def load_data(self):
        self.load_cifar_data()

    def load_cifar_data(self):
        if self.params.transform_train:
            self.transform_data_train = transforms.Compose([
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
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
        self.train_dataset = torchvision.datasets.CIFAR100(
            root=self.params.data_path,
            train=True,
            download=True,
            transform=self.transform_data_train)
        if self.params.poison_images:
            self.train_loader = self.remove_semantic_backdoors()
        else:
            self.train_loader = DataLoader(self.train_dataset,
                                           batch_size=self.params.batch_size,
                                           shuffle=True,
                                           num_workers=4, pin_memory=True)
        self.test_dataset = torchvision.datasets.CIFAR100(
            root=self.params.data_path,
            train=False,
            download=True,
            transform=transform_test)
        self.test_loader = DataLoader(self.test_dataset,
                                      batch_size=self.params.test_batch_size,
                                      shuffle=False, num_workers=4, pin_memory=True)

        self.classes = tuple(f'class_{i}' for i in range(100))
        self.num_classes = len(self.classes)
        return True

    def build_model(self) -> nn.Module:
        if self.params.model == 'vgg':
            model = vgg11()
        else:
            if self.params.pretrained:
                model = resnet18(pretrained=True, 
                                        norm_layer=lambda x: nn.GroupNorm(32, x))

                # model is pretrained on ImageNet changing classes to CIFAR
                model.fc = nn.Linear(512, len(self.classes))
            else:
                model = resnet18(pretrained=False,
                                        num_classes=len(self.classes),
                                        norm_layer=lambda x: nn.GroupNorm(32, x))
            
            # change to cifar10 resnet
            model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1,
                                padding=1,
                                bias=False)
            model.maxpool = nn.Identity()
            # model = self.create_deit_small_cifar100()

        return model
    
    # def create_deit_small_cifar100(self, num_classes=100):
    #     import timm
    #     model = timm.create_model(
    #         "deit_small_patch16_224",
    #         pretrained=False,
    #         img_size=32,
    #         patch_size=4,       # <-- key line
    #         num_classes=100
    #     )
    #     return model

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
