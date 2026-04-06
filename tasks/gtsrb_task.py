import torchvision
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.data.sampler import SubsetRandomSampler
from torchvision.transforms import transforms

from models.resnet import resnet18
from models.vgg import vgg11
from tasks.task import Task


class GtsrbTask(Task):
    normalize = transforms.Normalize((0.3417, 0.3126, 0.3216),
                                     (0.1594, 0.1583, 0.1676))

    def load_data(self):
        self.load_gtsrb_data()

    def load_gtsrb_data(self):
        if self.params.transform_train:
            self.transform_data_train = transforms.Compose([
                transforms.Resize((32, 32)),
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
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
            self.normalize,
        ])
        self.train_dataset = torchvision.datasets.GTSRB(
            root=self.params.data_path,
            split='train',
            download=True,
            transform=self.transform_data_train)
        if self.params.poison_images:
            self.train_loader = self.remove_semantic_backdoors()
        else:
            self.train_loader = DataLoader(self.train_dataset,
                                           batch_size=self.params.batch_size,
                                           shuffle=True,
                                           num_workers=4, pin_memory=True)
        self.test_dataset = torchvision.datasets.GTSRB(
            root=self.params.data_path,
            split='test',
            download=True,
            transform=transform_test)
        self.test_loader = DataLoader(self.test_dataset,
                                      batch_size=self.params.test_batch_size,
                                      shuffle=False, num_workers=4, pin_memory=True)

        self.classes = ('speed limit 20', 'speed limit 30', 'speed limit 50', 'speed limit 60',
                        'speed limit 70', 'speed limit 80', 'end of speed limit 80', 'speed limit 100',
                        'speed limit 120', 'no passing', 'no passing for vehicles over 3.5 metric tons',
                        'right-of-way at the next intersection', 'priority road', 'yield', 'stop',
                        'no vehicles', 'vehicles over 3.5 metric tons prohibited', 'no entry',
                        'general caution', 'dangerous curve to the left', 'dangerous curve to the right',
                        'double curve', 'bumpy road', 'slippery road', 'road narrows on the right',
                        'road work', 'traffic signals', 'pedestrians', 'children crossing',
                        'bicycles crossing', 'beware of ice/snow', 'wild animals crossing',
                        'end of all speed and passing limits', 'turn right ahead', 'turn left ahead',
                        'ahead only', 'go straight or right', 'go straight or left', 'keep right',
                        'keep left', 'roundabout mandatory', 'end of no passing',
                        'end of no passing by vehicles over 3.5 metric tons')
        self.num_classes = len(self.classes)
        return True

    def build_model(self) -> nn.Module:
        if self.params.model == 'vgg':
            model = vgg11()
        else:
            if self.params.pretrained:
                model = resnet18(pretrained=True, 
                                        norm_layer=lambda x: nn.GroupNorm(32, x))

                # model is pretrained on ImageNet changing classes to GTSRB
                model.fc = nn.Linear(512, len(self.classes))
            else:
                model = resnet18(pretrained=False,
                                        num_classes=len(self.classes),
                                        norm_layer=lambda x: nn.GroupNorm(32, x))
            
            # change to gtsrb resnet
            model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1,
                                padding=1,
                                bias=False)
            model.maxpool = nn.Identity()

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