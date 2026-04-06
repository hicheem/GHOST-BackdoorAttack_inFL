import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.normalization import GroupNorm



class Net(nn.Module):
    def __init__(self, num_classes=10):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3)  # Changed from 1 to 3 channels
        self.conv1_disc = nn.Conv2d(11, 32, kernel_size=3)
        self.bn1 = torch.nn.GroupNorm(32, 32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3)
        self.bn2 = torch.nn.GroupNorm(32, 64)
        self.conv2_drop = nn.Dropout2d(p=0.25)
        
        # Adjust fully connected layer input size
        self.fc1 = nn.Linear(36864, 128)  # Keep same if image size remains 28x28
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x
    
    def forward_wf(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        intermediate_features = x
        x = x.view(x.size(0), -1)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.fc2(x)

        return x, intermediate_features
    
    def copy_params(self, state_dict, coefficient_transfer=100):

        own_state = self.state_dict()

        for name, param in state_dict.items():
            if name in own_state:
                shape = param.shape
                #
                random_tensor = (torch.cuda.FloatTensor(shape).random_(0, 100) <= coefficient_transfer).type(
                    torch.cuda.FloatTensor)
                negative_tensor = (random_tensor*-1)+1
                # own_state[name].copy_(param)
                own_state[name].copy_(param.clone())
    

class NetBackbone(nn.Module):
    def __init__(self, num_classes=10):
        super(NetBackbone, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3)  # Changed from 1 to 3 channels
        self.conv1_disc = nn.Conv2d(11, 32, kernel_size=3)
        self.bn1 = torch.nn.GroupNorm(32, 32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3)
        self.bn2 = torch.nn.GroupNorm(32, 64)
        self.conv2_drop = nn.Dropout2d(p=0.25)
        
        # Adjust fully connected layer input size
        self.fc1 = nn.Linear(36864, 128)  # Keep same if image size remains 28x28
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.normalize(x, p=2, dim=1)
        return x
    
    def copy_params(self, state_dict, coefficient_transfer=100):

        own_state = self.state_dict()

        for name, param in state_dict.items():
            if name in own_state:
                shape = param.shape
                #
                random_tensor = (torch.cuda.FloatTensor(shape).random_(0, 100) <= coefficient_transfer).type(
                    torch.cuda.FloatTensor)
                negative_tensor = (random_tensor*-1)+1
                # own_state[name].copy_(param)
                own_state[name].copy_(param.clone())