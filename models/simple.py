import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.normalization import GroupNorm



class Net(nn.Module):
    def __init__(self, num_classes=10):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3)
        # self.conv1_disc = nn.Conv2d(11, 32, kernel_size=3)
        self.bn1 = torch.nn.GroupNorm(32,32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3)
        self.bn2 = torch.nn.GroupNorm(32,64)
        # self.conv2_drop = nn.Dropout2d(p=0.25)
        # self.fc1 = nn.Linear(9216, 128)  ### 9216
        self.fc1 = nn.Linear(36864, 128)  ### 9216
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        # print(x.size())
        # x = x.view(-1, 36864)
        # print(x.size())
        x = x.view(x.size(0), -1)
        # x = x.view(-1, 9216)
        x = F.relu(self.fc1(x))
        # x = F.dropout(x, p=0.5)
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
    
    def forward_with_gates(self, x, gates):
        """
        Forward pass with multiplicative gates applied after ReLU on conv layers.
        gates = {'conv1': tensor[32], 'conv2': tensor[64]}
        """
        # Conv1 + GN + ReLU
        x = F.relu(self.bn1(self.conv1(x)))        # [B, 32, H, W]
        x = x * gates['conv1'].view(1, -1, 1, 1)  # Apply gate

        # Conv2 + GN + ReLU
        x = F.relu(self.bn2(self.conv2(x)))        # [B, 64, H, W]
        x = x * gates['conv2'].view(1, -1, 1, 1)  # Apply gate

        # Flatten + FC
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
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

class Net2(nn.Module):
    def __init__(self):
        super(Net2, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3)
        self.conv1_disc = nn.Conv2d(11, 32, kernel_size=3)
        self.bn1 = torch.nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3)
        self.bn2 = torch.nn.BatchNorm2d(64)
        self.conv2_drop = nn.Dropout2d(p=0.25)
        # self.fc1 = nn.Linear(9216, 128)  ### 9216
        self.fc1 = nn.Linear(36864, 128)  ### 9216
        self.fc2 = nn.Linear(128, 10)
        self.fc_real_fake = nn.Linear(128, 1)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        # print(x.size())
        # x = x.view(-1, 36864)
        # print(x.size())
        x = x.view(x.size(0), -1)
        # x = x.view(-1, 9216)
        x = F.relu(self.fc1(x))
        # x = F.dropout(x, p=0.5)
        x = self.fc2(x)
        return x

    def forward_disc(self, x):
        x = F.relu(self.bn1(self.conv1_disc(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        # print(x.size())
        # x = x.view(-1, 36864)
        # print(x.size())
        x = x.view(x.size(0), -1)
        # x = x.view(-1, 9216)
        x = F.relu(self.fc1(x))
        # x = F.dropout(x, p=0.5)
        # class_out = self.fc2(x)
        gan_out = nn.Sigmoid()(self.fc_real_fake(x))
        return gan_out.squeeze(1)
    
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
    
class MNet(nn.Module):
    def __init__(self):
        super(MNet, self).__init__()
        # First convolutional layer
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.gn1 = nn.GroupNorm(4, 32)  # 4 groups for 32 channels
        
        # Second convolutional layer
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.gn2 = nn.GroupNorm(8, 64)  # 8 groups for 64 channels
        
        # Third convolutional layer
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.gn3 = nn.GroupNorm(16, 128)  # 16 groups for 128 channels
        
        # Fully connected layers
        self.fc1 = nn.Linear(128 * 3 * 3, 256)
        self.gn4 = nn.GroupNorm(16, 256)  # 16 groups for 256 features
        self.fc2 = nn.Linear(256, 10)
        
    def forward(self, x):
        x = F.relu(self.gn1(self.conv1(x)))
        x = F.max_pool2d(x, 2)
        
        x = F.relu(self.gn2(self.conv2(x)))
        x = F.max_pool2d(x, 2)
        
        x = F.relu(self.gn3(self.conv3(x)))
        x = F.max_pool2d(x, 2)
        
        x = x.view(x.size(0), -1)  # Flatten the tensor
        
        x = F.relu(self.gn4(self.fc1(x)))
        x = self.fc2(x)
        
        return x

class Net_Backbone(nn.Module):
    def __init__(self, num_classes=10):
        super(Net_Backbone, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3)
        self.conv1_disc = nn.Conv2d(11, 32, kernel_size=3)
        self.bn1 = torch.nn.GroupNorm(32,32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3)
        self.bn2 = torch.nn.GroupNorm(32,64)
        self.conv2_drop = nn.Dropout2d(p=0.25)
        # self.fc1 = nn.Linear(9216, 128)  ### 9216
        self.fc1 = nn.Linear(36864, 128)  ### 9216
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        # print(x.size())
        # x = x.view(-1, 36864)
        # print(x.size())
        x = x.view(x.size(0), -1)
        # x = x.view(-1, 9216)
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