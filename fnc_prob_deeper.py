import torch
import torch.nn as nn
import torch.nn.functional as F

class NetDeeper(nn.Module):
    def __init__(self):
        super(NetDeeper, self).__init__()
        self.conv1 = nn.Conv2d(3, 8, 3, padding=1)  
        self.pool = nn.MaxPool2d(2, 2)  
        self.conv2 = nn.Conv2d(8, 8, 3, padding=1)  
        self.pool2 = nn.MaxPool2d(2, 2)  
        self.fc1 = nn.Linear(8 * 6 * 6, 16)  
        self.fc2 = nn.Linear(16, 16)
        self.fc3 = nn.Linear(16, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool2(F.relu(self.conv2(x))) 
        x = x.view(-1, 8 * 6 * 6)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x
