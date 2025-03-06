import torch
import torch.nn as nn
import torch.nn.functional as F


# Defining the CNN architecture
class NetWider(nn.Module):
    def __init__(self):
        super(NetWider, self).__init__()
        
        ### <--- START OF YOUR CODE
        self.conv1 = nn.Conv2d(3, 8, 3, padding=1) # In Channels, Out Channels, Kernels Size,
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(8 * 7 * 7, 16)
        self.fc2 = nn.Linear(16, 10)
        ### END OF YOUR CODE --->
    
    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(x)
        x = x.view(-1, 8 * 8 * 8)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x
