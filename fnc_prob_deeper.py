import torch
import torch.nn as nn
import torch.nn.functional as F


# Defining the CNN architecture
class NetDeeper(nn.Module):
    ### <--- START OF YOUR CODE
    def __init__(self):
        super(NetDeeper, self).__init__()
        super(NetDeeper, self).__init__()
        self.conv1 = nn.Conv2d(3, 4, 3) # In Channels, Out Channels, Kernels Size,
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(4 * 7 * 7, 16)
        self.fc2 = nn.Linear(16, 10)
    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(x)
        x = x.view(-1, 4 * 7 * 7)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x
    ### END OF YOUR CODE --->
