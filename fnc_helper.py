from torchvision import datasets
import torchvision.transforms as transforms
from torch.utils.data.sampler import SubsetRandomSampler
import numpy as np
import torch
import matplotlib.pyplot as plt
import torch.nn as nn
import torch.nn.functional as F

# Defining the CNN architecture
class NetBaseline(nn.Module):
  def __init__(self):
    super(NetBaseline, self).__init__()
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

def createLoaders(batch_size=128, valid_size=0.2):
    
    # Convert data to a normalized torch.FloatTensor
    transform = transforms.Compose([
        # Converting RGB [0,255] to Tensor [0,1]
        transforms.ToTensor(),
        # Normalizes using specified mean and std per channel
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
    
    # Selecting the training and test datasets
    train_data = datasets.CIFAR10('data', train=True,
                                  download=True, transform=transform)
    test_data = datasets.CIFAR10('data', train=False,
                                 download=True, transform=transform)
    
    # Getting training indices that will be used for validation
    num_train = len(train_data)
    idx = list(range(num_train))
    np.random.shuffle(idx)
    split = int(np.floor(valid_size * num_train))
    train_idx, valid_idx = idx[split:], idx[:split]
    
    # Defining samplers for obtaining training and validation batches
    train_sampler = SubsetRandomSampler(train_idx)
    valid_sampler = SubsetRandomSampler(valid_idx)
    
    # Preparing data loader
    train_loader = torch.utils.data.DataLoader(train_data, batch_size=batch_size,
        sampler=train_sampler)
    valid_loader = torch.utils.data.DataLoader(train_data, batch_size=batch_size,
        sampler=valid_sampler)
    test_loader = torch.utils.data.DataLoader(test_data, batch_size=batch_size)
    
    # Specify the image classes
    classes = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']

    print('Done creating loaders')
    return classes, train_loader, valid_loader, test_loader


def trainNet(model, criterion, optimizer, n_epochs, train_loader, valid_loader, flag_cuda):
    
    # Unpacking the number of epochs to train the model
    epochs_list = [*range(1,n_epochs+1)]
    
    # List to store loss to visualize
    train_losslist = []
    valid_losslist = []
    valid_loss_min = np.Inf # track change in validation loss
    
    for epoch in epochs_list:
      # Keeping track of training and validation loss
      train_loss = 0.0
      valid_loss = 0.0
    
      ######################
      # Training the model #
      ######################
      model.train()
      train_ct = 0
      for data, target in train_loader:
          # Moving tensors to GPU if CUDA is available
          if flag_cuda:
              data, target = data.cuda(), target.cuda()
          # Clearing the gradients of all optimized variables
          optimizer.zero_grad()
          # Forward pass: Computing predicted outputs by passing inputs to the model
          output = model(data)
          # Calculating the batch loss
          loss = criterion(output, target)
          # Backward pass: compute gradient of the loss with respect to model parameters
          loss.backward()
          # Perform a single optimization step (parameter update)
          optimizer.step()
          # Update training loss
          train_loss += loss.item()*data.size(0)
          train_ct += data.size(0)
    
      ########################
      # Validating the model #
      ########################
      model.eval()
      valid_ct = 0
      for data, target in valid_loader:
          # Moving tensors to GPU if CUDA is available
          if flag_cuda:
              data, target = data.cuda(), target.cuda()
          output = model(data)
          loss = criterion(output, target)
          valid_loss += loss.item()*data.size(0)
          valid_ct += data.size(0)
    
      # Calculating average losses
      train_loss = train_loss/train_ct
      valid_loss = valid_loss/valid_ct
      train_losslist.append(train_loss)
      valid_losslist.append(valid_loss)
    
      # Printing training/validation statistics
      print('Epoch: {} \tTraining Loss: {:.6f} \tValidation Loss: {:.6f}'.format(
          epoch, train_loss, valid_loss))
    
      # Saving model if validation loss has decreased
      if valid_loss <= valid_loss_min:
          print('Validation loss decreased ({:.6f} --> {:.6f}).  Saving model ...'.format(
              valid_loss_min,valid_loss))
          torch.save(model.state_dict(), 'model_cifar.pt')
          valid_loss_min = valid_loss
          
    # Plotting the learning curves
    print('\n')
    plt.plot(epochs_list, train_losslist, epochs_list, valid_losslist)
    plt.xlabel("Epoch")
    plt.ylabel("Cost")
    plt.legend(['Training','Validation'])
    plt.title("Performance of Model")
    plt.show()

    # Loading the best model
    model.load_state_dict(torch.load('model_cifar.pt'))

    return epochs_list, train_losslist, valid_losslist


def assessNet(model, criterion, classes, test_loader, flag_cuda):
    
    # Tracking test loss and accuracy
    test_loss = 0.0
    class_correct = list(0. for i in range(len(classes)))
    class_total = list(0. for i in range(len(classes)))
    
    # Setting model to evaluate
    model.eval()
    
    # Iterating over batches of test data
    for data, target in test_loader:
      # Obtaining predictions and loss
      if flag_cuda:
          data, target = data.cuda(), target.cuda()
      output = model(data)
      loss = criterion(output, target)
      test_loss += loss.item()*data.size(0)
    
      # Converting output probabilities to predicted class
      _, pred = torch.max(output, 1)
      # Comparing predictions to true label
      correct_tensor = pred.eq(target.data.view_as(pred))
      correct = np.squeeze(correct_tensor.numpy()) if not flag_cuda else np.squeeze(correct_tensor.cpu().numpy())
      # Calculating test accuracy for each object class
      for i in range(len(target.data)):
          label = target.data[i]
          class_correct[label] += correct[i].item()
          class_total[label] += 1
    
    # Computing the average test loss
    test_loss = test_loss/len(test_loader.dataset)
    print('Test Loss: {:.6f}\n'.format(test_loss))
    
    # Computing the class accuracies
    for i in range(10):
      if class_total[i] > 0:
          print('Test Accuracy of %10s: %2d%% (%2d/%2d)' % (
              classes[i], 100 * class_correct[i] / class_total[i],
              np.sum(class_correct[i]), np.sum(class_total[i])))
      else:
          print('Test Accuracy of %10s: N/A (no training examples)' % (classes[i]))
    
    # Computing the overall accuracy
    print('\nTest Accuracy (Overall): %2d%% (%2d/%2d)' % (
      100. * np.sum(class_correct) / np.sum(class_total),
      np.sum(class_correct), np.sum(class_total)))
    
    return