from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import torch, torch.nn as nn
import snntorch as snn
from snntorch import surrogate
from snntorch import utils
import torch.nn.functional as F
import snntorch.functional as SF
import matplotlib.pyplot as plt

# hyperparameters and data loaders
batch_size = 128
data_path = '/tmp/data/mnist'
dtype = torch.float
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
transform = transforms.Compose([
    transforms.Resize((28, 28)), # Ensure images are 28x28
    transforms.Grayscale(),   # Ensure images are grayscale -> single channel
    transforms.ToTensor(),    # Convert images to PyTorch tensors
    transforms.Normalize((0,), (1,)) # Normalize to [0, 1] 
])

# Create the train and test datasets
mnist_train = datasets.MNIST(data_path, train=True, download=True, transform=transform)
mnist_test = datasets.MNIST(data_path, train=False, download=True, transform=transform)

# Create the data loaders
train_loader = DataLoader(mnist_train, batch_size=batch_size, shuffle=True, drop_last=True)
test_loader = DataLoader(mnist_test, batch_size=batch_size, shuffle=True, drop_last=True)

# neuron and simulation parameters
spike_grad = surrogate.fast_sigmoid(slope=25)
beta = 0.5
num_steps = 25

# Define the network
class Net(nn.Module):
    def __init__(self):
        super().__init__()

        # Initialize layers
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5)
        self.dense1 = nn.Linear(in_features=16*5*5, out_features=120)
        self.dense2 = nn.Linear(in_features=120, out_features=84)
        self.dense3 = nn.Linear(in_features=84, out_features=10)
        self.lif1 = snn.Leaky(beta=beta, spike_grad=spike_grad)
        self.lif2 = snn.Leaky(beta=beta, spike_grad=spike_grad)
        self.lif3 = snn.Leaky(beta=beta, spike_grad=spike_grad)
        self.lif4 = snn.Leaky(beta=beta, spike_grad=spike_grad)
        self.lif5 = snn.Leaky(beta=beta, spike_grad=spike_grad)

    def forward(self, x):
        # Initialize hidden states - membrane potentials that are dependent on previous membrane potential at the last time step
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()
        mem3 = self.lif3.init_leaky()
        mem4 = self.lif4.init_leaky()
        mem5 = self.lif5.init_leaky()

        # Conv layer 1
        # [1, 28, 28] -> [6, 28, 28] -> [6, 14, 14]
        cur1 = F.max_pool2d(self.conv1(x), 2)
        spk1, mem1 = self.lif1(cur1, mem1) # applies LIF neuron function

        # Conv layer 2
        # [6, 14, 14] -> [16, 10, 10] -> [16, 5, 5]
        cur2 = F.max_pool2d(self.conv2(spk1), 2)
        spk2, mem2 = self.lif2(cur2, mem2) # applies LIF neuron function

        # Dense Layer 1 -> after flattening
        # [16, 5, 5] -> [120]
        cur3 = self.dense1(spk2.view(batch_size, -1))
        spk3, mem3 = self.lif3(cur3, mem3) # applies LIF neuron function

        # Dense layer 2
        # [120] -> [84]
        cur4 = self.dense2(spk3)
        spk4, mem4 = self.lif4(cur4, mem4) # applies LIF neuron function

        # Dense layer 3
        # [84] -> [10], which is the number of classes
        cur5 = self.dense3(spk4)
        spk5, mem5 = self.lif5(cur5, mem5) # applies LIF neuron function
        
        return spk5, mem5

# Define Network
# class Net(nn.Module):
#     def __init__(self):
#         super().__init__()

#         # Initialize layers
#         self.conv1 = nn.Conv2d(1, 12, 5)
#         self.lif1 = snn.Leaky(beta=beta, spike_grad=spike_grad)
#         self.conv2 = nn.Conv2d(12, 64, 5)
#         self.lif2 = snn.Leaky(beta=beta, spike_grad=spike_grad)
#         self.fc1 = nn.Linear(64*4*4, 10)
#         self.lif3 = snn.Leaky(beta=beta, spike_grad=spike_grad)

#     def forward(self, x):

#         # Initialize hidden states and outputs at t=0
#         mem1 = self.lif1.init_leaky()
#         mem2 = self.lif2.init_leaky()
#         mem3 = self.lif3.init_leaky()

#         cur1 = F.max_pool2d(self.conv1(x), 2)
#         spk1, mem1 = self.lif1(cur1, mem1)

#         cur2 = F.max_pool2d(self.conv2(spk1), 2)
#         spk2, mem2 = self.lif2(cur2, mem2)

#         cur3 = self.fc1(spk2.view(batch_size, -1))
#         spk3, mem3 = self.lif3(cur3, mem3)

#         return spk3, mem3

def forward_pass(net, num_steps, data):
    mem_rec = []
    spk_rec = []
    utils.reset(net)

    for step in range(num_steps):
        # Forward pass
        # spk_out: spike output at current time step -> shape [batch_size, num_classes]
        # mem_out: membrane potential at current time step -> shape [batch_size, num_classes]
        spk_out, mem_out = net.forward(data)
        spk_rec.append(spk_out)
        mem_rec.append(mem_out)
    
    # Stack list to create tensors of shape [batch_size, num_steps, num_classes] for spk_rec and mem_rec
    return torch.stack(spk_rec), torch.stack(mem_rec)

loss_fn = SF.ce_rate_loss() # cross-entropy rate loss -> computes loss over time and is able to move backwards through a graph that indicates how it reached its current value to update weights

def batch_accuracy(train_loader, net, num_steps):
    with torch.no_grad(): # no gradient calculation -> saves memory and computations for the current block/weights
        # Initialize counters for total and accurate counts
        total = 0
        acc = 0
        net.eval() # set network to evaluation mode -> affects layers like dropout and batchnorm

        train_loader = iter(train_loader) # create iterator from dataloader
        for data, targets in train_loader: # iterate through batches
            data = data.to(device)
            targets = targets.to(device)
            spk_rec, mem_rec = forward_pass(net, num_steps, data) # get spike and membrane potential recordings over time

            # compute accuracy over time and sum it -> sums spikes over time by 1) integrating spikes over time for each output neuron (removes time step dimension), 2) predict the class with the most spikes through argmax (removes num_classes dimension), 3) compare to true labels (single dimenion comparison)
            # multiplying by the batch size to get the total number of correct predictions
            acc += SF.accuracy_rate(spk_rec, targets) * spk_rec.size(1) 
            total += spk_rec.size(1) # total values in the batch

    return acc / total # return batch accuracy as a fraction

# Initialize network and optimizer
net = Net().to(device)
optimizer = torch.optim.Adam(net.parameters(), lr=1e-2, betas=(0.9, 0.999))

# Define number of epoches and history containers
num_epochs = 10
loss_hist = []
test_acc_hist = []
counter = 0

# Outer training loop
for epoch in range(num_epochs):

    # Training loop
    for data, targets in iter(train_loader): # iterate through batches
        # send data and targets to device
        data = data.to(device)
        targets = targets.to(device)

        # forward pass
        net.train() # set network to training mode -> affects layers like dropout and batchnorm
        spk_rec, mem_rec = forward_pass(net, num_steps, data) # get spike and membrane potential recordings over time through one forward pass

        # initialize loss and sum over time
        loss_val = loss_fn(spk_rec, targets) # compute loss over time using spk_rec and targets

        # backward pass
        optimizer.zero_grad() # zero gradients before backward pass to prevent accumulation from previous iterations and batches
        loss_val.backward() # compute gradients through backpropagation
        optimizer.step() # update weights based on gradients

        # store loss history for future plotting
        loss_hist.append(loss_val.item())

        # Test set
        if counter % 50 == 0:
            with torch.no_grad():
                net.eval() # set network to evaluation mode -> affects layers like dropout and batchnorm
                test_acc = batch_accuracy(test_loader, net, num_steps) # compute test set accuracy
                print(f"Epoch {epoch} Iteration {counter}, Test Acc: {test_acc * 100:.2f}%\n")
                test_acc_hist.append(test_acc) # store test accuracy history for future plotting
        
        counter += 1

# Plot test set accuracy
fig = plt.figure(facecolor="w")
plt.plot(test_acc_hist)
plt.title("Test Set Accuracy")
plt.xlabel("Iteration")
plt.ylabel("Accuracy")
plt.savefig("test_accuracy.png")

# Plot loss history
fig = plt.figure(facecolor="w")
plt.plot(loss_hist)
plt.title("Loss History")
plt.xlabel("Iteration")
plt.ylabel("Loss")
plt.savefig("loss_history.png")

