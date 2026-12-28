import torch
from torch.utils.data import DataLoader
from torch.utils.data import random_split
import matplotlib.pyplot as plt

import utils
import training.training as training
import training.loss_functions as losses
from problems.heat_equation import construct_heat_data
from models import neuralNetwork  

#############################
# 0. Set problem parameters #
#############################

torch.manual_seed(1026)
N = 10240
Niter = 1000
batch_size = 512

################
# 1. Load data #
################

training_data = construct_heat_data.HeatNoForcingDataset(N=N)
train_dataloader = DataLoader(training_data, batch_size=batch_size, shuffle=True)
data_stats = train_dataloader.dataset.compute_stats()

# Display some training examples and statistics from the dataloader
item = next(iter(train_dataloader))
print(f"Shape of X: {item[0].shape} {item[0].dtype}")
print(f"Shape of y: {item[1].shape} {item[1].dtype}")
print(f"Example row in X: {item[0][8]}")
print(f"Mean and std of X: {torch.from_numpy(data_stats[0]), torch.from_numpy(data_stats[1])}")

######################
# 2. Construct model #
######################

device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
print(f"Using {device} device")
model = neuralNetwork.NeuralNetwork(1, [50,50,50,50,50])

##################
# 3. Train model #
##################

loss = losses._mean_squared_error  # if using pytorch function: torch.nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters())
training_outcomes = training.train(optimizer, model, loss, train_dataloader, device, "testNN", Niter)  # now outputs a dictionary and the trained model

#################
# 4. Test model #
#################

test_loss = torch.nn.L1Loss()
test_data = construct_heat_data.HeatNoForcingDataset(N=1000)
test_dataloader = DataLoader(test_data, batch_size=batch_size)
test_stats = test_dataloader.dataset.compute_stats()
test_outcomes = training.test(test_dataloader, model, test_loss, device)

###################
# 5. Plot results #
###################

utils.plot_training_loss(training_outcomes[0]["epoch_losses"], Niter, "./results", "testNN")
utils.plot_parameter_gradients(training_outcomes[0]["parameter_gradients"], Niter, "./results", "testNN")
#utils.plot_predictions(test_data.get_data(), test_data.get_y(), test_outcomes[0], '', 'testNN')

########################
# 6. Compute gradients #
########################

X = train_dataloader.dataset.get_data().requires_grad_(True)
trained_model = training_outcomes[1]
u_hat = trained_model(X, torch.from_numpy(data_stats[0]), torch.from_numpy(data_stats[1]))[0]
#print(u_hat.shape)  # [N, 1]
# Note: torch.autograd.grad() returns a tuple of gradients for each item in inputs
# In this case, a tuple of length 1 (but can compute gradients wrt several inputs at once - could be useful for batching gradient calculations)
gradients = torch.autograd.grad(outputs=u_hat, inputs=X, grad_outputs=torch.ones_like(u_hat), create_graph=True)  

#print(len(gradients))  # 1
#print(gradients[0].shape)  # [N, 2]

u_t = gradients[0][:,1]
#print(u_t.shape)  # should be [N, 1]

# TODOs:
# 1. check loss spikes - data periodicity? print the current and last 3 pred, target and t,x for each spike
# 2. figure out coordinate gradients for constructing pde library terms (applies both to DeepMoD and PDE-READ)
# 3. write DeepMoD loss function combining all terms
# 4. fix utils.plot_predictions()
# 5. modularize code: for different problems, need to construct data -> fit a model -> extract gradients library -> conduct sparse regression on library terms

# Later:
# - train DeepMoD workflow on scc for 10000 epochs
# - tune hyperparameters in loss function
