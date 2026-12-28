import pathlib
import torch
import matplotlib.pyplot as plt
import numpy as np

def plot_training_loss(losses: torch.Tensor, Niter: int, destination: str, model_name: str) -> None:
    """Function to plot training losses over a given number of epochs. Saves the plot in .png format to a file in a
    given destination folder.

    Args:
        losses (torch.Tensor): The training loss, either as a torch.Tensor or a numpy.ndarray.
        Niter (int): The total number of epochs during which training occured. 
        destination (str): The desination of the saved image.
        model_name (str): The name of the model trained, for tracking in the filename.
    """
    # Convert pyTorch tensors to numpy arrays if necessary
    if isinstance(losses, torch.Tensor):
        losses = losses.detach().cpu().numpy()

    # Plot
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, Niter + 1), losses) 
    plt.xlabel("epoch")
    plt.ylabel("Average loss (MSE)")
    plt.title("Training loss by epoch")
    plt.grid(True)

    # Save the plot
    loc = f"{destination}/{model_name}"
    pathlib.Path(loc).mkdir(parents=True, exist_ok=True)
    fname = f"{loc}/trainingLoss_epochs={Niter}.png" 
    plt.savefig(fname)


def plot_parameter_gradients(gradients: dict, Niter: int, destination: str, model_name: str) -> None:
    """Function to plot the norm of parameter gradients over the course of training. Saves the plots in .png format to a file in a
    given destination folder.

    Args:
        gradients (dict): A dictionary of the training history of the gradient norms for each parameter.
        Niter (int): The total number of epochs during which training occured. 
        destination (str): The desination of the saved image.
        model_name (str): The name of the model trained, for tracking in the filename.
    """
    # Convert pyTorch tensors to numpy arrays if necessary
    if isinstance(gradients, torch.Tensor):
        gradients = gradients.detach().cpu().numpy()

    for param, grads in gradients.items():
        plt.figure(figsize=(10, 5))
        plt.plot(range(1, Niter + 1), grads) 
        plt.xlabel("epoch")
        plt.ylabel("Average norm")
        plt.title(f"Norm of gradients for parameter {param} over training")
        plt.grid(True)

        # Save the plot
        loc = f"{destination}/{model_name}"
        pathlib.Path(loc).mkdir(parents=True, exist_ok=True)
        fname = f"{loc}/gradient_norm_{param}_epochs={Niter}.png"
        plt.savefig(fname)


def plot_predictions_and_soln_heatmap(test_data: torch.utils.data.Dataset, pred: torch.Tensor, destination: str, model_name: str) -> None:
    """Function to plot a colormesh of the ground truth, prediction, and absolute error for a test dataset. Saves the plot in .png format to a file in a
    given destination folder.

    Args:
        test_data (torch.utils.data.Dataset): The dataset object containing the test data. 
        pred (torch.Tensor): The predictions made by the trained model, using the test data.
        destination (str): The desination of the saved image.
        model_name (str): The name of the model trained, for tracking in the filename.
    """

    N_t, N_x = test_data.get_dims()
    t_mesh, x_mesh = test_data.get_meshes()

    # Reshape the target and prediction into a 2D mesh
    target_2d = test_data.get_y().reshape(N_t, N_x)
    pred_2d = pred.reshape(N_t, N_x)
    
    # Compute the absolute error between the target and the prediction
    err = torch.abs(target_2d - pred_2d)

    fig, axes = plt.subplots(1, 3, figsize=(15,4), sharey=True)

    # Ground truth
    m1 = axes[0].pcolormesh(t_mesh, x_mesh, target_2d, shading="auto", cmap="viridis")
    axes[0].set_title("Ground truth")
    axes[0].set_xlabel("t")
    axes[0].set_ylabel("x")
    fig.colorbar(m1, ax=axes[0])

    # Prediction
    m2 = axes[1].pcolormesh(t_mesh, x_mesh, pred_2d, shading="auto", cmap="viridis", vmin=target_2d.min(), vmax=target_2d.max())
    axes[1].set_title("Prediction")
    axes[1].set_xlabel("t")
    fig.colorbar(m2, ax=axes[1])

    # Absolute error
    m3 = axes[2].pcolormesh(t_mesh, x_mesh, err, shading="auto", cmap="inferno")
    axes[2].set_title("Absolute error")
    axes[2].set_xlabel("t")
    fig.colorbar(m3, ax=axes[2])

    plt.tight_layout()

    # Save the plot
    loc = f"{destination}/{model_name}"
    pathlib.Path(loc).mkdir(parents=True, exist_ok=True)
    fname = f"{loc}/test_error.png"
    plt.savefig(fname)


