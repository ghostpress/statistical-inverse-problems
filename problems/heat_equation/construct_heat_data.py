import numpy as np
import torch
from torch.utils.data import Dataset
from typing import List

###############################################
# Example 1: 1D Heat Equation with no forcing #
###############################################

class HeatNoForcingDataset(Dataset):
    def __init__(self, theta_star=0.5, T=1.0, L=np.pi, N_t=100, N_x=100, sigma=1.0, test=False):
        """Function to initialize the dataset for the heat equation.

        Args:
            theta_star (float, optional): True value for the heat conductivity parameter. Defaults to 0.5.
            T (float, optional): Time boundary value. Defaults to 1.0.
            L (float, optional): Space boundary value. Defaults to np.pi.
            N_t (int, optional): Number of time points. Defaults to 100.
            N_x (int, optional): Number of space points. Defaults to 100.
            sigma (float, optional): Standard deviation of Gaussian noise. Defaults to None.
            test (bool, optional): A flag to determine whether the y should be the exact solution for testing. Defaults to False.
        """

        self.N_t = N_t
        self.N_x = N_x

        # Construct the 1D axes along time and space
        tvec = np.linspace(start=0, stop=T, num=N_t)
        xvec = np.linspace(start=0, stop=L, num=N_x)

        # Construct a 2D meshgrid with a total of N_t * N_x points (default 100*100=10000)
        T_mesh, X_mesh = np.meshgrid(tvec, xvec, indexing="ij")

        # Store the 2D grid meshes for quick plotting later
        self.T_mesh = T_mesh
        self.X_mesh = X_mesh

        # Compute solution on the full 2D grid
        u_star_grid = self.compute_solution(T_mesh, X_mesh, theta_star)

        # Flatten to 1D vectors of length (N_t * N_x)
        t_flat = T_mesh.ravel()
        x_flat = X_mesh.ravel()
        u_star_flat = u_star_grid.ravel()

        # Construct the noisy y values
        #self.u_star = self.compute_solution(tvec, xvec, theta_star)
        u_noisy_flat = self.add_noise(u_star_flat, sigma)

        # Construct the full dataset
        self.data = np.stack([t_flat, x_flat], axis=1).astype(np.float32)

        if not test:
            self.y = u_noisy_flat.astype(np.float32)
        else:
            self.y = u_star_flat.astype(np.float32)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx: int):
        sample = self.data[idx]
        y = self.y[idx]
        return sample, y

    def compute_solution(self, t: float, x: List[float], theta: float):
        u = np.sin(x) * np.exp(-theta * t)
        return u

    def add_noise(self, u: List[float], sigma: float):        
        sd = np.std(u)
        u_noisy = u + (sd * np.random.normal(loc=0, scale=sigma, size=u.shape))
        return u_noisy

    def compute_stats(self):
        data_mean = np.mean(self.data, axis=0)
        data_std = np.std(self.data, axis=0)
        return data_mean, data_std

    def get_data(self):
        return torch.from_numpy(self.data)

    def get_y(self):
        return torch.from_numpy(self.y)

    def get_meshes(self):
        return self.T_mesh, self.X_mesh

    def get_dims(self):
        return self.N_t, self.N_x

