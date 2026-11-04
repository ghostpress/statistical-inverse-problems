import torch

def _mean_squared_error(predictions, targets):

    squared_residuals = torch.pow(torch.abs(targets - predictions), 2)
    mse = torch.mean(squared_residuals)
    return mse


def _pde_fit(library, coefficients, pde_term):

    squared_residuals = torch.pow(torch.abs(library * coefficients - pde_term), 2)
    reg_e = torch.mean(squared_residuals)
    return reg_e


def _lasso_regularization(coefficients, lamb):

    return lamb * torch.sum(torch.abs(coefficients))

