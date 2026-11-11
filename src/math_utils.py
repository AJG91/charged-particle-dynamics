from numpy.typing import ArrayLike
import torch as tc
import numpy as np

def compute_errors(
    exact: ArrayLike, 
    predicted: ArrayLike, 
) -> ArrayLike:
    """
    Computes the errors between exact and predicted.

    Parameters
    ----------
    exact : array
        Exact answer.
    predicted : array
        Predicted answer.

    Returns
    -------
    abs_error : array
        Absolute error.
    rel_error : array
        Relative error.
    """
    abs_error = abs(predicted - exact)
    rel_error = 2 * abs(predicted - exact) / (abs(predicted) + abs(exact))
    residual = exact - predicted
    
    return abs_error, rel_error, residual

def find_maximum(x, y):
    first_deriv = tc.diff(y) / tc.diff(x)

    is_positive = first_deriv > 0
    peak_mask = is_positive[:-1] & ~is_positive[1:]

    max_indices = tc.nonzero(peak_mask).flatten() + 1
    return x[max_indices], y[max_indices]

def find_minimum(x, y):
    first_deriv = tc.diff(y) / tc.diff(x)

    is_negative = first_deriv < 0
    trough_mask = is_negative[:-1] & ~is_negative[1:]

    min_indices = tc.nonzero(trough_mask).flatten() + 1
    return x[min_indices], y[min_indices]

def fit_log(x, y):
    p, b = np.polyfit(np.log10(x), np.log10(y), 1)
    x_fit = np.logspace(np.log10(x).min(), np.log10(x).max(), 100)
    y_fit = 10**b * x_fit**p
    return p, np.vstack((x_fit, y_fit))