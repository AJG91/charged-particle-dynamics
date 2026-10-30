from numpy.typing import ArrayLike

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
    
    return abs_error, rel_error