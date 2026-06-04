import numpy as np

def sigmoid(x):
    """
    Vectorized sigmoid function.
    
    Parameters
    ----------
    x : scalar, list, or np.ndarray
        Input values.
    
    Returns
    -------
    np.ndarray
        Sigmoid of x, with floating-point dtype.
    """
    x = np.asarray(x, dtype=float)
    return 1 / (1 + np.exp(-x))