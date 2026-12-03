"""Week 7: NumPy exercises.

Fill in each function body. Do not change the function names or signatures.
Run the self-checks with:  python -m pytest
"""

import numpy as np


def sum_of_squares(arr):
    """Return the sum of the squares of all elements in ``arr``.

    Must be vectorized (no explicit Python loop).

    Example: sum_of_squares([1, 2, 3]) == 14
    """
    raise NotImplementedError("TODO: implement sum_of_squares")


def normalize_scores(matrix):
    """Return z-scores for a 2D matrix, computed per column.

    For each column: subtract the column mean and divide by the column
    standard deviation (population std, ddof=0). If a column's std is 0,
    that column of the result is all zeros.

    The result has the same shape as the input.
    """
    raise NotImplementedError("TODO: implement normalize_scores")


def simulate_dice(n_rolls=10000, seed=42):
    """Simulate rolling a fair six-sided die ``n_rolls`` times.

    Use ``np.random.default_rng(seed)`` so results are reproducible.
    Return an array of 6 counts: how many times each face (1-6) came up.
    The counts sum to ``n_rolls``.
    """
    raise NotImplementedError("TODO: implement simulate_dice")


def flip_horizontal(image):
    """Return ``image`` mirrored left-to-right.

    Works for a 2D (grayscale) or 3D (colour) array: reverse the order
    of the columns (axis 1), leaving rows and channels untouched.
    """
    raise NotImplementedError("TODO: implement flip_horizontal")


def grayscale(image):
    """Convert a colour image array of shape (H, W, 3) to shape (H, W).

    Each output pixel is the mean of the pixel's three channels.
    """
    raise NotImplementedError("TODO: implement grayscale")
