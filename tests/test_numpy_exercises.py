import numpy as np
import pytest

from numpy_exercises import (
    flip_horizontal,
    grayscale,
    normalize_scores,
    simulate_dice,
    sum_of_squares,
)


# --- sum_of_squares -------------------------------------------------------

def test_sum_of_squares_integers():
    assert sum_of_squares(np.array([1, 2, 3])) == 14


def test_sum_of_squares_floats():
    assert sum_of_squares(np.array([0.5, 1.5])) == pytest.approx(2.5)


def test_sum_of_squares_empty_and_negatives():
    assert sum_of_squares(np.array([])) == 0
    assert sum_of_squares(np.array([-2, 2])) == 8


def test_sum_of_squares_2d():
    assert sum_of_squares(np.array([[1, 2], [3, 4]])) == 30


# --- normalize_scores -----------------------------------------------------

def test_normalize_scores_simple():
    matrix = np.array([[1.0, 2.0], [3.0, 4.0]])
    expected = np.array([[-1.0, -1.0], [1.0, 1.0]])
    np.testing.assert_allclose(normalize_scores(matrix), expected)


def test_normalize_scores_columns_have_zero_mean():
    rng = np.random.default_rng(0)
    matrix = rng.normal(loc=50.0, scale=10.0, size=(20, 3))
    result = normalize_scores(matrix)
    np.testing.assert_allclose(result.mean(axis=0), np.zeros(3), atol=1e-9)
    np.testing.assert_allclose(result.std(axis=0), np.ones(3), atol=1e-9)


def test_normalize_scores_zero_std_column_becomes_zeros():
    matrix = np.array([[5.0, 1.0], [5.0, 3.0]])
    result = normalize_scores(matrix)
    np.testing.assert_allclose(result[:, 0], np.zeros(2))
    np.testing.assert_allclose(result[:, 1], np.array([-1.0, 1.0]))


def test_normalize_scores_shape_preserved():
    matrix = np.arange(12, dtype=float).reshape(4, 3)
    assert normalize_scores(matrix).shape == (4, 3)


# --- simulate_dice --------------------------------------------------------

def test_simulate_dice_counts_sum_to_rolls():
    counts = simulate_dice(10000, seed=42)
    assert len(counts) == 6
    assert counts.sum() == 10000


def test_simulate_dice_is_reproducible():
    first = simulate_dice(1000, seed=7)
    second = simulate_dice(1000, seed=7)
    np.testing.assert_array_equal(first, second)


def test_simulate_dice_roughly_uniform():
    counts = simulate_dice(60000, seed=42)
    # Each face should be within 10% of the expected 10,000.
    assert np.all(counts > 9000)
    assert np.all(counts < 11000)


def test_simulate_dice_small():
    counts = simulate_dice(6, seed=1)
    assert counts.sum() == 6
    assert np.all(counts >= 0)


# --- flip_horizontal ------------------------------------------------------

def test_flip_horizontal_2d():
    image = np.array([[1, 2, 3], [4, 5, 6]])
    expected = np.array([[3, 2, 1], [6, 5, 4]])
    np.testing.assert_array_equal(flip_horizontal(image), expected)


def test_flip_horizontal_3d_keeps_channels():
    image = np.array([[[1, 2, 3], [4, 5, 6]]])  # shape (1, 2, 3)
    expected = np.array([[[4, 5, 6], [1, 2, 3]]])
    np.testing.assert_array_equal(flip_horizontal(image), expected)


def test_flip_horizontal_twice_restores():
    image = np.arange(12).reshape(3, 4)
    np.testing.assert_array_equal(flip_horizontal(flip_horizontal(image)), image)


# --- grayscale ------------------------------------------------------------

def test_grayscale_single_pixel():
    image = np.array([[[0.0, 10.0, 20.0]]])
    result = grayscale(image)
    assert result.shape == (1, 1)
    assert result[0, 0] == pytest.approx(10.0)


def test_grayscale_known_values():
    image = np.array(
        [[[30.0, 60.0, 90.0], [0.0, 0.0, 0.0]],
         [[255.0, 255.0, 255.0], [10.0, 20.0, 30.0]]]
    )
    expected = np.array([[60.0, 0.0], [255.0, 20.0]])
    np.testing.assert_allclose(grayscale(image), expected)


def test_grayscale_shape():
    image = np.zeros((4, 5, 3))
    assert grayscale(image).shape == (4, 5)
