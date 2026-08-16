"""
Test suite for windowed_algorithms.py.
"""

import pytest

from src.main.algorithms.windowed_algorithms import fixed_window_transform, mobile_window_transform


# A 10-element structural sequence with some variation
MOLECULE = [1, 3, 1, 1, 5, 1, 1, 1, 3, 1]
TEST = [1, 3]


def test_fixed_window_transform_raises_for_single_element_test():
    # A single-element `test` sequence is explicitly disallowed.
    with pytest.raises(ValueError):
        fixed_window_transform(MOLECULE, [1], padding=1)


def test_fixed_window_transform_windows_and_scores_similarity():
    # window = min(len(test), len(molecule)) + padding = min(2, 10) + 2 = 4
    results = fixed_window_transform(MOLECULE, TEST, padding=2)

    windows = [r["molecule"] for r in results]
    similarities = [r["similarity"] for r in results]

    assert windows == [[1, 3, 1, 1], [1, 1, 1, 1], [1, 1]]
    assert similarities == [1.0, 0.5, 0.5]
    assert all(r["test"] == TEST for r in results)


def test_mobile_window_transform_raises_for_non_positive_jump():
    # `jump` must be strictly positive, so a zero (or negative) jump errors.
    with pytest.raises(ValueError):
        mobile_window_transform(MOLECULE, TEST, jump=0)


def test_mobile_window_transform_overlaps_windows_by_jump():
    # window = min(len(test), len(molecule)) = 2, advanced by jump=3 each step
    results = mobile_window_transform(MOLECULE, TEST, jump=3)

    windows = [r["molecule"] for r in results]
    similarities = [r["similarity"] for r in results]

    assert windows == [[1, 3], [1, 2], [1, 1], [1]]
    assert similarities == [1.0, 0.5, 0.5, 1.0]