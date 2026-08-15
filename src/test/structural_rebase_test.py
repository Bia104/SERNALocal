"""
Test suite for structural_rebase.py.
"""

import pytest

from src.main.serna_porting.structural_rebase import simulate, rebase_arbitrary, rebase


SEQ = [1, 3, 1, 1, 5]


def test_simulate_returns_open_close_positions_for_each_arc():
    # Single base arc: opens at point 1, closes at point 2.
    assert simulate([1]) == [(1, 2)]

    # Larger example.
    assert simulate(SEQ) == [(3, 4), (6, 7), (2, 8), (1, 9), (5, 10)]


def test_simulate_raises_for_invalid_values():
    # values[0] must always be 1.
    with pytest.raises(ValueError):
        simulate([2])

    # values[i] (i >= 1) must fall within [1, 2*i + 1].
    with pytest.raises(ValueError):
        simulate([1, 5])


def test_rebase_arbitrary_matches_contiguous_and_supports_non_contiguous_subsets():
    # A contiguous subset via rebase_arbitrary matches plain rebase().
    assert rebase_arbitrary(SEQ, [0, 1]) == [1, 3]

    # A non-contiguous subset (arcs 0, 2, 4).
    assert rebase_arbitrary(SEQ, [0, 2, 4]) == [1, 1, 4]


def test_rebase_extracts_contiguous_range_and_encodes():
    assert rebase(SEQ, 2) == [1, 1, 3]        # index 2 to the end
    assert rebase(SEQ, 1, 3) == [1, 1, 1]     # indexes 1..3 inclusive
    assert rebase(SEQ, 0, 1) == [1, 3]
    assert rebase(SEQ, 3, 4) == [1, 2]


def test_rebase_raises_for_invalid_range():
    with pytest.raises(ValueError):
        rebase(SEQ, 2, 1)  # start > end