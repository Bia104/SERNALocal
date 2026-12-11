"""
Test suite for distance_algorithms.py.
"""

import io

from contextlib import redirect_stdout

from src.main.algorithms.distance_algorithms import (
    serna_edit_distance,
    serna_local_similarity,
    serna_global_similarity,
    print_alignment,
    initialize_matrix,
)


def test_serna_edit_distance_single_deletion():
    # s2 is s1 with the middle element removed -> distance 1, one gap in s2.
    result = serna_edit_distance([1, 2, 3], [1, 3])

    assert result.distance == 1
    assert result.alignment == [(1, 1), (2, '-'), (3, 3)]


def test_serna_local_similarity_finds_matching_subsequence():
    # A perfect 3-element match sits inside noise on both sides.
    result = serna_local_similarity([9, 9, 1, 2, 3, 9, 9], [1, 2, 3])

    assert result.distance == 3
    assert result.alignment == [(1, 1), (2, 2), (3, 3)]


def test_serna_global_similarity_identical_sequences():
    result = serna_global_similarity([1, 2, 3], [1, 2, 3])

    assert result.distance == 3
    assert result.alignment == [(1, 1), (2, 2), (3, 3)]


def test_print_alignment_prints_distance_and_both_sequences():
    result = serna_edit_distance([1, 2, 3], [1, 3])

    buf = io.StringIO()
    with redirect_stdout(buf):
        print_alignment(result)

    lines = buf.getvalue().splitlines()
    assert lines[0] == "distance: 1"
    assert lines[1] == "1 2 3 "
    assert lines[2] == "1 - 3 "


def test_initialize_matrix_seeds_first_row_and_column():
    M = initialize_matrix(3, 4, 2)

    assert M[0] == [0, 2, 4, 6]
    assert [row[0] for row in M] == [0, 2, 4]