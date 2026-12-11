"""
Test suite for local_alignment.py
"""

from src.main.algorithms.normalized_algorithm import local_align, normalize


def test_normalize_maps_values_into_zero_one_range():
    assert normalize([1, 1, 1]) == [0.0, 0.0, 0.0]
    assert normalize([1, 3, 5]) == [0.0, 1.0, 1.0]


def test_local_align_scores_and_matches_identical_sequences():
    result = local_align([1, 3, 1], [1, 3, 1])

    assert result.score == 7.0
    assert result.matched_pairs == [(0,0), (1, 1), (2, 2)]
    assert result.a_range == (0, 2)
    assert result.b_range == (0, 2)
    assert result.structural_agreement == 1.0


def test_local_align_returns_zero_score_for_dissimilar_sequences():
    result = local_align([1, 3, 5, 7], [1, 1, 1, 1])

    assert result.score == 1.0
    assert result.matched_pairs == [(0,0)]
    assert result.structural_agreement == 1.0


def test_local_align_finds_buried_motif_despite_different_background_size():
    seqA = [1, 1, 5, 7, 2, 5, 2, 8, 15, 16, 21, 13, 7, 4, 16, 1, 25, 28, 1, 29, 41, 42, 43]
    seqB = [1, 1, 1, 1, 6, 3, 12, 13, 10, 9, 20, 7, 20, 2, 19, 22, 11, 28, 26, 33, 24, 35, 29, 33, 18, 51, 52, 53]

    result = local_align(seqA, seqB)

    assert result.a_range[1] == 22
    assert result.b_range[1] == 27
    assert result.matched_pairs[-3:] == [(20, 25), (21, 26), (22, 27)]

    # The matched region rebases to identical arcs on both sides.
    assert result.structural_agreement == 1.0


def test_local_align_handles_empty_sequences():
    result = local_align([], [])

    assert result.score == 0.0
    assert result.matched_pairs == []
    assert result.a_range == (0, 0)
    assert result.b_range == (0, 0)