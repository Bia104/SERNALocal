"""
Local (Smith-Waterman style) alignment of two structural sequences.

  1. Each value is NORMALIZED to its proportional position within its
     own gap-space as a number in [0, 1].

  2. Once a candidate is found for a local alignment, the actual matched
     arc-index pairs are extracted from the traceback and independently
     re-checked with `rebase_arbitrary()` to report how many of the matched
     arcs are truly structurally identical after rebasing.

ALGORITHM
---------
Standard Smith-Waterman recurrence over indices i in seqA, j in seqB:

    H[i][j] = max(0,
                    H[i-1][j-1] + score(i-1, j-1),   # match

                    H[i-1][j]   - gap_penalty,         # delete from A

                    H[i][j-1]   - gap_penalty)          # delete from B

Track the highest-scoring cell, traceback from there until a 0 is hit.
Diagonal moves during traceback are the matched arc-index pairs.
"""

from typing import NamedTuple

from src.main.serna_porting.structural_rebase import rebase_arbitrary


class NormalizedLocalAlignment(NamedTuple):
    score: float
    a_range: tuple[int, int]           # (start, end) inclusive, 0-based
    b_range: tuple[int, int]
    matched_pairs: list[tuple[int, int]]   # (i, j) index pairs matched via diagonal moves
    rebased_a: list[int]               # matched arcs rebased
    rebased_b: list[int]
    structural_agreement: float        # fraction of matched rebased pairs


def normalize(values: list[int]) -> list[float]:
    """values[i] lives in [1, 2i+1] and is mapped to [0, 1] as (v-1)/(2i)."""

    norm = []
    for i, v in enumerate(values):
        span = max(1, 2 * i)
        norm.append((v - 1) / span)
    return norm


def local_align(
    seqA: list[int],
    seqB: list[int],
    match_score: float = 3.0,
    mismatch_penalty: float = 2.0,
    gap_penalty: float = 1.5,
    diff_threshold: float = 0.1
) -> NormalizedLocalAlignment:
    """
    Finds the best-scoring local alignment between two structural
    sequences, using normalized gap-position similarity as the per-cell
    score, then rigorously re-checking the matched region with
    `rebase_arbitrary()`.
    """

    n, m = len(seqA), len(seqB)
    normA, normB = normalize(seqA), normalize(seqB)

    def score(a, b):
        if a == 0 or b == 0:
            return 1.0

        diff = abs(normA[a] - normB[b])
        if diff <= diff_threshold:
            return match_score * (1 - diff / diff_threshold)

        return -mismatch_penalty

    H = [[0.0] * (m + 1) for _ in range(n + 1)]
    # pointer: 0 = stop, 1 = diagonal, 2 = up (A), 3 = left (B)
    ptr = [[0] * (m + 1) for _ in range(n + 1)]

    best_score, best_i, best_j = 0.0, 0, 0

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            diag = H[i - 1][j - 1] + score(i - 1, j - 1)
            up = H[i - 1][j] - gap_penalty
            left = H[i][j - 1] - gap_penalty
            best = max(0.0, diag, up, left)
            H[i][j] = best

            if best == 0.0:
                ptr[i][j] = 0
            elif best == diag:
                ptr[i][j] = 1
            elif best == up:
                ptr[i][j] = 2
            else:
                ptr[i][j] = 3

            if best > best_score:
                best_score, best_i, best_j = best, i, j

    # Traceback from the highest-scoring cell back to a 0
    i, j = best_i, best_j
    matched_pairs: list[tuple[int, int]] = []

    while i > 0 and j > 0 and ptr[i][j] != 0:
        if ptr[i][j] == 1:
            matched_pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif ptr[i][j] == 2:
            i -= 1
        else:
            j -= 1

    # Reverse to get ascending order
    matched_pairs.reverse()

    if matched_pairs:
        idx_a = [p[0] for p in matched_pairs]
        idx_b = [p[1] for p in matched_pairs]

        rebased_a = rebase_arbitrary(seqA, idx_a)
        rebased_b = rebase_arbitrary(seqB, idx_b)

        agree = sum(1 for x, y in zip(rebased_a, rebased_b) if x == y)
        structural_agreement = agree / len(matched_pairs)

        a_range = (min(idx_a), max(idx_a))
        b_range = (min(idx_b), max(idx_b))

    else:
        rebased_a, rebased_b, structural_agreement = [], [], 0.0
        a_range = (best_i, best_i)
        b_range = (best_j, best_j)

    return NormalizedLocalAlignment(
        score=best_score,
        a_range=a_range,
        b_range=b_range,
        matched_pairs=matched_pairs,
        rebased_a=rebased_a,
        rebased_b=rebased_b,
        structural_agreement=structural_agreement
    )