"""
Windowed local-similarity scoring for a molecule against a test sequence.

Slides a window across `molecule` and, at each position, scores that
window's local similarity against `test`, returning one result dict per
window.

Three windowing strategies are provided:

- fixed_window_transform: fixed-size, non-overlapping windows sized off
  `test`'s length (+ padding).
- mobile_window_transform: windows the same size as `test`, advanced by an
  arbitrary `jump` each step (so windows can overlap or skip ahead).
- The NumPy implementation rebases many windows at once and computes
  batched local scores.
"""

import random
import numpy as np

from collections import Counter
from numpy.typing import NDArray

from src.analysis.validation_lib import gen_arcs_index_space, to_seq
from src.main.algorithms.distance_algorithms import serna_local_similarity
from src.main.serna_porting.structural_rebase import rebase, simulate


N_CORP: int = 2500
WindowResult = dict[str, list[int] | float | str]


### FIXED WINDOW
def fixed_window_transform(molecule: list[int], test: list[int], padding: int) -> list[WindowResult]:
    """
    Slide a fixed-size, non-overlapping window across `molecule` and score
    each window's local similarity against `test`.

    Window size is derived from the test sequence's length plus `padding`,
    and consecutive windows advance by exactly one window-width each step
    (optional parameter `jump` defaults to 0).

    Raises:
        ValueError: if `test` length is 1.
        ValueError: if `padding` isn't positive.
    """

    if len(test) == 1:
        raise ValueError(f"Test sequence must have more than one element, got {len(test)}")

    if padding < 0:
        raise ValueError(f"Padding must be positive, got {padding}")

    window: int = min(len(test), len(molecule)) + padding
    return compute(window, molecule, test)


### MOBILE WINDOW
def mobile_window_transform(molecule: list[int], test: list[int], jump: int) -> list[WindowResult]:
    """
    Slide a window the same size as `test` across `molecule`, advancing by
    `jump` positions each step instead of by a full window-width. This lets
    windows overlap (small jump) or skip ahead (large jump), unlike the
    fixed, non-overlapping windows.

    Raises:
        ValueError: if `jump` isn't positive.
    """

    if jump <= 0:
        raise ValueError(f"Jump must be positive, got {jump}")

    window: int = min(len(test), len(molecule))
    return compute(window, molecule, test, jump)


### SUPPORTING METHODS

def compute(window: int, mol: list[int], seq: list[int], jump: int = 0) -> list[WindowResult]:
    """
    Walk a window of size `window` across `mol` and for each position
    (0-indexed, inclusive range [start, end-1]) rebase that slice and score its
    local similarity against `seq` in a [0,1] range.

    Advances `start` by `jump` each step if given, otherwise by a full
    `window`. The last window is clamped to end exactly at len(mol),
    so it may be shorter than `window` if the molecule length
    isn't an exact multiple of the step size.
    """

    res: list[dict[str, list[int] | int]] = []
    start: int = 0
    end: int = min(start + window, len(mol))
    stop: bool = False

    while not stop:
        if end == len(mol):
            stop = True

        # Rebase the [start, end-1] slice of the molecule as its own window sequence
        new_mol: list[int] = rebase(mol, start, end - 1)

        res.append({
            "molecule": new_mol,
            "test": seq,
            "similarity": serna_local_similarity(new_mol, seq).distance /
                                     min(len(new_mol), len(seq))
        })

        start += window if jump == 0 else jump

        if start >= len(mol):
            break

        end = start + window if start + window <= len(mol) else len(mol)

    return res



def score_table(max_v: int, tau: int = 0) -> np.ndarray:
    """Build an integer-value similarity table, with optional tolerance."""

    values: np.ndarray = np.arange(max_v + 1)
    differences: np.ndarray = np.abs(
        values[:, None] - values[None, :]
    ).astype(float)

    return (
        np.where(differences == 0, 1.0, -1.0)
        if tau == 0
        else np.where(
            differences <= tau, 1.0 - differences / (tau + 1.0), -1.0
        )
    )


class MoleculeIndex:
    """Precompute endpoint counts to rebase every window in a batch."""

    def __init__(self, mol: list[int]) -> None:
        positions: list[tuple[int, int]] = simulate(mol)
        n: int = len(mol)
        self.n: int = n

        openings: np.ndarray = np.fromiter(
            (arc[0] for arc in positions), dtype=np.int64, count=n
        )

        closings: np.ndarray = np.fromiter(
            (arc[1] for arc in positions), dtype=np.int64, count=n
        )

        # Matrix [a, i] counts endpoints of arc a left of opening i
        smaller: np.ndarray = (
            (openings[:, None] < openings[None, :]).astype(np.int32)
            + (closings[:, None] < openings[None, :]).astype(np.int32)
        )

        cumulative: np.ndarray = np.cumsum(
            smaller, axis=0, dtype=np.int32
        )

        self.A: np.ndarray = np.zeros(n, dtype=np.int32)

        if n > 1:
            self.A[1:] = cumulative[np.arange(n - 1), np.arange(1, n)]

        self.cum_prev: np.ndarray = np.zeros_like(cumulative)
        self.cum_prev[1:] = cumulative[:-1]


    def windows(self, L: int) -> np.ndarray:
        """Return an array of all rebased length-L windows."""

        n_windows: int = self.n - L + 1
        starts: np.ndarray = np.arange(n_windows)[:, None]
        indices: np.ndarray = starts + np.arange(L)[None, :]

        windows: np.ndarray = (
            1 + self.A[indices] - self.cum_prev[starts, indices]
        )

        windows[:, 0] = 1

        return windows


def window_scores(V: np.ndarray, P: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Return raw Smith-Waterman-style local scores of every window."""

    n_windows, length = V.shape
    pattern_length: int = len(P)
    indices: np.ndarray = np.arange(1, pattern_length + 1)
    previous: np.ndarray = np.zeros((n_windows, pattern_length + 1))
    best: np.ndarray = np.zeros(n_windows)

    for a in range(length):
        pair_scores: np.ndarray = S[V[:, a][:, None], P[None, :]]
        candidates: np.ndarray = np.maximum(
            np.maximum(
                previous[:, :-1] + pair_scores,
                previous[:, 1:] - 1.0,
            ), 0.0
        )

        current: np.ndarray = np.zeros_like(previous)
        current[:, 1:] = (
            np.maximum.accumulate(candidates + indices, axis=1) - indices
        )

        best = np.maximum(best, current[:, 1:].max(axis=1))
        previous = current

    return best


def max_similarity(
    index: MoleculeIndex,
    pattern: list[int] | np.ndarray,
    sizes: list[int] | tuple[int, ...],
    tau: int = 0,
    tables: dict[tuple[int, int], np.ndarray] | None = None
) -> tuple[float, int | None, int | None]:
    """Return the maximum normalized score, winning window size and start."""

    if tables is None:
        tables = {}

    pattern_array: np.ndarray = np.asarray(pattern)
    pattern_length: int = len(pattern_array)
    result: tuple[float, int | None, int | None] = (0.0, None, None)

    for length in sizes:

        if length > index.n or length < 2:
            continue

        windows: np.ndarray = index.windows(length)
        maximum_value: int = int(max(windows.max(), pattern_array.max())) + 1
        key: tuple[int, int] = (tau, maximum_value)

        if key not in tables:
            tables[key] = score_table(maximum_value, tau)

        scores: np.ndarray = window_scores(
            windows, pattern_array, tables[key]
        )

        best_start: int = int(scores.argmax())
        similarity: float = float(scores[best_start]) / pattern_length

        if similarity > result[0]:
            result = (similarity, length, best_start)

    return result



def keys_of(windows: NDArray[np.integer]) -> list[bytes]:
    """Encode each rebased window as a hashable exact-match key."""

    return [row.tobytes() for row in windows.astype(np.int16)]


def build_corpus(w: int, s23: dict[str, list[int]]) -> Counter[bytes]:
    """Count window occurrences in synthetic structures and real 23S RNA."""

    corpus: Counter[bytes] = Counter()

    for i in range(N_CORP):
        rng: random.Random = random.Random(300000 + i)
        sequence: list[int] = nested_sequence(rng.randint(90, 160), rng)
        corpus.update(keys_of(MoleculeIndex(sequence).windows(w)))

    for sequence in s23.values():
        corpus.update(keys_of(MoleculeIndex(sequence).windows(w)))

    return corpus



def pair_hits(A: list[int], B: list[int], w: int,
              corpus: Counter[bytes]) -> list[tuple[int, int, int, int]]:
    """Find all exact window matches, annotated with rarity and complexity."""

    VA: NDArray[np.integer] = MoleculeIndex(A).windows(w)
    VB: NDArray[np.integer] = MoleculeIndex(B).windows(w)

    kb: dict[bytes, list[int]] = {}

    for j, key in enumerate(keys_of(VB)):
        kb.setdefault(key, []).append(j)

    hits: list[tuple[int, int, int, int]] = []

    for i, key in enumerate(keys_of(VA)):
        for j in kb.get(key, []):
            hits.append((i, j, corpus.get(key, 0), len(set(VA[i].tolist()))))

    return hits


def nested_sequence(n, rng):
    arcs, _ = gen_arcs_index_space(n, rng, 0.0)
    return to_seq([(a+1,b+1) for a,b in arcs])[0]