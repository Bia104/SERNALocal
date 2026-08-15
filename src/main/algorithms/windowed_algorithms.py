"""
Windowed local-similarity scoring for a molecule against a test sequence.

Slides a window across `molecule` and, at each position, scores that
window's local similarity against `test`, returning one result dict per
window.

Two windowing strategies are provided:

- fixed_window_transform: fixed-size, non-overlapping windows sized off
  `test`'s length (+ padding).
- mobile_window_transform: windows the same size as `test`, advanced by an
  arbitrary `jump` each step (so windows can overlap or skip ahead).
"""

from typing import List

from src.main.algorithms.distance_algorithms import serna_local_similarity
from src.main.serna_porting.structural_rebase import rebase


### FIXED WINDOW
def fixed_window_transform(molecule: list[int], test: list[int], padding: int) -> list[dict[str, str | list[int] | int]]:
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
def mobile_window_transform(molecule: list[int], test: list[int], jump: int) -> list[dict[str, str | list[int] | int]]:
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

def compute(window: int, mol: list[int], seq: list[int], jump: int = 0) -> list[dict[str, str | list[int] | int]]:
    """
    Walk a window of size `window` across `mol`, and for each position
    (0-indexed, inclusive range [k, x-1]) rebase that slice and score its
    local similarity against `seq` in a [0,1] range.

    Advances `k` by `jump` each step if given, otherwise by a full
    `window`. The last window is clamped to end exactly at len(mol),
    so it may be shorter than `window` if the molecule length
    isn't an exact multiple of the step size.
    """
    res: list[dict[str, list[int] | int]] = []
    k: int = 0
    x: int = k + window
    stop: bool = False

    while not stop:
        if x == len(mol):
            stop = True

        # Rebase the [k, x-1] slice of the molecule as its own window sequence.
        new_mol: List[int] = rebase(mol, k, x - 1)

        res.append({
            "molecule": new_mol,
            "test": seq,
            "similarity": serna_local_similarity(new_mol, seq).distance /
                                     min(len(new_mol), len(seq))
        })

        k += window if jump == 0 else jump
        x = k + window if k + window <= len(mol) else len(mol)

    return res