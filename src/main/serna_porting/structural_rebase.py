"""
Re-derives a self-contained structural-sequence encoding for an arbitrary
subset of arcs from a larger structural sequence.
"""

from typing import List, Optional, Tuple


def simulate(values: List[int]) -> List[Tuple[int, int]]:
    """
    Run the left-insertion construction and return each arc's
    (open_position, close_position), 1-indexed, in the final point ordering.

    values[0] must be 1. values[i] for i >= 1 must be in [1, 2*i + 1].
    """

    if not values:
        return []

    if values[0] != 1:
        raise ValueError("values[0] must always be 1.")

    points: List[int] = []      # points[k] = arc index owning that point
    is_open: List[bool] = []    # parallel list: True = open, False = close

    # Define Open/Close
    for i, v in enumerate(values):

        # First Arc
        if i == 0:
            points.extend([i, i])
            is_open.extend([True, False])

        # Following Arcs
        else:
            lo, hi = 1, 2 * i + 1

            if not (lo <= v <= hi):
                raise ValueError(f"values[{i}] = {v} is out of range [{lo}, {hi}]")

            insert_at = v - 1  # Arch Start, -1 because list is 0-Based

            points.insert(insert_at, i)
            is_open.insert(insert_at, True)

            # Arch Ends ALWAYS AFTER all the others
            points.append(i)
            is_open.append(False)

    open_pos, close_pos = {}, {}

    # Couple Open/Close
    for idx, arc in enumerate(points):

        pos = idx + 1   # Return to 1-Based

        if is_open[idx]:
            open_pos[arc] = pos

        else:
            close_pos[arc] = pos

    return [(open_pos[i], close_pos[i]) for i in range(len(values))]


def rebase_arbitrary(values: List[int], indices: List[int]) -> List[int]:
    """
    Generalization of `rebase()` to an ARBITRARY (not necessarily contiguous)
    sorted subset of arc indices. Same exact rank-counting logic.
    """

    # Get every arc's (open, close) position in the original construction
    arcs_pos = simulate(values)

    new_values: List[int] = []
    placed_points: List[int] = []

    for j, i in enumerate(indices):

        # First Arc
        if j == 0:
            new_values.append(1)

        # Following Arcs
        else:
            open_pos = arcs_pos[i][0]
            gap = 1 + sum(1 for p in placed_points if p < open_pos)
            new_values.append(gap)

        placed_points.append(arcs_pos[i][0])
        placed_points.append(arcs_pos[i][1])

    return new_values


def rebase(values: List[int], start: int, end: Optional[int] = None) -> List[int]:
    """
    Extract arcs[start:end+1] (0-based, inclusive) from `values` and
    re-derive a fresh, self-contained encoding for just that subset.
    """

    n = len(values)

    if end is None:
        end = n - 1

    if not (0 <= start <= end < n):
        raise ValueError(f"invalid range [{start}, {end}] for length {n}")

    return rebase_arbitrary(values, list(range(start, end + 1)))