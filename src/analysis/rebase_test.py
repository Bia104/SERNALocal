"""
Keep a growing list of "points" (each point is one endpoint -- open or
close -- of one arc), left to right, in the order they currently sit on
the backbone.
"""

from typing import List, Optional, Tuple


def simulate(values: List[int]) -> List[Tuple[int, int]]:
    """Run the left-insertion construction and return each arc's
    (open_position, close_position), 1-indexed, in the final point
    ordering."""

    if not values:
        return []
    if values[0] != 1:
        raise ValueError("values[0] must always be 1 (the base arc).")

    points: List[int] = []      # points[k] = arc index owning that point
    is_open: List[bool] = []    # parallel list: True = open, False = close

    # Define Open/Close
    for i, v in enumerate(values):

        # First Arch
        if i == 0:

            points.extend([i, i])
            is_open.extend([True, False])

        # Following Arches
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


def rebase(values: List[int], start: int, end: Optional[int] = None) -> List[int]:
    """Extract arcs[start:end+1] (0-based, inclusive) from `values` and
    re-derive a fresh, self-contained encoding for just that subset."""

    n = len(values)

    if end is None:
        end = n - 1
    if not (0 <= start <= end < n):
        raise ValueError(f"invalid range [{start}, {end}] for length {n}")

    arcs_pos = simulate(values)
    selected = range(start, end + 1)

    new_values: List[int] = []
    placed_points: List[int] = []  # original global positions placed so far

    for j, i in enumerate(selected):
        if j == 0:
            new_values.append(1)
        else:
            open_pos = arcs_pos[i][0]
            gap = 1 + sum(1 for p in placed_points if p < open_pos)
            new_values.append(gap)
        placed_points.append(arcs_pos[i][0])
        placed_points.append(arcs_pos[i][1])

    return new_values


if __name__ == "__main__":
    seq = [1, 3, 1, 1, 5]

    print("original:", seq)
    print()

    print("rebase(seq, 2)     ->", rebase(seq, 2))     # from index 2 to the end
    print("rebase(seq, 1, 3)  ->", rebase(seq, 1, 3))  # indexes 1..3 inclusive
    print("rebase(seq, 0, 1)  ->", rebase(seq, 0, 1))
    print("rebase(seq, 3, 4)  ->", rebase(seq, 3, 4))