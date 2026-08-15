"""
Extracts a contiguous sub-range of bonds from either a bond list, an RNASecondaryStructure, or a dot-bracket string.
"""

from src.main.serna_porting.structural_sequence import *


# Bracket pairs used to represent nested/crossing (pseudoknotted) bonds,
# ordered from most to least common: (), [], {}, <>, then Aa, Bb, ... Zz.
_PAIR_LEVELS: list[tuple[str, str]] = [("(", ")"), ("[", "]"), ("{", "}"), ("<", ">")] + [
    (c, c.lower()) for c in string.ascii_uppercase
]


def divide_bonds(bonds: Union[List[WeakBond], RNASecondaryStructure], start: int, end: Optional[int] = None) -> RNASecondaryStructure:
    """
    Select bonds in structural-sequence order (right endpoint ascending)
    and renumber all involved positions.

    Bonds are first sorted by their right endpoint, then the inclusive
    [start, end] slice is extracted. All positions touched by the selected
    bonds are collected, sorted, and remapped to a dense 1-based range so
    the returned sub-structure is self-contained.
    """

    if isinstance(bonds, RNASecondaryStructure):
        bonds = bonds.get_bonds()

    bonds_sorted: list[WeakBond] = sorted(bonds, key=lambda b: b.right)
    n: int = len(bonds_sorted)

    if end is None:
        end = n - 1

    if not (0 <= start <= end < n):
        raise ValueError(f"invalid range [{start}, {end}] for {n} bonds")

    # Take the inclusive [start, end] slice of the right-endpoint-sorted bonds.
    # End is excluded so we add 1.
    selected: list[WeakBond] = bonds_sorted[start:end + 1]

    # Collect every position (left and right) used by the selected bonds and
    # renumber them densely starting at 1, preserving relative order.
    positions: list[tuple[int,int]] = sorted({p for b in selected for p in (b.left, b.right)}) # [(6,15), (8,18)] -> [6,8,15,18]
    remap: dict[int, int] = {old: i + 1 for i, old in enumerate(positions)} # 6:1, 8:2, 15:3, 18:4

    sub: RNASecondaryStructure = RNASecondaryStructure()

    # Rebuild each selected bond using the renumbered positions.
    for b in selected:
        sub.add_bond(WeakBond(remap[b.left], remap[b.right])) # (6,15) -> (1,3)

    sub.finalise()
    return sub


def divide_dotbracket(db: str, start: int, end: Optional[int] = None) -> str:
    """
    Same as divide_bonds, but takes/returns dot-bracket strings.

    Parses the input dot-bracket string into bonds, delegates the actual
    range extraction/renumbering to divide_bonds, then serializes the
    resulting sub-structure back into a dot-bracket string.
    """

    structure: RNASecondaryStructure = parse_dotbracket(db)
    sub: RNASecondaryStructure = divide_bonds(structure, start, end)

    return dotbracket_from_bonds(sub)


def dotbracket_from_bonds(bonds: Union[List[WeakBond], RNASecondaryStructure]) -> str:
    """
    Serialize bonds back to a dot-bracket string.

    Since pseudoknots can't all use the same bracket type,
    each bond is greedily assigned the lowest-numbered bracket "color"
    corresponding to a `_PAIR_LEVELS_` couple that isn't already used by
    another bond it crosses. Bonds are processed in order of their
    left endpoint so colors are assigned consistently.
    """

    length: Optional[int] = None

    if isinstance(bonds, RNASecondaryStructure):
        length = length if length is not None else bonds.get_size()
        bonds = bonds.get_bonds()

    if length is None:
        length = max((b.right for b in bonds), default=0)

    order: list[int] = sorted(range(len(bonds)), key=lambda j: bonds[j].left)
    color: list[int] = [-1] * len(bonds)

    for i in order:

        # Find colors already used in crossing bonds.
        used: set[int] = {
            color[j] for j in range(len(bonds)) if color[j] != -1 and bonds[i] != bonds[j] and bonds[i].crosses_with(bonds[j])
        }

        # Pick the smallest unused color/bracket level for this bond.
        c: int = 0

        while c in used:
            c += 1

        if c >= len(_PAIR_LEVELS):
            raise ValueError("Too many nested pseudoknot levels to represent")

        color[i] = c

    # Place opening/closing bracket characters at each bond's positions;
    # everything else stays unpaired ('.').
    chars: list[str] = ["."] * length

    for i, b in enumerate(bonds):
        o, c = _PAIR_LEVELS[color[i]]

        # 0-Based Chars, 1-Based Bonds
        chars[b.left - 1] = o
        chars[b.right - 1] = c

    return "".join(chars)