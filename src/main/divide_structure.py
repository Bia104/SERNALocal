"""
divide_structure.py

Extracts a contiguous sub-range of bonds from either a bond list, an RNASecondaryStructure, or a dot-bracket string.
"""
from main.structural_sequence import *


_PAIR_LEVELS = [("(", ")"), ("[", "]"), ("{", "}"), ("<", ">")] + [
    (c, c.lower()) for c in string.ascii_uppercase
]


def divide_bonds(bonds: Union[List[WeakBond], RNASecondaryStructure], start: int, end: Optional[int] = None) -> RNASecondaryStructure:
    """Select bonds in structural-sequence order (right endpoint ascending)
    and renumber all involved positions.
    """

    if isinstance(bonds, RNASecondaryStructure):
        bonds = bonds.get_bonds()

    bonds_sorted = sorted(bonds, key=lambda b: b.right)
    n = len(bonds_sorted)

    if end is None:
        end = n - 1

    if not (0 <= start <= end < n):
        raise ValueError(f"invalid range [{start}, {end}] for {n} bonds")

    selected = bonds_sorted[start:end + 1] # end is excluded so we add 1
    positions = sorted({p for b in selected for p in (b.left, b.right)}) # [(6,15), (8,18)] -> [6,9,15,18]
    remap = {old: i + 1 for i, old in enumerate(positions)} # maps them to their new index 6:1, 9:2, 15:3, 18:4

    sub = RNASecondaryStructure()

    for b in selected:
        sub.add_bond(WeakBond(remap[b.left], remap[b.right])) # (6,15) -> (1,3)

    sub.finalise()
    return sub


def divide_dotbracket(db: str, start: int, end: Optional[int] = None) -> str:
    """Same as divide_bonds, but takes/returns dot-bracket strings."""

    structure = parse_dotbracket(db)
    sub = divide_bonds(structure, start, end)

    return dotbracket_from_bonds(sub)


def dotbracket_from_bonds(bonds: Union[List[WeakBond], RNASecondaryStructure], length: Optional[int] = None) -> str:
    """Serialize bonds back to a dot-bracket string."""

    if isinstance(bonds, RNASecondaryStructure):
        length = length if length is not None else bonds.get_size()
        bonds = bonds.get_bonds()

    if length is None:
        length = max((b.right for b in bonds), default=0)

    order = sorted(range(len(bonds)), key=lambda i: bonds[i].left)
    color = [-1] * len(bonds)

    for i in order:

        # find colors already used in crossing bonds
        used = {
            color[j] for j in range(len(bonds)) if color[j] != -1 and bonds[i] != bonds[j] and bonds[i].crosses_with(bonds[j])
        }

        c = 0

        while c in used:
            c += 1

        if c >= len(_PAIR_LEVELS):
            raise ValueError("Too many nested pseudoknot levels to represent")

        color[i] = c

    chars = ["."] * length

    for i, b in enumerate(bonds):
        o, c = _PAIR_LEVELS[color[i]]

        # 0-Based Chars, 1-Based Bonds
        chars[b.left - 1] = o
        chars[b.right - 1] = c

    return "".join(chars)

if __name__ == "__main__":
    struct = "((()[()))]"
    print("original:", struct)
    for s, e in [(0, 4), (2, 4), (1, 3), (0, 1), (3, 4)]:
        division = divide_dotbracket(struct, s, e)
        print(f"divide({s},{e}) ->", division)