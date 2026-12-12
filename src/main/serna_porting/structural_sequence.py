"""
Python port of SERNAlign's `RNASecondaryStructure.java`, `WeakBond.java`,
and `StructuralSequence.java`, plus a dot-bracket parser/serializer so it can be exercised
directly from .db strings.
"""

import bisect
import string

import pandas as pd

from io import StringIO
from dataclasses import dataclass
from typing import Optional, Union



class RNAInputFileParserException(Exception):
    """Port of SERNAlign's RNAInputFileParserException."""
    pass



@dataclass(frozen=True, eq=True)
class WeakBond:
    """
    A pair of indexes identifying a weak bond in a secondary structure.
    Indexes are 1-based and left must be strictly less than right.
    """

    left: int
    right: int


    def __post_init__(self) -> None:
        if self.left < 1:
            raise RNAInputFileParserException(
                f"Weak Bond: left index: {self.left} less than 1.")

        if self.left >= self.right:
            raise RNAInputFileParserException(
                f"Weak Bond: left index: {self.left} greater than or equal to right index: {self.right}")


    def crosses_with(self, wb: "WeakBond") -> bool:
        """
        Port of WeakBond.crossesWith(WeakBond)

        Two bonds "cross" when exactly one endpoint of `wb` falls strictly
        inside this bond's span.
        """

        if wb is None:
            raise TypeError("Passed Weak Bond was None")

        if self == wb:
            raise ValueError("Passed Weak Bond was equal to this one")

        if wb.left < self.left < wb.right < self.right:
            return True

        if self.left < wb.left < self.right < wb.right:
            return True

        return False



_WC_PAIRS = {
    "A": {"U"},
    "U": {"A", "G"},
    "C": {"G"},
    "G": {"C", "U"},
}


class RNASecondaryStructure:
    """
    Port of RNASecondaryStructure.java

    NOTE: `sequence` is effectively vestigial in current usage.
    `parse_dotbracket()` no longer constructs instances with a sequence
    attached, so `self.sequence` stays None unless a caller
    sets it directly afterward as plain metadata.

    Subsequently, `check_base_pairs()`is dead code under current usage too
    and is kept as a faithful port of the original Java class rather than
    being removed.

    NOTE: removed `get_bonds()`, `get_size()`, `get_sequence()` and
    `get_description()` since they were just Java-style boilerplate with no
    equivalent purpose in Python, attributes are accessed directly now.
    """

    def __init__(self, weak_bonds: Optional[list[WeakBond]] = None, sequence: Optional[str] = None, description: str = ""):
        self.sequence = sequence
        self.size = len(sequence) if sequence is not None else len(weak_bonds) if weak_bonds is not None else -1
        self.bonds: list[WeakBond] = weak_bonds if weak_bonds is not None else []
        self.p: Optional[list[int]] = None
        self.description = description
        self.used_positions: set[int] = set()


    def add_bond(self, b: WeakBond) -> None:
        """
        Port of addBond(WeakBond)

        Rejects a bond that shares an endpoint with any existing bond.

        NOTE: originally an O(n) scan against every existing bond, making
        this O(n^2) overall across a structure's `n` bonds, now O(1) by
        using a set, which doesn't allow duplicates.
        """

        if b.left in self.used_positions or b.right in self.used_positions:
            raise RNAInputFileParserException(
                f"Weak Bond ({b.left}, {b.right}) shares an endpoint with an existing bond"
            )

        if self.sequence is not None:
            if b.right > self.size:
                raise RNAInputFileParserException(
                    f"Weak Bond right index {b.right} is greater than the structure size {self.size}")

        else:
            if b.right > self.size:
                self.size = b.right

        self.used_positions.add(b.left)
        self.used_positions.add(b.right)
        self.bonds.append(b)


    def finalise(self) -> None:
        """
        Port of finalise()

        Sort bonds by natural order (right ascending) and build the pointer array p.
        """

        self.bonds.sort(key=lambda s: s.right)

        if self.size == -1:
            raise RNAInputFileParserException(
                "Error in determining the size of the secondary structure")

        self.p = [0] * (self.size + 1)  # 1-based

        for b in self.bonds:
            if self.p is not None:
                self.p[b.left] = b.right
                self.p[b.right] = b.left


    def is_pseudoknotted(self) -> bool:
        """
        Port of isPseudoknotted()
        """

        n = len(self.bonds)

        for i in range(n):
            for j in range(i + 1, n):
                if self.bonds[i].crosses_with(self.bonds[j]):
                    return True

        return False


    def check_base_pairs(self) -> None:
        """
        Port of checkBasePairs()

        No-op if no sequence is set.
        """

        if self.sequence is None:
            return

        for b in self.bonds:
            c1 = self.sequence[b.left - 1]
            c2 = self.sequence[b.right - 1]
            allowed = _WC_PAIRS.get(c1)

            if allowed is not None and c2 not in allowed:
                raise RNAInputFileParserException(
                    f"Base pair not allowed in RNA: {c1}-{c2} at weak bond ({b.left}, {b.right})")


    def __repr__(self):
        return f"RNASecondaryStructure(size={self.size}, bonds={self.bonds})"



def build_structural_sequence(bonds: Union[list[WeakBond], RNASecondaryStructure]) -> list[int]:
    """
    Port of StructuralSequence.buildSequence(List<WeakBond>)

    Accepts either a plain list of WeakBond or an RNASecondaryStructure.

    Returns the structural sequence as list[int], in that sorted order.
    Bonds are (re-)sorted by right endpoint ascending internally.

    NOTE: reimplemented around a sorted list of "boundary" positions
    instead of the original doubly-linked chain of `_Context` segments.
    """

    if isinstance(bonds, RNASecondaryStructure):
        bonds = bonds.bonds

    if not bonds:
        return []

    check_no_shared_endpoints(bonds)

    bonds_sorted = sorted(bonds, key=lambda s: s.right)
    n = len(bonds_sorted)
    seq = [0] * n

    # Sorted list of every boundary position established so far
    boundaries = [0]

    for idx, b in enumerate(bonds_sorted):

        # First Bond.
        if idx == 0:
            seq[0] = 1

        # Following Bonds
        else:
            seq[idx] = bisect.bisect_left(boundaries, b.left)

        bisect.insort(boundaries, b.left)
        bisect.insort(boundaries, b.right)

    return seq


def check_no_shared_endpoints(bonds: list[WeakBond]) -> None:
    """
    Raise if any two bonds in `bonds` share an endpoint (left or right).
    """

    used_positions: set[int] = set()
    for b in bonds:
        if b.left in used_positions or b.right in used_positions:
            raise RNAInputFileParserException("Two bonds share an endpoint")
        used_positions.add(b.left)
        used_positions.add(b.right)



# Dot-bracket parsing / serialization


_PAIR_LEVELS = [("(", ")"), ("[", "]"), ("{", "}"), ("<", ">")] + [
    (c, c.lower()) for c in string.ascii_uppercase
]

_OPEN_CHARS = {o for o, c in _PAIR_LEVELS}
_CLOSE_CHARS = {c: o for o, c in _PAIR_LEVELS}


def parse_dotbracket(db: str, sequence: Optional[str] = None) -> RNASecondaryStructure:
    """
    Parse a dot-bracket string into an RNASecondaryStructure.
    Unrecognized characters (typically '.') are treated as unpaired.

    NOTE: `sequence`, if given, only controls whether check_base_pairs()
    gets called.
    """

    stacks = {o: [] for o, _ in _PAIR_LEVELS}
    structure = RNASecondaryStructure()

    for pos, ch in enumerate(db, start=1):

        if ch in _OPEN_CHARS:
            stacks[ch].append(pos)

        elif ch in _CLOSE_CHARS:
            o = _CLOSE_CHARS[ch]

            if not stacks[o]:
                raise RNAInputFileParserException(f"Unmatched '{ch}' at position {pos}")

            left = stacks[o].pop()
            structure.add_bond(WeakBond(left, pos))

    for o, stk in stacks.items():
        if stk:
            raise RNAInputFileParserException(f"Unmatched '{o}' at position(s) {stk}")

    structure.finalise()

    if sequence is not None:
        structure.check_base_pairs()

    return structure



def parse_connection_table(lines: list[str]) -> RNASecondaryStructure:
    # Find first index
    start_index: int | None = None

    for i, line in enumerate(lines):
        if len(line.split()) > 5 and line.split()[0] == "1" and line.split()[1].isalpha() and line.split()[2] == "0" and line.split()[3] == "2":
            start_index = i
            break

    if start_index is None:
        raise RNAInputFileParserException("Could not find start of connection table in input lines")

    # Read valid lines
    df = pd.read_csv(StringIO('\n'.join(lines)), sep=r'\s+', skiprows=start_index, header=None,
                     names=['index', 'base', 'row', 'next', 'pair', 'position'], on_bad_lines='skip')

    wbl = [WeakBond(x,j) for x, j in _build_weak_bonds(df)]

    return RNASecondaryStructure(weak_bonds=wbl)


def _build_weak_bonds(df) -> set[tuple[int, int]]:
    df = df[df['pair'] != 0]

    weak_bonds = set()

    for row in df.itertuples(index=True):

        if row.pair > row.index:
            weak_bonds.add((row.index, row.pair))

    return weak_bonds