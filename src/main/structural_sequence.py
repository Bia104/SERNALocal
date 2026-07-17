"""
structural_sequence.py

Python port of SERNAlign's `RNASecondaryStructure.java`, `WeakBond.java`,
and `StructuralSequence.java`, plus a dot-bracket parser/serializer so it can be exercised
directly from .db strings.
"""

from dataclasses import dataclass
from typing import List, Optional, Union
import string



class RNAInputFileParserException(Exception):
    """Port of SERNAlign's RNAInputFileParserException."""
    pass



@dataclass(frozen=True, eq=True)
class WeakBond:
    """A pair of indexes identifying a weak bond in a secondary structure.
    Indexes are 1-based, and left must be strictly less than right.
    """

    left: int
    right: int


    def __post_init__(self):
        if self.left < 1:
            raise RNAInputFileParserException(
                f"Weak Bond: left index: {self.left} less than 1.")

        if self.left >= self.right:
            raise RNAInputFileParserException(
                f"Weak Bond: left index: {self.left} greater than or equal to right index: {self.right}")


    def crosses_with(self, wb: "WeakBond") -> bool:
        """Port of WeakBond.crossesWith(WeakBond)."""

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
    """Port of RNASecondaryStructure.java."""

    def __init__(self, sequence: Optional[str] = None, description: str = ""):
        self.sequence = sequence
        self.size = len(sequence) if sequence is not None else -1
        self.bonds: List[WeakBond] = []
        self.p: Optional[List[int]] = None
        self.description = description


    def get_bonds(self) -> List[WeakBond]:
        return self.bonds


    def get_size(self) -> int:
        return self.size


    def get_sequence(self) -> Optional[str]:
        return self.sequence


    def get_description(self) -> str:
        return self.description


    def add_bond(self, b: WeakBond):
        """Port of addBond(WeakBond). Rejects a bond that shares an endpoint with any existing bond."""

        for wb in self.bonds:

            if b.left == wb.left:
                raise RNAInputFileParserException(
                    f"Weak Bond left index {b.left} is equal to bond {wb.left}, {wb.right}) left index")

            elif b.left == wb.right:
                raise RNAInputFileParserException(
                    f"Weak Bond left index {b.left} is equal to bond {wb.left}, {wb.right}) right index")

            elif b.right == wb.left:
                raise RNAInputFileParserException(
                    f"Weak Bond right index {b.right} is equal to bond {wb.left}, {wb.right}) left index")

            elif b.right == wb.right:
                raise RNAInputFileParserException(
                    f"Weak Bond right index {b.right} is equal to bond {wb.left}, {wb.right}) right index")

        if self.sequence is not None:
            if b.right > self.size:
                raise RNAInputFileParserException(
                    f"Weak Bond right index {b.right} is greater than the structure size {self.size}")

        else:
            if b.right > self.size:
                self.size = b.right

        self.bonds.append(b)


    def finalise(self):
        """Port of finalise(): sort bonds by natural order (right ascending) and build the pointer array p."""

        self.bonds.sort(key=lambda s: s.right)

        if self.size == -1:
            raise RNAInputFileParserException(
                "Error in determining the size of the secondary structure")

        self.p = [0] * (self.size + 1)  # 1-based

        for b in self.bonds:
            self.p[b.left] = b.right
            self.p[b.right] = b.left


    def is_pseudoknotted(self) -> bool:
        """Port of isPseudoknotted()."""

        n = len(self.bonds)

        for i in range(n):
            for j in range(i + 1, n):
                if self.bonds[i].crosses_with(self.bonds[j]):
                    return True

        return False


    def check_base_pairs(self):
        """Port of checkBasePairs(). No-op if no sequence is set."""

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



class _Context:
    __slots__ = ("i", "j", "prev", "next")

    def __init__(self, i, j, prev=None, next=None):
        self.i = i
        self.j = j
        self.prev = prev
        self.next = next


def build_structural_sequence(bonds: Union[List[WeakBond], RNASecondaryStructure]) -> List[int]:
    """Port of StructuralSequence.buildSequence(List<WeakBond>).

    Accepts either a plain list of WeakBond or an RNASecondaryStructure (its bonds are used).

    Returns the structural sequence as list[int], in that sorted order.
    Bonds are (re-)sorted by right endpoint ascending internally.
    """

    if isinstance(bonds, RNASecondaryStructure):
        bonds = bonds.get_bonds()

    if not bonds:
        return []

    bonds_sorted = sorted(bonds, key=lambda s: s.right)
    n = len(bonds_sorted)
    seq = [0] * n

    head: Optional[_Context] = None
    tail: Optional[_Context] = None

    def split(scan: _Context, pos: int):

        nonlocal head

        if scan is head:
            nxt = scan.next
            scan.next = _Context(pos, scan.j, scan, nxt)
            scan.j = pos
            nxt.prev = scan.next

        else:
            prev = scan.prev
            new_ctx = _Context(scan.i, pos, prev, scan)
            prev.next = new_ctx
            scan.i = pos
            scan.prev = new_ctx


    def contained(pos, scan):
        return scan.i <= pos <= scan.j


    for idx, b in enumerate(bonds_sorted):

        if idx == 0:
            head = _Context(0, b.left)
            tail = _Context(b.right, float("inf"))
            head.next = _Context(b.left, b.right, head, tail)
            tail.prev = head.next
            seq[0] = 1

        else:
            scan = head
            index = 1

            while not contained(b.left, scan):
                index += 1
                scan = scan.next

            seq[idx] = index
            split(scan, b.left)
            split(tail, b.right)

    return seq



# ---------------------------------------------------------------------
# Dot-bracket parsing / serialization
# ---------------------------------------------------------------------


_PAIR_LEVELS = [("(", ")"), ("[", "]"), ("{", "}"), ("<", ">")] + [
    (c, c.lower()) for c in string.ascii_uppercase
]

_OPEN_CHARS = {o for o, c in _PAIR_LEVELS}
_CLOSE_CHARS = {c: o for o, c in _PAIR_LEVELS}


def parse_dotbracket(db: str, sequence: Optional[str] = None) -> RNASecondaryStructure:
    """Parse a dot-bracket string into an RNASecondaryStructure.
     Unrecognized characters (typically '.') are treated as unpaired.
    """

    stacks = {o: [] for o, _ in _PAIR_LEVELS}
    structure = RNASecondaryStructure(sequence=sequence)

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



# Testing the Class

if __name__ == "__main__":
    original = "((()[()))]"
    print("dot-bracket:", original)

    parsed = parse_dotbracket(original)
    print("bonds:", parsed.get_bonds())
    print("pointer array p:", parsed.p)
    print("is_pseudoknotted:", parsed.is_pseudoknotted())

    result = build_structural_sequence(parsed)
    print("structural sequence:", result)  # [1, 3, 1, 1, 5]