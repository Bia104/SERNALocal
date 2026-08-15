"""
Test suite for divide_structure.py.
"""

from src.main.serna_porting.divide_structure import divide_bonds, divide_dotbracket, dotbracket_from_bonds
from src.main.serna_porting.structural_sequence import WeakBond, RNASecondaryStructure


def make_structure(pairs):
    """Helper: build a finalised RNASecondaryStructure from (left, right) tuples."""
    s = RNASecondaryStructure()
    for left, right in pairs:
        s.add_bond(WeakBond(left, right))
    s.finalise()
    return s


def test_divide_bonds_selects_range_and_renumbers_positions():
    # Sorted by right endpoint: (6,15), (8,18), (1,20)
    bonds = [WeakBond(1, 20), WeakBond(6, 15), WeakBond(8, 18)]

    # start=0, end=1 (inclusive) selects (6,15) and (8,18)
    sub = divide_bonds(bonds, 0, 1)

    result = [(b.left, b.right) for b in sub.get_bonds()]

    # (6,15) -> (1,3) - (8,18) -> (2,4)
    assert result == [(1, 3), (2, 4)]
    assert sub.get_size() == 4


def test_divide_bonds_accepts_rna_secondary_structure_input():
    structure = make_structure([(2, 5), (1, 6)])

    # Default end (None) -> whole range -> both bonds selected
    sub = divide_bonds(structure, 0)

    result = [(b.left, b.right) for b in sub.get_bonds()]

    # (2,5) -> (2,3) - (1,6) -> (1,4)
    assert result == [(2, 3), (1, 4)]


def test_divide_dotbracket_extracts_and_renumbers_sub_range():
    # "((..))" -> bonds (2,5) and (1,6)
    db = "((..))"

    # start=0, end=0 selects the first bond (2,5) -> (1,2)
    sub_db = divide_dotbracket(db, 0, 0)

    assert sub_db == "()"


def test_dotbracket_from_bonds_gives_distinct_brackets_to_crossing_bonds():
    # (1,3) and (2,4) form a pseudoknot
    structure = make_structure([(1, 3), (2, 4)])

    db = dotbracket_from_bonds(structure)

    assert len(db) == 4

    assert db[0] != db[1]
    assert db == "([)]"