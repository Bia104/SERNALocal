"""
Test suite for structural_sequence.py.
"""

import pytest

from src.main.serna_porting.structural_sequence import (
    WeakBond,
    RNASecondaryStructure,
    RNAInputFileParserException,
    build_structural_sequence,
    parse_dotbracket,
)


def test_weakbond_rejects_invalid_indexes():
    with pytest.raises(RNAInputFileParserException):
        WeakBond(0, 5)  # left < 1

    with pytest.raises(RNAInputFileParserException):
        WeakBond(5, 5)  # left >= right


def test_weakbond_crosses_with():
    b1 = WeakBond(2, 8)

    # Nested.
    assert b1.crosses_with(WeakBond(1, 9)) is False

    # Pseudoknotted.
    assert b1.crosses_with(WeakBond(3, 10)) is True

    with pytest.raises(ValueError):
        b1.crosses_with(b1)  # comparing a bond to an equal bond

    with pytest.raises(TypeError):
        b1.crosses_with(None)


def test_add_bond_rejects_shared_endpoints():
    s = RNASecondaryStructure()
    s.add_bond(WeakBond(2, 8))

    with pytest.raises(RNAInputFileParserException):
        s.add_bond(WeakBond(2, 9))  # shares left endpoint

    with pytest.raises(RNAInputFileParserException):
        s.add_bond(WeakBond(1, 8))  # shares right endpoint


def test_finalise_sorts_bonds_and_builds_pointer_array():
    s = RNASecondaryStructure()
    s.add_bond(WeakBond(2, 8))
    s.add_bond(WeakBond(1, 9))
    s.finalise()

    # Sorted by right endpoint ascending.
    assert s.bonds == [WeakBond(2, 8), WeakBond(1, 9)]
    assert s.size == 9
    assert s.p == [0, 9, 8, 0, 0, 0, 0, 0, 2, 1]


def test_finalise_raises_when_size_cannot_be_determined():
    # An empty structure never had a bond to infer its size from.
    with pytest.raises(RNAInputFileParserException):
        RNASecondaryStructure().finalise()


def test_is_pseudoknotted_true_for_crossing_bonds_false_for_nested():
    crossing = RNASecondaryStructure()
    crossing.add_bond(WeakBond(1, 3))
    crossing.add_bond(WeakBond(2, 4))
    assert crossing.is_pseudoknotted() is True

    nested = RNASecondaryStructure()
    nested.add_bond(WeakBond(1, 4))
    nested.add_bond(WeakBond(2, 3))
    assert nested.is_pseudoknotted() is False


def test_build_structural_sequence_matches_reference_example():
    parsed = parse_dotbracket("((()[()))]")
    assert build_structural_sequence(parsed) == [1, 3, 1, 1, 5]

    assert build_structural_sequence([]) == []


def test_build_structural_sequence_raises_for_raw_list_with_shared_endpoint():
    # Passing a raw list with two bonds sharing an endpoint must be rejected
    with pytest.raises(RNAInputFileParserException):
        build_structural_sequence([WeakBond(1, 4), WeakBond(4, 6)])


def test_parse_dotbracket_builds_expected_bonds():
    structure = parse_dotbracket("((()[()))]")

    assert structure.bonds == [
        WeakBond(3, 4),
        WeakBond(6, 7),
        WeakBond(2, 8),
        WeakBond(1, 9),
        WeakBond(5, 10),
    ]


def test_parse_dotbracket_raises_for_unmatched_brackets():
    with pytest.raises(RNAInputFileParserException):
        parse_dotbracket(")(")  # closing bracket with nothing open

    with pytest.raises(RNAInputFileParserException):
        parse_dotbracket("((")  # opening brackets never closed