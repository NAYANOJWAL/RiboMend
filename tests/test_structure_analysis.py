"""Unit tests for structural dot-bracket parsing."""

import pytest

from src.structure_analysis import parse_pairs


def test_parse_pairs_valid_nested():
    assert parse_pairs("((...))") == {(0, 6), (1, 5)}
    assert parse_pairs("((..((...))..))") == {(0, 14), (1, 13), (4, 10), (5, 9)}


def test_parse_pairs_all_dots():
    assert parse_pairs("......") == set()
    assert parse_pairs("") == set()


def test_parse_pairs_unbalanced_brackets():
    with pytest.raises(ValueError, match="unmatched opening bracket"):
        parse_pairs("(()")
    with pytest.raises(ValueError, match="unmatched closing bracket"):
        parse_pairs("())")
    with pytest.raises(ValueError, match="unmatched closing bracket"):
        parse_pairs(")(")


def test_parse_pairs_unsupported_symbols_and_pseudoknots():
    for bad in ["((.[.))", "((.{.))", "((.<.))", "((.A.a.))", "((.. ))", "((.-.))"]:
        with pytest.raises(ValueError, match="unsupported structure symbol"):
            parse_pairs(bad)


def test_parse_pairs_non_string():
    with pytest.raises(ValueError):
        parse_pairs(None)  # type: ignore[arg-type]
