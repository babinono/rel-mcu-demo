import pytest

from mcu.patterns import PATTERN_CHOICES, bit_pattern_positions, pattern_extent


@pytest.mark.parametrize("pattern", PATTERN_CHOICES)
def test_pattern_sizes(pattern):
    expected_sizes = {"single": 1, "pair": 2, "triple": 3, "block2x2": 4}
    positions = bit_pattern_positions(5, 10, pattern)
    assert len(positions) == expected_sizes[pattern]
    assert len(set(positions)) == len(positions)  # all distinct cells


def test_pair_horizontal_vs_vertical():
    h = bit_pattern_positions(5, 10, "pair", orientation="horizontal")
    v = bit_pattern_positions(5, 10, "pair", orientation="vertical")
    assert h == [(5, 10), (5, 11)]
    assert v == [(5, 10), (6, 10)]


def test_triple_is_contiguous_line():
    h = bit_pattern_positions(5, 10, "triple", orientation="horizontal")
    assert h == [(5, 10), (5, 11), (5, 12)]
    v = bit_pattern_positions(5, 10, "triple", orientation="vertical")
    assert v == [(5, 10), (6, 10), (7, 10)]


def test_block2x2_covers_a_square():
    positions = set(bit_pattern_positions(5, 10, "block2x2"))
    assert positions == {(5, 10), (5, 11), (6, 10), (6, 11)}


@pytest.mark.parametrize("pattern", PATTERN_CHOICES)
def test_pattern_extent_matches_bounding_box(pattern):
    for orientation in ("horizontal", "vertical"):
        positions = bit_pattern_positions(0, 0, pattern, orientation=orientation)
        rows = [r for r, c in positions]
        cols = [c for r, c in positions]
        n_rows, n_cols = pattern_extent(pattern, orientation=orientation)
        assert max(rows) - min(rows) + 1 == n_rows
        assert max(cols) - min(cols) + 1 == n_cols


def test_unknown_pattern_raises():
    with pytest.raises(ValueError):
        bit_pattern_positions(0, 0, "nonsense")
