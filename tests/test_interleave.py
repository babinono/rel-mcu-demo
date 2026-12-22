import numpy as np
import pytest

from mcu.interleave import InterleaveMap


@pytest.mark.parametrize("degree", [1, 2, 4, 8])
def test_bijection(degree):
    m = InterleaveMap(words_per_row=8, cols_per_word=39, degree=degree)
    assert m.is_bijection()


@pytest.mark.parametrize("degree", [1, 2, 4, 8])
def test_spacing(degree):
    m = InterleaveMap(words_per_row=8, cols_per_word=39, degree=degree)
    assert m.spacing_ok()


def test_degree_1_is_contiguous_per_word():
    m = InterleaveMap(words_per_row=8, cols_per_word=39, degree=1)
    for w in range(8):
        cols = [m.physical_col(w, b) for b in range(39)]
        assert cols == list(range(w * 39, (w + 1) * 39))


def test_round_trip_col_to_word_bit():
    m = InterleaveMap(words_per_row=8, cols_per_word=39, degree=4)
    for w in range(8):
        for b in range(39):
            col = m.physical_col(w, b)
            w2, b2 = m.word_bit(col)
            assert (w2, b2) == (w, b)


def test_invalid_degree_raises():
    with pytest.raises(ValueError):
        InterleaveMap(words_per_row=8, cols_per_word=39, degree=3)
