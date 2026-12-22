"""Bit interleaving across words within a row.

Interleave degree d means: within one physical row, adjacent BIT positions
of the same logical word are placed d physical columns apart. Concretely,
words are grouped into chunks of d words; within a chunk, columns cycle
through (bit, word-offset-in-chunk) so that incrementing the bit index moves
exactly d physical columns, while incrementing the word offset (within the
chunk) moves by 1 physical column. Different chunks occupy disjoint column
blocks. With words_per_row a multiple of every supported degree
(1, 2, 4, 8) this is always an exact bijection with no leftover columns.

This is a simplified, illustrative interleave scheme (not necessarily
matching a specific fab's layout), chosen because it is easy to verify as a
bijection and because it cleanly varies "how many MCU bits land in the same
ECC word" as d changes -- which is the property this demo needs to show.
"""

from __future__ import annotations

import numpy as np


class InterleaveMap:
    def __init__(self, words_per_row: int, cols_per_word: int, degree: int):
        if words_per_row % degree != 0:
            raise ValueError(
                f"words_per_row ({words_per_row}) must be a multiple of degree ({degree})"
            )
        self.words_per_row = words_per_row
        self.cols_per_word = cols_per_word
        self.degree = degree
        self.n_cols = words_per_row * cols_per_word

        # word_bit_to_col[w, b] = physical column
        word_bit_to_col = np.zeros((words_per_row, cols_per_word), dtype=int)
        col_to_word_bit = np.zeros((self.n_cols, 2), dtype=int)

        chunk_size_cols = degree * cols_per_word
        for w in range(words_per_row):
            chunk = w // degree
            offset = w % degree
            chunk_base = chunk * chunk_size_cols
            for b in range(cols_per_word):
                col = chunk_base + b * degree + offset
                word_bit_to_col[w, b] = col
                col_to_word_bit[col, 0] = w
                col_to_word_bit[col, 1] = b

        self.word_bit_to_col = word_bit_to_col
        self.col_to_word_bit = col_to_word_bit

    def physical_col(self, word: int, bit: int) -> int:
        return int(self.word_bit_to_col[word, bit])

    def word_bit(self, col: int) -> tuple[int, int]:
        w, b = self.col_to_word_bit[col]
        return int(w), int(b)

    def is_bijection(self) -> bool:
        cols = self.word_bit_to_col.reshape(-1)
        return len(np.unique(cols)) == self.n_cols and cols.min() == 0 and cols.max() == self.n_cols - 1

    def spacing_ok(self) -> bool:
        """Adjacent bits (b, b+1) of the same word must be exactly `degree`
        physical columns apart."""
        for w in range(self.words_per_row):
            for b in range(self.cols_per_word - 1):
                c0 = self.physical_col(w, b)
                c1 = self.physical_col(w, b + 1)
                if abs(c1 - c0) != self.degree:
                    return False
        return True
