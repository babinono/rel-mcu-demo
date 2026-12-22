"""Hsiao-style SECDED codes, generic over data width.

Construction: the parity-check matrix H (n_check x (n_data+n_check)) has one
unit-vector (weight-1) column per check bit and n_data distinct weight-3
columns (one per data bit), all columns distinct. This is a genuine
Hsiao-style code: Hsiao's theorem says that if every column of H is odd-weight
and all columns are distinct, the code is single-error-correcting /
double-error-detecting (SEC-DED), and a syndrome's weight directly tells you
which case you're in (odd weight => single-bit error, matches exactly one
column; even nonzero weight => an even number of errors, detected but NOT
correctable; zero => no error, or an undetected combination of 3+ errors that
happens to cancel in the syndrome, i.e. silent miscorrection).

This file does not reproduce any specific vendor's or paper's H-matrix; it
is a self-contained, from-scratch Hsiao-style construction, documented so a
reader can verify the SEC-DED property themselves.

The weight-3-column-only scheme used here is simple to verify but not
bit-count-optimal: it needs the smallest n_check such that C(n_check, 3) >=
n_data, which for n_data=64 is n_check=9 (73-bit codeword), one check bit
more than a textbook mixed-weight Hsiao/Hamming SECDED(72,64) code would use.
That overhead is a property of this simple construction, not a calibrated
or optimized ECC design -- noted here honestly rather than hidden.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

N_DATA = 32
N_CHECK = 7
N_TOTAL = N_DATA + N_CHECK


def build_h_matrix(n_data: int, n_check: int) -> np.ndarray:
    """Return H, shape (n_check, n_data + n_check), columns 0..n_data-1 are
    data bits, columns n_data..n_data+n_check-1 are check bits (identity)."""
    combos = list(itertools.combinations(range(n_check), 3))
    if len(combos) < n_data:
        raise ValueError(
            f"not enough weight-3 columns ({len(combos)}) for {n_data} data bits "
            f"with {n_check} check bits"
        )
    data_cols = []
    for combo in combos[:n_data]:
        col = np.zeros(n_check, dtype=int)
        col[list(combo)] = 1
        data_cols.append(col)
    check_cols = [np.eye(n_check, dtype=int)[:, j] for j in range(n_check)]
    columns = data_cols + check_cols
    return np.array(columns).T  # (n_check, n_data+n_check)


@dataclass
class DecodeResult:
    outcome: str  # "clean" | "corrected" | "detected_uncorrectable" | "silent_miscorrection"
    corrected_data: np.ndarray  # best-effort corrected data bits (may be wrong)
    corrected_bit: int | None  # bit position flipped by the decoder, if any


class ECCCode:
    """A Hsiao-style SECDED code for a given (n_data, n_check)."""

    def __init__(self, n_data: int, n_check: int):
        self.n_data = n_data
        self.n_check = n_check
        self.n_total = n_data + n_check
        self.H = build_h_matrix(n_data, n_check)
        self._column_lookup = {
            tuple(self.H[:, j]): j for j in range(self.H.shape[1])
        }

    def encode(self, data_bits: np.ndarray) -> np.ndarray:
        """data_bits: shape (n_data,) of 0/1. Returns codeword = data ++ check."""
        data_bits = np.asarray(data_bits, dtype=int)
        assert data_bits.shape == (self.n_data,)
        H_data = self.H[:, : self.n_data]
        check = (H_data @ data_bits) % 2
        return np.concatenate([data_bits, check])

    def syndrome(self, codeword: np.ndarray) -> np.ndarray:
        return (self.H @ np.asarray(codeword, dtype=int)) % 2

    def decode(
        self, received: np.ndarray, true_error_mask: np.ndarray | None = None
    ) -> DecodeResult:
        """Decode a received codeword.

        If true_error_mask (shape (n_total,), 1 where a bit was actually
        flipped vs the originally encoded codeword) is given, classify
        relative to ground truth (needed to distinguish "corrected" from
        "silent miscorrection": a decoder can never tell these apart on its
        own -- that's the point of miscorrection). Without it, only the
        decoder's own three-way outcome (clean / corrected /
        detected_uncorrectable) is reported.
        """
        received = np.asarray(received, dtype=int)
        s = self.syndrome(received)
        data_hat = received[: self.n_data].copy()

        if not s.any():
            decoder_says = "clean"
            corrected_bit = None
        else:
            key = tuple(s)
            col = self._column_lookup.get(key)
            if col is not None:
                decoder_says = "corrected"
                corrected_bit = col
                flipped = received.copy()
                flipped[col] ^= 1
                data_hat = flipped[: self.n_data]
            else:
                decoder_says = "detected_uncorrectable"
                corrected_bit = None

        if true_error_mask is None:
            return DecodeResult(decoder_says, data_hat, corrected_bit)

        true_error_mask = np.asarray(true_error_mask, dtype=int)
        k = int(true_error_mask.sum())

        if decoder_says == "clean":
            outcome = "clean" if k == 0 else "silent_miscorrection"
        elif decoder_says == "corrected":
            # Correct only if the decoder flipped exactly the bit that was
            # actually wrong (i.e. k == 1 and corrected_bit matches it).
            actually_right = k == 1 and true_error_mask[corrected_bit] == 1
            outcome = "corrected" if actually_right else "silent_miscorrection"
        else:  # detected_uncorrectable
            outcome = "detected_uncorrectable"

        return DecodeResult(outcome, data_hat, corrected_bit)

    def classify_error_mask(self, error_mask: np.ndarray) -> str:
        """Classify an error pattern (shape (n_total,), 1 where a bit
        flipped) directly from its syndrome, without needing the underlying
        codeword data.

        This is valid because the syndrome of (codeword XOR error) equals the
        syndrome of the error alone: H @ (cw + e) = H @ cw + H @ e = 0 + H @ e
        (mod 2), since any valid codeword cw satisfies H @ cw = 0 by
        construction. So the decoder outcome depends only on which bits
        flipped, never on the data itself -- this is what `run_campaign`
        uses, since it never needs to track actual word contents.
        """
        error_mask = np.asarray(error_mask, dtype=int)
        k = int(error_mask.sum())
        s = (self.H @ error_mask) % 2

        if not s.any():
            return "clean" if k == 0 else "silent_miscorrection"

        col = self._column_lookup.get(tuple(s))
        if col is not None:
            actually_right = k == 1 and error_mask[col] == 1
            return "corrected" if actually_right else "silent_miscorrection"
        return "detected_uncorrectable"


# --- Default (39, 32) code: kept as module-level names/functions for ------
# backward compatibility with existing code and tests.
_DEFAULT = ECCCode(N_DATA, N_CHECK)
H = _DEFAULT.H
_COLUMN_LOOKUP = _DEFAULT._column_lookup


def encode(data_bits: np.ndarray) -> np.ndarray:
    return _DEFAULT.encode(data_bits)


def syndrome(codeword: np.ndarray) -> np.ndarray:
    return _DEFAULT.syndrome(codeword)


def decode(received: np.ndarray, true_error_mask: np.ndarray | None = None) -> DecodeResult:
    return _DEFAULT.decode(received, true_error_mask)


def classify_error_mask(error_mask: np.ndarray) -> str:
    return _DEFAULT.classify_error_mask(error_mask)


# --- 64-bit-data code: 32 words of 64 bits, the new array tier. ----------
# n_check=9 is the smallest check-bit count for which this weight-3-column
# scheme has enough distinct columns for 64 data bits (C(9,3) = 84 >= 64),
# giving a 73-bit codeword. See the module docstring for why this is one
# check bit more than a bit-optimal SECDED(72,64) code.
N_DATA_64 = 64
N_CHECK_64 = 9
N_TOTAL_64 = N_DATA_64 + N_CHECK_64
SECDED_64 = ECCCode(N_DATA_64, N_CHECK_64)
