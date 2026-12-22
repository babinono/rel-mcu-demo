import itertools

import numpy as np
import pytest

from mcu.ecc import N_DATA, N_TOTAL, SECDED_64, decode, encode


def test_h_matrix_columns_distinct_and_odd_weight():
    from mcu.ecc import H

    weights = H.sum(axis=0)
    assert np.all(weights % 2 == 1), "every H column must have odd weight"
    cols = [tuple(H[:, j]) for j in range(H.shape[1])]
    assert len(set(cols)) == len(cols), "H columns must be distinct"


def test_clean_codeword_decodes_clean():
    rng = np.random.default_rng(0)
    for _ in range(20):
        data = rng.integers(0, 2, size=N_DATA)
        cw = encode(data)
        mask = np.zeros(N_TOTAL, dtype=int)
        result = decode(cw, true_error_mask=mask)
        assert result.outcome == "clean"
        assert np.array_equal(result.corrected_data, data)


def test_all_single_errors_are_corrected():
    rng = np.random.default_rng(1)
    data = rng.integers(0, 2, size=N_DATA)
    cw = encode(data)
    for pos in range(N_TOTAL):
        flipped = cw.copy()
        flipped[pos] ^= 1
        mask = np.zeros(N_TOTAL, dtype=int)
        mask[pos] = 1
        result = decode(flipped, true_error_mask=mask)
        assert result.outcome == "corrected", f"bit {pos} not corrected"
        assert np.array_equal(result.corrected_data, data), f"bit {pos} wrong data after correction"


def test_sample_double_errors_detected_not_silently_miscorrected():
    rng = np.random.default_rng(2)
    data = rng.integers(0, 2, size=N_DATA)
    cw = encode(data)
    pairs = list(itertools.combinations(range(N_TOTAL), 2))
    sample = rng.choice(len(pairs), size=200, replace=False)
    for idx in sample:
        p0, p1 = pairs[idx]
        flipped = cw.copy()
        flipped[p0] ^= 1
        flipped[p1] ^= 1
        mask = np.zeros(N_TOTAL, dtype=int)
        mask[p0] = 1
        mask[p1] = 1
        result = decode(flipped, true_error_mask=mask)
        # Hsiao's theorem guarantees double errors are ALWAYS detected, never
        # silently miscorrected and never missed as "clean".
        assert result.outcome == "detected_uncorrectable", (
            f"double error at {p0},{p1} gave outcome {result.outcome}, expected detected_uncorrectable"
        )


def test_encode_decode_roundtrip_no_error():
    rng = np.random.default_rng(3)
    for _ in range(10):
        data = rng.integers(0, 2, size=N_DATA)
        cw = encode(data)
        assert cw.shape == (N_TOTAL,)
        assert np.array_equal(cw[:N_DATA], data)


# --- SECDED_64 (32 words of 64 data bits, 9 check bits -> 73-bit codeword) -


def test_secded_64_h_matrix_columns_distinct_and_odd_weight():
    H = SECDED_64.H
    weights = H.sum(axis=0)
    assert np.all(weights % 2 == 1), "every H column must have odd weight"
    cols = [tuple(H[:, j]) for j in range(H.shape[1])]
    assert len(set(cols)) == len(cols), "H columns must be distinct"


def test_secded_64_encode_decode_roundtrip_no_error():
    rng = np.random.default_rng(10)
    for _ in range(10):
        data = rng.integers(0, 2, size=SECDED_64.n_data)
        cw = SECDED_64.encode(data)
        assert cw.shape == (SECDED_64.n_total,)
        assert np.array_equal(cw[: SECDED_64.n_data], data)
        result = SECDED_64.decode(cw, true_error_mask=np.zeros(SECDED_64.n_total, dtype=int))
        assert result.outcome == "clean"


def test_secded_64_all_single_errors_are_corrected():
    rng = np.random.default_rng(11)
    data = rng.integers(0, 2, size=SECDED_64.n_data)
    cw = SECDED_64.encode(data)
    for pos in range(SECDED_64.n_total):
        flipped = cw.copy()
        flipped[pos] ^= 1
        mask = np.zeros(SECDED_64.n_total, dtype=int)
        mask[pos] = 1
        result = SECDED_64.decode(flipped, true_error_mask=mask)
        assert result.outcome == "corrected", f"bit {pos} not corrected"
        assert np.array_equal(result.corrected_data, data), f"bit {pos} wrong data after correction"


def test_secded_64_sample_double_errors_detected_not_silently_miscorrected():
    rng = np.random.default_rng(12)
    data = rng.integers(0, 2, size=SECDED_64.n_data)
    cw = SECDED_64.encode(data)
    pairs = list(itertools.combinations(range(SECDED_64.n_total), 2))
    sample = rng.choice(len(pairs), size=200, replace=False)
    for idx in sample:
        p0, p1 = pairs[idx]
        flipped = cw.copy()
        flipped[p0] ^= 1
        flipped[p1] ^= 1
        mask = np.zeros(SECDED_64.n_total, dtype=int)
        mask[p0] = 1
        mask[p1] = 1
        result = SECDED_64.decode(flipped, true_error_mask=mask)
        assert result.outcome == "detected_uncorrectable", (
            f"double error at {p0},{p1} gave outcome {result.outcome}, expected detected_uncorrectable"
        )
