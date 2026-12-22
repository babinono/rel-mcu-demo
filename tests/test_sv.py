"""Cross-checks against the SystemVerilog hardware tier (sv/). These tests
are skipped entirely if no Verilog simulator (iverilog) is installed, so the
rest of the Python test suite never depends on having one.
"""
from __future__ import annotations

import shutil

import pytest

pytestmark = pytest.mark.skipif(
    shutil.which("iverilog") is None and shutil.which("verilator") is None,
    reason="no Verilog simulator (iverilog/verilator) found",
)


def test_ecc_sv_equivalence():
    from scripts.compare_sv import ecc_equivalence

    result = ecc_equivalence(n_cases=2000)
    assert result["pass"], f"{result['n_mismatches']} SV/Python ECC mismatches: {result['mismatches']}"


def test_interleave_sv_equivalence():
    """sram_array_rnm.sv's generate-loop physical-column assignment must
    match mcu.interleave.InterleaveMap exactly, at the array's default
    geometry -- this is the only thing standing between "the comments say
    they match" and an actually-verified claim."""
    from scripts.compare_sv import interleave_equivalence

    result = interleave_equivalence()
    assert result["n_checked"] == 4 * 39, f"expected 156 (word,bit) pairs, got {result['n_checked']}"
    assert result["pass"], f"{result['n_mismatches']} SV/Python interleave mismatches: {result['mismatches']}"


def test_cell_qcrit_sweep_runs():
    """Doesn't assert a specific match (the RNM cell's dynamics are
    independent illustrative parameters, not tuned to match the Python
    Qcrit) -- just that the sweep runs and produces a monotonic flip
    boundary (no-flip below, flip above, at least within the swept range)."""
    from scripts.compare_sv import cell_qcrit_sweep

    result = cell_qcrit_sweep()
    upsets = [u for _, u in result["sweep"]]
    # Once it starts flipping, every higher charge should also flip it.
    first_flip = next((i for i, u in enumerate(upsets) if u), None)
    if first_flip is not None:
        assert all(u for u in upsets[first_flip:]), "non-monotonic flip boundary in Qcrit sweep"


def test_macro_agreement_runs():
    """Doesn't assert full agreement: the SV cell's effective Qcrit is
    independent of (and currently much higher than) the Python model's
    default Qcrit (see test_cell_qcrit_sweep_runs), so most Python-predicted
    upsets from this event file are expected to NOT flip the SV cell. This
    just checks the cross-check machinery itself runs end to end and that
    every mismatch is attributable to that already-known gap (i.e. nothing
    SV calls upset that Python didn't -- that direction would indicate a
    real bug, not a sensitivity mismatch)."""
    from scripts.compare_sv import macro_agreement, run_macro_sim

    run_macro_sim()
    result = macro_agreement()
    assert result["n_python_upsets"] > 0, "event file produced no Python-predicted upsets to compare"
    assert not result["only_sv"], (
        f"SV reported upsets Python did not: {result['only_sv']} "
        "-- this direction is NOT explained by the known Qcrit gap and would indicate a real bug"
    )
