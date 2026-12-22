"""Cross-checks between the Python model and the SystemVerilog hardware tier.

Three independent checks, each runnable on its own:
  ecc_equivalence()  -- SV Hsiao decoder vs mcu.ecc.decode(), 2000 random cases
  cell_qcrit_sweep() -- SV rnm_cell's effective Qcrit vs the Python Qcrit param
  macro_agreement()  -- SV macro's per-cell upsets vs the Python attention
                        model, replaying the same event file

All three need a Verilog simulator (Icarus Verilog, `iverilog`); each raises
RuntimeError with a clear message if none is found. See sv/README via the
main README's "Hardware tier" section for what is/isn't synthesizable.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SV_DIR = ROOT / "sv"
WORK_DIR = SV_DIR / "work"

sys.path.insert(0, str(ROOT))
from mcu.config import load_config  # noqa: E402
from mcu.ecc import N_DATA, N_TOTAL, decode, encode  # noqa: E402
from mcu.interleave import InterleaveMap  # noqa: E402


def find_simulator() -> tuple[str, str]:
    """Returns (kind, version_string). Raises RuntimeError if none found."""
    iverilog = shutil.which("iverilog")
    if iverilog:
        out = subprocess.run([iverilog, "-V"], capture_output=True, text=True).stdout
        version = out.splitlines()[0] if out else "iverilog (version unknown)"
        return "iverilog", version
    verilator = shutil.which("verilator")
    if verilator:
        out = subprocess.run([verilator, "--version"], capture_output=True, text=True).stdout
        return "verilator", out.strip() or "verilator (version unknown)"
    raise RuntimeError("no Verilog simulator found (looked for iverilog, verilator)")


def _run_iverilog(sources: list[str], out_name: str, extra_args: list[str] | None = None) -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    out_path = WORK_DIR / out_name
    cmd = ["iverilog", "-g2012", f"-I{SV_DIR}", "-o", str(out_path)] + (extra_args or []) + sources
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    if r.returncode != 0:
        raise RuntimeError(f"iverilog failed:\n{r.stdout}\n{r.stderr}")
    r = subprocess.run(["vvp", str(out_path)], capture_output=True, text=True, cwd=ROOT)
    if r.returncode != 0:
        raise RuntimeError(f"vvp failed:\n{r.stdout}\n{r.stderr}")


def _ensure_h_matrix() -> None:
    """Regenerate sv/h_matrix.svh from mcu.ecc.build_h_matrix() if it's
    missing or possibly stale. Needed on a fresh checkout: nothing else in
    this module (or `make test`) runs `scripts/gen_h_matrix_sv.py`
    otherwise, so ecc_hsiao_39_32.sv's `include "h_matrix.svh"` would fail
    to compile the first time any of these functions run."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import gen_h_matrix_sv
    gen_h_matrix_sv.main()


def ecc_equivalence(n_cases: int = 2000, seed: int = 12345) -> dict:
    """2000 random codewords with 0, 1 or 2 bit errors each; compare the SV
    decoder's clean/corrected/detected_uncorrectable call against
    mcu.ecc.decode()'s decoder_says for the same received word."""
    kind, version = find_simulator()
    if kind != "iverilog":
        raise RuntimeError(f"ecc_equivalence currently only drives iverilog (found {kind})")
    _ensure_h_matrix()

    rng = np.random.default_rng(seed)
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    python_outcomes = []
    lines = []
    for i in range(n_cases):
        data = rng.integers(0, 2, size=N_DATA)
        codeword = encode(data)
        n_err = i % 3  # cycle through 0, 1, 2 errors evenly
        err_positions = rng.choice(N_TOTAL, size=n_err, replace=False)
        received = codeword.copy()
        received[err_positions] ^= 1

        result = decode(received)
        python_outcomes.append(result.outcome)  # clean | corrected | detected_uncorrectable

        bitstring = "".join(str(b) for b in received[::-1])  # MSB (bit38) first
        lines.append(bitstring)

    (WORK_DIR / "ecc_test_vectors.txt").write_text("\n".join(lines) + "\n")

    _run_iverilog(
        [str(SV_DIR / "tb_ecc_equiv.sv"), str(SV_DIR / "ecc_hsiao_39_32.sv")],
        "tb_ecc_equiv",
    )

    results_path = WORK_DIR / "ecc_test_results.txt"
    sv_lines = results_path.read_text().strip().splitlines()
    if len(sv_lines) != n_cases:
        raise RuntimeError(
            f"expected {n_cases} SV results, got {len(sv_lines)} -- testbench/vector mismatch"
        )

    mismatches = []
    for i, (py_outcome, sv_line) in enumerate(zip(python_outcomes, sv_lines)):
        single_corr, double_det = (int(x) for x in sv_line.split())
        if single_corr:
            sv_outcome = "corrected"
        elif double_det:
            sv_outcome = "detected_uncorrectable"
        else:
            sv_outcome = "clean"
        if sv_outcome != py_outcome:
            mismatches.append((i, py_outcome, sv_outcome))

    return {
        "simulator": kind,
        "version": version,
        "n_cases": n_cases,
        "n_mismatches": len(mismatches),
        "mismatches": mismatches[:20],
        "pass": len(mismatches) == 0,
    }


def interleave_equivalence() -> dict:
    """Confirms sram_array_rnm.sv's generate-loop physical-column assignment
    actually matches mcu.interleave.InterleaveMap, at the SV array's default
    geometry (WORDS_PER_ROW=4, COLS_PER_WORD=39, INTERLEAVE=4). Reads the
    real elaborated RTL's COL localparams via tb_interleave_dump.sv's
    hierarchical references -- not a second copy of the formula, but a read
    of what the instantiated hardware actually computed."""
    kind, version = find_simulator()
    if kind != "iverilog":
        raise RuntimeError(f"interleave_equivalence currently only drives iverilog (found {kind})")

    WPR, CPW, INTERLEAVE = 4, 39, 4
    imap = InterleaveMap(words_per_row=WPR, cols_per_word=CPW, degree=INTERLEAVE)

    out_path = WORK_DIR / "tb_interleave_dump"
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        "iverilog", "-g2012", f"-I{SV_DIR}", "-o", str(out_path),
        "sv/tb_interleave_dump.sv", "sv/sram_array_rnm.sv", "sv/rnm_cell.sv",
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    if r.returncode != 0:
        raise RuntimeError(f"iverilog failed:\n{r.stdout}\n{r.stderr}")
    r = subprocess.run(["vvp", str(out_path)], capture_output=True, text=True, cwd=ROOT)
    if r.returncode != 0:
        raise RuntimeError(f"vvp failed:\n{r.stdout}\n{r.stderr}")

    mismatches = []
    n_checked = 0
    for line in r.stdout.splitlines():
        if not line.startswith("COL "):
            continue
        _, w_s, b_s, col_s = line.split()
        w, b, sv_col = int(w_s), int(b_s), int(col_s)
        py_col = imap.physical_col(w, b)
        n_checked += 1
        if sv_col != py_col:
            mismatches.append((w, b, py_col, sv_col))

    return {
        "simulator": kind,
        "version": version,
        "n_checked": n_checked,
        "n_mismatches": len(mismatches),
        "mismatches": mismatches[:20],
        "pass": n_checked > 0 and len(mismatches) == 0,
    }


def cell_qcrit_sweep(
    charges_fC: list[float] | None = None, seed: int = 777
) -> dict:
    """Sweep injected charge on a single rnm_cell (previously written with
    data=1, so the sensitive node starts HIGH) and find the SV model's
    effective Qcrit (lowest swept charge that flips the cell), compared to
    the Python model's Qcrit parameter (config.yaml qcrit.default_fC)."""
    kind, version = find_simulator()
    if kind != "iverilog":
        raise RuntimeError(f"cell_qcrit_sweep currently only drives iverilog (found {kind})")

    cfg = load_config()
    if charges_fC is None:
        # The SV cell's dynamics (C_NODE_FF, GM, I_SAT -- independent
        # illustrative parameters from rnm_cell.sv) are not tuned to match
        # the Python Qcrit, so its effective threshold lands well above the
        # Python default (~11 fC vs 1.0 fC at the defaults in this repo,
        # confirmed by manual search). Sweep wide enough to bracket that.
        charges_fC = sorted({round(f, 4) for f in np.linspace(0.5, 20.0, 40)})

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    (WORK_DIR / "qcrit_sweep_input.txt").write_text(
        "\n".join(f"{q:.6f}" for q in charges_fC) + "\n"
    )

    _run_iverilog(
        [str(SV_DIR / "tb_cell_qcrit.sv"), str(SV_DIR / "rnm_cell.sv")],
        "tb_cell_qcrit",
    )

    results_path = WORK_DIR / "qcrit_sweep_results.txt"
    rows = []
    for line in results_path.read_text().strip().splitlines():
        q_str, upset_str = line.split()
        rows.append((float(q_str), int(upset_str)))

    sv_qcrit = None
    for q, upset in rows:
        if upset:
            sv_qcrit = q
            break

    python_qcrit = cfg["qcrit"]["default_fC"]
    diff = None if sv_qcrit is None else sv_qcrit - python_qcrit
    rel_diff = None if sv_qcrit is None else diff / python_qcrit

    return {
        "simulator": kind,
        "version": version,
        "sweep": rows,
        "sv_effective_qcrit_fC": sv_qcrit,
        "python_qcrit_fC": python_qcrit,
        "diff_fC": diff,
        "rel_diff": rel_diff,
    }


def run_macro_sim() -> None:
    """Regenerates the event file (scripts/export_events_for_sv.py) and runs
    tb_macro, so macro_agreement() has fresh sv/work/macro_results.txt,
    sv/work/python_upsets.txt and sv/work/events.txt to compare."""
    find_simulator()
    _ensure_h_matrix()
    sys.path.insert(0, str(ROOT / "scripts"))
    import export_events_for_sv
    export_events_for_sv.main()

    _run_iverilog(
        [
            "sv/tb_macro.sv", "sv/sram_macro_top.sv", "sv/sram_array_rnm.sv",
            "sv/rnm_cell.sv", "sv/ecc_hsiao_39_32.sv", "sv/scrubber.sv",
        ],
        "tb_macro",
    )


def macro_agreement(event_file: str | Path | None = None, python_upsets_file: str | Path | None = None) -> dict:
    """Compare SV macro per-cell upsets (from tb_macro's results file) against
    the Python attention-model prediction for the same event file (produced
    by scripts/export_events_for_sv.py alongside the event file). Call
    run_macro_sim() first (or pass already-generated file paths)."""
    results_path = WORK_DIR / "macro_results.txt"
    if not results_path.exists():
        raise RuntimeError(
            f"{results_path} not found -- call run_macro_sim() first"
        )
    if python_upsets_file is None:
        python_upsets_file = WORK_DIR / "python_upsets.txt"

    sv_upsets = set()
    for line in results_path.read_text().strip().splitlines():
        if not line.startswith("UPSET"):
            continue
        _, row, col = line.split()
        sv_upsets.add((int(row), int(col)))

    python_upsets = set()
    for line in Path(python_upsets_file).read_text().strip().splitlines():
        row, col = line.split()
        python_upsets.add((int(row), int(col)))

    only_sv = sorted(sv_upsets - python_upsets)
    only_python = sorted(python_upsets - sv_upsets)
    agree = sv_upsets & python_upsets

    return {
        "n_sv_upsets": len(sv_upsets),
        "n_python_upsets": len(python_upsets),
        "n_agree": len(agree),
        "only_sv": only_sv,
        "only_python": only_python,
        "pass": not only_sv and not only_python,
    }


if __name__ == "__main__":
    print("=== ECC equivalence ===")
    r = ecc_equivalence()
    print(f"simulator: {r['version']}")
    print(f"{r['n_cases']} cases, {r['n_mismatches']} mismatches, pass={r['pass']}")
    if r["mismatches"]:
        print("first mismatches:", r["mismatches"])

    print("\n=== Interleave map equivalence ===")
    r = interleave_equivalence()
    print(f"{r['n_checked']} (word, bit) pairs, {r['n_mismatches']} mismatches, pass={r['pass']}")
    if r["mismatches"]:
        print("first mismatches:", r["mismatches"])

    print("\n=== Cell Qcrit sweep ===")
    r = cell_qcrit_sweep()
    print(f"SV effective Qcrit: {r['sv_effective_qcrit_fC']} fC")
    print(f"Python Qcrit:       {r['python_qcrit_fC']} fC")
    print(f"diff: {r['diff_fC']} fC ({r['rel_diff']:+.1%})" if r["diff_fC"] is not None else "diff: n/a")

    print("\n=== Macro agreement ===")
    run_macro_sim()
    r = macro_agreement()
    print(f"Python-predicted upsets: {r['n_python_upsets']}  SV upsets: {r['n_sv_upsets']}  agree: {r['n_agree']}")
    if r["only_python"]:
        print(f"only Python (not seen in SV, expected given the Qcrit gap above): {r['only_python']}")
    if r["only_sv"]:
        print(f"only SV (NOT explained by the Qcrit gap -- investigate): {r['only_sv']}")
