# rel-mcu-demo

A small, weekend-scope proof-of-concept for radiation-effects (SEE) discussion.
It is a **demonstration of a modeling pattern**, not a validated single-event
tool: every numeric parameter in this repository is **illustrative, not
calibrated** against any measured device, process, TCAD/SPICE simulation, or
published dataset. Do not use any value here for design or qualification.

## The idea

A particle track deposits charge along its path through an SRAM array. Each
cell has an "attention head": the cell's sensitive-node position is the
**query**, discretized track segments (position + charge per unit length) are
the **keys**, and a hand-written physical kernel (Gaussian in lateral
distance, cut off at a fixed radius, plus a small well-funneling term) gives
the weight -- i.e. how much charge each segment delivers to that cell. This
is the same *mathematical pattern* as attention (query, keys, a
distance-weighted kernel), applied to a fixed physics formula.

**This is NOT a trained neural network.** There are no learned weights, no
training data, and no gradient descent anywhere in this repository. "Attention
head" here means "physics-weighted kernel attention" -- see
[`mcu/attention.py`](mcu/attention.py) for the exact formula.

Charge above `Qcrit` flips a bit. Flipped bits are mapped through an
interleave pattern and scored with a Hsiao SECDED(39,32) ECC code. The demo
shows two things:

1. **Correlated multi-cell upsets change the ECC verdict** versus a baseline
   that assumes bit flips are independent, and **interleaving changes the
   gap** between the two.
2. **Sparse attention** (a spatial hash restricted to nearby cells) gives the
   same charge as **dense attention** (every cell against every track
   segment) to within floating-point precision, at a small fraction of the
   cost.

## Stack

Python 3.10+ (developed and tested on 3.12), numpy, plotly, streamlit,
pyyaml, pytest. A `venv` + `requirements.txt`; a `Makefile` with `setup`,
`test`, `demo`.

## Layout

```
rel-mcu-demo/
  README.md, requirements.txt, Makefile, config.yaml
  mcu/tracks.py      # synthetic alpha/neutron tracks + JSON load/save (ray-tracer adapter format)
  mcu/array.py       # geometry, well segments, spatial hash
  mcu/attention.py   # sparse + dense attention heads
  mcu/ecc.py         # Hsiao SECDED (39,32) + classification
  mcu/interleave.py  # bit interleave maps
  mcu/campaign.py    # Monte Carlo + independent baseline
  app.py             # Streamlit app
  tests/
  scripts/gen_h_matrix_sv.py       # generates sv/h_matrix.svh from mcu/ecc.py's H matrix
  scripts/export_events_for_sv.py  # exports a strike-event file for sv/tb_macro.sv from the Python attention pipeline
  scripts/compare_sv.py            # SV/Python cross-checks (ECC equivalence, Qcrit sweep, macro agreement)
  sv/                # SystemVerilog hardware tier -- see "Hardware tier" below
```

## Running it

```bash
make setup
```

```bash
make test
```

```bash
make demo
```

`make demo` starts the Streamlit app (prints a local URL, typically
`http://localhost:8501`).

## What the model actually does

Units throughout: micrometers (um), femtocoulombs (fC), picoseconds (ps). All
default parameter values live in [`config.yaml`](config.yaml), each commented
`illustrative`, and are also listed in the app's "Assumptions & roadmap" tab.

- **Array**: 32 rows x 312 columns (8 words of 39 bits/row). Cell pitch 1.0 um
  (x, along columns) x 0.5 um (y, along rows). **Simplification**: each cell
  is represented by a single sensitive-node point at the cell's geometric
  center (a real SRAM cell has several diffusion nodes at different offsets;
  see [`mcu/array.py`](mcu/array.py) docstring).
- **Well stripes** run along columns, split into segments by taps every
  `tap_spacing_rows` rows (default 16).
- **Collection depth** 1.0 um: only charge deposited at z in [0, 1] um
  counts; the rest is dropped, not weighted down.
- **Track JSON format** (the integration point for an external ray tracer):

  ```json
  {
    "event_id": "evt-0001",
    "species": "alpha",
    "segments": [
      {"p0_um": [x, y, z], "p1_um": [x, y, z], "dqdx_fC_per_um": 7.3}
    ]
  }
  ```

  Coordinates are in the array's local frame (x along columns, y along rows,
  z = depth into silicon). Multiple segments can share one `event_id` (e.g. a
  neutron recoil vertex with several secondaries). Loaded and validated by
  `mcu.tracks.load_tracks` -- any tool (e.g. a Geant4/MRED-style ray tracer)
  emitting this schema can replace the synthetic generators below.
- **Synthetic alpha**: one straight track from a random surface point, random
  downward direction, dQ/dx rising ~linearly along its ~20 um range (a
  simple Bragg-*like* profile -- explicitly not a simulated Bragg curve).
- **Synthetic neutron**: a recoil vertex at shallow depth with 2-3
  secondaries radiating in random directions, each a straight sub-track with
  its own random dQ/dx.
- Segments are discretized in 0.05 um steps before the attention kernel is
  applied.
- **Attention kernel**:
  `Q_i = sum_k dqdx_k * ds * eta * exp(-r_perp^2 / (2*lambda^2))` plus a well
  term `beta * Q_segment_total * exp(-d / well_decay_um)` for cells sharing
  the struck well segment. See [`mcu/attention.py`](mcu/attention.py) for the
  full derivation and the exact cutoff behavior that makes sparse and dense
  agree exactly (both truncate the Gaussian at the same radius; the cutoff is
  part of the model's definition, not an approximation sparse introduces).
- **Sparse vs. dense**: sparse uses a spatial hash with cutoff `4*lambda`;
  dense evaluates every cell against every track segment. Both are timed and
  their cell-step evaluation counts recorded in the app and in
  `tests/test_attention.py` (equal to within `1e-9` fC).
- **Upset**: `Q_i > Qcrit` (default 1.0 fC, UI slider 0.5-10 fC).
- **Illustrative current pulse**: a generic double-exponential pulse
  (tr=5 ps, tf=150 ps) is shown for the most-hit cell in the single-event
  tab, for display only. **A full model would use the bias-dependent
  single-event current model of Kauppila et al.; that model is explicitly
  NOT implemented here.**

### Why Qcrit and a few other defaults were tuned down

The brief asked for defaults where alpha events are mostly single-bit and
neutron events often flip 2-8 bits. A first pass (`Qcrit` 2.0 fC, `lambda`
0.5 um, `beta` 0.02, neutron secondaries up to 4 with range up to 5 um and
dQ/dx up to 110 fC/um) failed on both counts on a trial campaign: alphas
almost never exceeded Qcrit (the kernel was too spread out relative to the
charge an alpha track deposits within the 1 um collection depth), and
neutron events were wildly over-dispersed (mean ~12.6 flipped bits/event, up
to 47) because the well term could flood an entire 16-row tap block. The
values now in `config.yaml` (`Qcrit` 1.0 fC, `lambda` 0.3 um, `beta` 0.001,
neutron secondaries capped at 3 with range up to 2 um and dQ/dx up to 22
fC/um) are the result of a small manual search; see the comments in
`config.yaml` for the exact trial numbers. They remain illustrative, not
calibrated.

## ECC + interleave

- **Interleave degree** `d` in `{1, 2, 4, 8}`: within a row, adjacent bits of
  the same logical word sit `d` physical columns apart (words are grouped
  into chunks of `d`; see [`mcu/interleave.py`](mcu/interleave.py)). Tested
  for bijection and exact spacing at every supported degree.
- **Hsiao SECDED(39,32)**: 32 data bits + 7 check bits, built from a
  parity-check matrix whose columns are all distinct and odd-weight (one
  unit-vector column per check bit, 32 distinct weight-3 columns for the
  data bits). Hsiao's theorem then guarantees single-error-correct /
  double-error-detect directly from the syndrome's weight -- no separate
  overall-parity trick needed. Words are classified as `clean` / `corrected`
  / `detected_uncorrectable` / `silent_miscorrection` (the last only possible
  for 3+ simultaneous bit errors in one word; Hsiao's theorem guarantees a
  true double-bit error is *always* `detected_uncorrectable`, never silently
  miscorrected -- this is asserted directly in `tests/test_ecc.py`). See
  [`mcu/ecc.py`](mcu/ecc.py) for the full derivation; this is a from-scratch
  construction, not a reproduction of any specific vendor's or paper's
  H-matrix.

## Interactive tabs: Click-to-strike and Bit-pattern injection

Two tabs beyond the original three, added after a first review of the demo:

**Click-to-strike** -- pick a row/column on the array, species (alpha or
neutron), angle/azimuth (alpha) or recoil vertex depth (neutron), and an
energy scale, then press Fire. It runs the exact same `manual_alpha_track` /
`manual_neutron_track` -> `sparse_attention` -> ECC pipeline as the Single
event and Monte Carlo tabs, just with a user-chosen location and parameters
instead of a random seed. This is for answering "what happens if it hits
here, at this angle" live, interactively, instead of describing it.

Implementation note: a mouse click on the heatmap (Plotly's
`on_select="rerun"` point-selection, as documented at
https://docs.streamlit.io/develop/api-reference/charts/st.plotly_chart) was
the original plan, but it does not reliably report selected points back to
Streamlit in the installed version (`streamlit>=1.35`, pinned in
`requirements.txt`) -- verified against Streamlit's *own* click-selection
example from its docs, not just this app's chart: a box-drag selection
registers the box's coordinates but the `points`/`point_indices` the
selection should contain come back empty every time. Row/column sliders are
used instead, with a live preview marker on the array showing exactly where
that location is, so the feature works the same way for the audience
(choose a spot, fire, see the result) without depending on a flaky
third-party interaction.

**Bit-pattern injection** -- choose a pattern (1 bit / 2 adjacent bits / 3 in
a row / 2x2 block), an anchor location, and an orientation, and the tab
flips exactly those physical cells (no physics at all -- `mcu/patterns.py`
just computes the (row, col) list) and classifies the resulting ECC words at
every interleave degree. This deliberately bypasses the attention/charge
model so that "does the ECC decode this footprint correctly" can be checked
independently of "does the physics produce this footprint" -- a distinction
worth keeping visible for an ECC-literate audience. For example, "3 in a
row" at interleave degree 1 lands all three bits in one word
(`detected_uncorrectable`); at degree 4 the same three bits land in three
different words, each with a single correctable error.

## Campaign

Default 5,000 events (mixed alpha/neutron), one master seed, numpy
`SeedSequence` spawned into independent per-event child sequences (two per
event: one for track generation, one for the independent baseline) -- no
global RNG state anywhere. Multi-cell upsets are classified by `event_id`.
The independent baseline flips the same total number of bits as the
track-driven run, but places them uniformly at random across the whole
array, ignoring the physical correlation structure. Runs in well under a
minute (see numbers below); `tests/test_campaign.py` enforces both the
`total_bits_flipped` equality and the under-a-minute requirement.

## Actual campaign numbers (5,000 events, default config, seed 20260101)

```
Multiplicity (cells flipped per event):
  alpha   (n=2451): 64.1% zero, 34.7% single-bit, 1.2% multi-bit
  neutron (n=2549): 31.1% zero, 7.7% single-bit, 61.2% in 2-8 bits, 0.0% above 8 bits (max 9)

Total bits flipped: 6,380 track-driven, 6,380 independent baseline (equal by construction)

Uncorrectable ECC words (of 5,000 events) at each interleave degree:
  degree | track-driven | track events w/ uncorrectable | baseline | baseline events w/ uncorrectable
       1 |          979 |                            657 |       33 |                               33
       2 |           59 |                             49 |       24 |                               24
       4 |            0 |                              0 |       33 |                               33
       8 |            0 |                              0 |       35 |                               35

Wall time: ~9.6 s for the full 5,000-event campaign.
Sparse vs. dense (one representative event): sparse touched ~434x fewer
cell-step pairs than dense, with a max charge difference of ~9e-16 fC
(test tolerance: 1e-9 fC).
```

**This is the headline result**: at degree 1 (no interleaving), the
track-driven correlated upsets produce ~30x more uncorrectable ECC words than
the independent-flip baseline predicts (979 vs. 33), because correlated
multi-cell upsets concentrate several flipped bits in the *same* ECC word far
more often than independent random flips do. By degree 4, interleaving has
spread those correlated flips across different words enough that the
track-driven uncorrectable count drops to **zero**, while the baseline
(which was never structured by word in the first place) stays roughly flat
around ~33. The gap, and how interleaving closes it, is exactly the thing an
independent-bit-flip reliability model misses.

Run `make demo` and the "Monte Carlo" tab to reproduce this with any seed or
Qcrit, or re-run the numbers yourself:

```bash
.venv/bin/python -c "
from mcu.campaign import run_campaign
from mcu.config import load_config
r = run_campaign(load_config())
print(r.n_events, r.wall_time_s)
for d in sorted(r.track_tallies):
    print(d, r.track_tallies[d].uncorrectable_words, r.baseline_tallies[d].uncorrectable_words)
"
```

## Hardware tier (SystemVerilog)

A separate, cross-checked hardware tier under [`sv/`](sv/), built as a
stretch goal on top of the Python model above. **It is not required for
anything else in this repo** -- the Python model, campaign, and app tabs
above are complete and self-contained without it.

Simulator used: **Icarus Verilog 13.0** (`iverilog -g2012`), the only
Verilog simulator found on the machine this was built on (no Verilator, no
Yosys). `$exp` is supported natively by this Icarus version, so no
exponential-approximation fallback was needed. Real-valued `$dumpvars`/VCD
dumping also works natively.

### Synthesizable RTL vs. behavioral model

| File | Kind | Notes |
|---|---|---|
| [`sv/ecc_hsiao_39_32.sv`](sv/ecc_hsiao_39_32.sv) | **Synthesizable RTL** | Combinational Hsiao SECDED(39,32) encoder/decoder. Uses the SAME H matrix as `mcu/ecc.py`, via an auto-generated include (`sv/h_matrix.svh`, from `scripts/gen_h_matrix_sv.py`) -- they cannot diverge. |
| [`sv/scrubber.sv`](sv/scrubber.sv) | **Synthesizable RTL** | Row-walking FSM: read row -> decode 4 words -> write back corrected codewords if any single errors -> count `words_corrected`/`words_uncorrectable`. No latches. |
| [`sv/sram_array_rnm.sv`](sv/sram_array_rnm.sv) | Structural (instantiates the behavioral cell) | ROWS x COLS array of `rnm_cell`, implementing the same physical<->logical interleave map as `mcu/interleave.py`. |
| [`sv/sram_macro_top.sv`](sv/sram_macro_top.sv) | Structural | Wraps the array + ECC (on the read/write path) + scrubber behind a simple word-level port. Documents its own bus-arbitration simplification (external write always wins the array port; a caller running the scrubber concurrently with writes must check `scrub_req_out` before issuing a write, or risk the scrubber corrupting the wrong row -- `tb_macro.sv` does this). |
| [`sv/rnm_cell.sv`](sv/rnm_cell.sv) | **Behavioral, NOT synthesizable** | Two `real`-valued nodes (q, qb) with capacitance, a cross-coupled restoring current, and a double-exponential injected current (tr=5ps, tf=150ps). A crude stand-in for bias dependence -- **not** a SPICE/TCAD-accurate transistor model, and its illustrative parameters (`C_NODE_FF`, `GM`, `I_SAT`) are independent of the Python model's `Qcrit` (see the mismatch below). |

### Running it

```bash
make -C sv sim
```

Regenerates `sv/h_matrix.svh` and the strike-event file, then runs
`tb_macro.sv` (writes `sv/work/macro_results.txt` and a VCD of the most-hit
cell's q/qb).

```bash
make -C sv synth
```

Runs Yosys synthesis on the synthesizable-only subset (`ecc_hsiao_39_32`,
`scrubber`), reporting generic-gate cell counts. **Yosys was not installed
on the machine this was built on**, so this target was only verified to
skip cleanly (exit 0, no files written) -- it has not actually been run
against real Yosys output.

The Streamlit app's "Hardware (SystemVerilog)" tab runs the same
cross-checks (`scripts/compare_sv.py`) and displays them, with a "Run SV
simulation" button to re-run live.

### Cross-checks and actual numbers

- **ECC equivalence**: 2,000 random codewords (0/1/2-bit errors) through
  both the SV decoder and `mcu.ecc.decode()`. **Result: 2,000/2,000 match,
  0 mismatches.**
- **Interleave map equivalence**: reads `sram_array_rnm.sv`'s actual
  elaborated physical-column assignment (via hierarchical reference into
  the generate-loop instances, not a second copy of the formula) for every
  (word, bit) pair at its default geometry, and compares it to
  `mcu.interleave.InterleaveMap`. **Result: 156/156 match, 0 mismatches.**
- **Cell Qcrit sweep**: a charge sweep on a single `rnm_cell`, comparing its
  flip/no-flip decision to the Python model's `Qcrit`. **Result: SV
  effective Qcrit ~= 11.5 fC vs. the Python default of 1.0 fC (~10.5x,
  +1050%).** These are two independent, uncalibrated parameter sets that
  were never tuned to agree, and this repo does not force them to. **To
  bring them closer, the parameters to recalibrate are `C_NODE_FF` and/or
  `I_SAT` in `rnm_cell.sv`** (lower capacitance and/or a weaker restoring
  current both lower the effective threshold).
- **Macro agreement**: replays the same strike-event file (from
  `scripts/export_events_for_sv.py`, run against an 8x156 array) through
  the full macro in `tb_macro.sv`, and compares per-cell upsets to the
  Python prediction. **Result: Python predicts 24 upset cells; the SV macro
  reports 0**, because every single replayed event's charge (max ~5.5 fC in
  this run) is below the SV cell's ~11.5 fC effective threshold -- fully
  explained by the Qcrit mismatch above, not a separate bug. (The direction
  that *would* indicate a real bug -- SV reporting an upset Python did not
  predict -- did not occur.)

### Known Icarus-specific quirks (not functional bugs)

- Icarus does not support unpacked-array localparams, so `h_matrix.svh`
  uses a flat packed vector + a part-select helper function instead of an
  array.
- `ecc_hsiao_39_32.sv`'s `always_comb` blocks produce non-fatal "sorry:
  constant selects in always_* processes are not fully supported" messages
  from Icarus (overly broad sensitivity list, not an elaboration error);
  simulation results are unaffected (confirmed by the 2,000/2,000 ECC
  equivalence match above).
- `rnm_cell.sv`'s event-driven "kick" mechanism (fixed 1ps integration step
  only while a pulse is active or settling) will silently miss a second
  injection that arrives while the first is still settling (`SETTLE_PS` =
  3000 ps); `scripts/export_events_for_sv.py` spaces replayed events 5000 ps
  apart specifically to avoid this.

## Limitations (see also the app's "Assumptions & roadmap" tab)

- Every physical parameter is illustrative, not calibrated against any real
  device, process, TCAD/SPICE run, or measured dataset.
- One sensitive node per cell (no multi-node cell model).
- The attention kernel is a hand-written Gaussian + well term, not derived
  from or validated against any charge-sharing simulation.
- The current-pulse plot is a generic double-exponential shape for display
  only; the bias-dependent single-event current model of Kauppila et al. is
  explicitly **not** implemented.
- Synthetic alpha/neutron tracks are simple geometric/statistical stand-ins,
  not Geant4/MRED-style transport simulation output (though the track JSON
  format is designed so that real ray-tracer output can be substituted
  directly -- see `mcu/tracks.py`).
- The well-funneling term and interleave scheme are simplified,
  illustrative constructions chosen for clarity and testability, not
  reproductions of a specific fab's layout.
- Array size (32x312 cells) is small relative to a real part.

## Roadmap

- Plug in real ray-tracer output via the track JSON format, in place of the
  synthetic alpha/neutron generators.
- Bias-dependent single-event current pulse model (Kauppila et al.-style).
- SPICE/TCAD calibration of the attention kernel's lambda/eta/beta.
- SystemVerilog real-number cell models are now built (see "Hardware tier"
  above) -- next: calibrate `rnm_cell.sv`'s `C_NODE_FF`/`I_SAT` so its
  effective Qcrit matches the Python model's (currently off by ~10x).
- Yosys synthesis of the ECC/scrubber RTL (the `make -C sv synth` target
  exists and skips cleanly without Yosys, but hasn't been run against real
  Yosys output).
- Larger arrays, realistic floorplans.
- Stronger/alternate ECC for comparison against the Hsiao SECDED(39,32) used
  here.
