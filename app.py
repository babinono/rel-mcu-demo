"""Streamlit demo app for rel-mcu-demo.

ALL physical parameters in this app are illustrative, not calibrated against
any measured device, process, or dataset. See the "Assumptions & roadmap"
tab for the full parameter table and the track JSON integration format.

The per-cell "attention head" used throughout this app is a hand-written,
physics-weighted distance kernel (query = cell position, keys = track
segments, kernel = Gaussian-in-distance charge sharing). It is NOT a
trained neural network and has no learned weights.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from mcu.array import ArrayGeometry, SpatialHash
from mcu.attention import dense_attention, sparse_attention
from mcu.campaign import (
    independent_baseline_positions,
    run_campaign,
    run_one_event,
    score_positions,
)
from mcu.config import load_config
from mcu.ecc import SECDED_64, classify_error_mask
from mcu.interleave import InterleaveMap
from mcu.patterns import PATTERN_CHOICES, PATTERN_LABELS, bit_pattern_positions, pattern_extent
from mcu.tracks import (
    discretize_segments,
    manual_alpha_track,
    manual_neutron_track,
    synthetic_alpha,
    synthetic_neutron,
)

st.set_page_config(page_title="rel-mcu-demo", layout="wide")

CFG = load_config()

# Colors: fixed categorical assignment, used consistently across tabs.
COLOR_TRACK = "#2563eb"      # blue: track-driven / correlated
COLOR_BASELINE = "#f59e0b"   # amber: independent baseline
COLOR_ALPHA = "#0d9488"      # teal: alpha species
COLOR_NEUTRON = "#7c3aed"    # purple: neutron species
COLOR_FLIP_OUTLINE = "#dc2626"  # red: flipped cell outline

# Explicit Inferno color stops (rather than the string name "Inferno"): some
# plotly/streamlit component versions have been observed to replace the
# first stop of a named colorscale with an unrelated theme accent color when
# re-rendered client-side. Spelling the stops out avoids that entirely.
INFERNO_COLORSCALE = [
    [0.0, "#000004"], [0.1111111111111111, "#1b0c41"], [0.2222222222222222, "#4a0c6b"],
    [0.3333333333333333, "#781c6d"], [0.4444444444444444, "#a52c60"], [0.5555555555555556, "#cf4446"],
    [0.6666666666666666, "#ed6925"], [0.7777777777777778, "#fb9b06"], [0.8888888888888888, "#f7d13d"],
    [1.0, "#fcffa4"],
]


@st.cache_resource
def get_geometry(tap_spacing_rows: int) -> ArrayGeometry:
    a = CFG["array"]
    return ArrayGeometry(
        rows=a["rows"],
        cols_per_word=a["cols_per_word"],
        words_per_row=a["words_per_row"],
        pitch_x_um=a["pitch_x_um"],
        pitch_y_um=a["pitch_y_um"],
        tap_spacing_rows=tap_spacing_rows,
    )


@st.cache_resource
def get_spatial_hash(tap_spacing_rows: int, lam: float, cutoff_lambdas: float) -> SpatialHash:
    geom = get_geometry(tap_spacing_rows)
    return SpatialHash(geom, cell_size_um=cutoff_lambdas * lam)


@st.cache_resource
def get_interleave_maps(words_per_row: int, cols_per_word: int) -> dict:
    return {
        d: InterleaveMap(words_per_row, cols_per_word, d)
        for d in CFG["campaign"]["interleave_degrees"]
    }


def double_exp_pulse(q_fC: float, tr_ps: float, tf_ps: float, n_points: int = 300):
    """Illustrative double-exponential current pulse for display only.
    I(t) = I0 * (exp(-t/tf) - exp(-t/tr)), normalized so that integral(I dt) = q_fC.
    A full model would use the bias-dependent single-event current model of
    Kauppila et al.; that model is NOT implemented here -- this is a generic
    placeholder shape to illustrate pulse timescale only.
    """
    if q_fC <= 0:
        q_fC = 1e-6
    t = np.linspace(0, 10 * tf_ps, n_points)  # ps
    raw = np.exp(-t / tf_ps) - np.exp(-t / tr_ps)
    trapezoid = getattr(np, "trapezoid", None) or np.trapz  # numpy >=2.0 renamed trapz
    raw_integral = trapezoid(raw, t)  # units: ps (since raw is dimensionless)
    if raw_integral <= 0:
        raw_integral = 1e-12
    # q_fC [fC] = I0 [fC/ps] * integral(raw dt) [ps] -> I0 = q_fC / raw_integral
    i0 = q_fC / raw_integral  # fC/ps = mA-equivalent magnitude, illustrative units
    current = i0 * raw
    return t, current


def parse_vcd_real_pair(vcd_path, name_a: str = "q", name_b: str = "qb"):
    """Minimal VCD parser for exactly two `real`-typed signals (q, qb),
    as dumped by sv/tb_macro.sv. Returns (times_ps, a_values, b_values),
    one sample per value-change timestamp (step-wise, not interpolated).
    Not a general VCD reader -- just enough for this demo's one dump file.
    """
    ids = {}
    cur = {}
    times_ps = []
    a_values = []
    b_values = []
    t_fs = 0
    in_defs = True
    for line in vcd_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("$var"):
            parts = line.split()
            # $var real 1 <id> <name> $end
            sig_id, sig_name = parts[3], parts[4]
            if sig_name == name_a:
                ids[sig_id] = "a"
            elif sig_name == name_b:
                ids[sig_id] = "b"
            continue
        if line.startswith("$enddefinitions"):
            in_defs = False
            continue
        if in_defs:
            continue
        if line.startswith("#"):
            t_fs = int(line[1:])
            continue
        if line.startswith("r"):
            # "r<value> <id>"
            value_str, sig_id = line[1:].rsplit(" ", 1)
            if sig_id in ids:
                cur[ids[sig_id]] = float(value_str)
                if "a" in cur and "b" in cur:
                    times_ps.append(t_fs / 1000.0)
                    a_values.append(cur["a"])
                    b_values.append(cur["b"])
    return times_ps, a_values, b_values


def affected_words_dataframe(
    flipped_rowcols: list[tuple[int, int]],
    geometry: ArrayGeometry,
    interleave_map: InterleaveMap,
) -> pd.DataFrame:
    words = {}
    for row, col in flipped_rowcols:
        w, b = interleave_map.word_bit(col)
        key = (row, w)
        words.setdefault(key, []).append(b)

    rows = []
    for (row, w), bits in sorted(words.items()):
        mask = np.zeros(39, dtype=int)
        for b in bits:
            mask[b] = 1
        outcome = classify_error_mask(mask)
        bit_kind = ["data" if b < 32 else "check" for b in sorted(bits)]
        rows.append(
            {
                "row": row,
                "word": w,
                "n_bits_flipped": len(bits),
                "bit_positions": sorted(bits),
                "bit_kind": bit_kind,
                "ecc_outcome": outcome,
            }
        )
    return pd.DataFrame(rows)


def render_event_view(
    track,
    charge_grid: np.ndarray,
    flipped: list[tuple[int, int]],
    geometry: ArrayGeometry,
    qcrit_fC: float,
    interleave_degree: int,
    interleave_maps: dict,
    title: str,
) -> None:
    """Shared rendering for a single event's result: zoomed heatmap + track
    overlay + flipped cells + well-tap lines, metrics, illustrative current
    pulse, and the affected-ECC-words table. Used by both the "Single event"
    tab (random seed) and the "Click-to-strike" tab (user-chosen location).
    """
    n_flipped = len(flipped)
    col_left, col_right = st.columns([2, 1])

    with col_left:
        all_xy = np.concatenate([[s.p0_um[:2], s.p1_um[:2]] for s in track.segments])
        x_min, x_max = all_xy[:, 0].min(), all_xy[:, 0].max()
        y_min, y_max = all_xy[:, 1].min(), all_xy[:, 1].max()
        margin_um_x = 6 * geometry.pitch_x_um
        margin_um_y = 6 * geometry.pitch_y_um
        col_lo = max(0, int((x_min - margin_um_x) / geometry.pitch_x_um))
        col_hi = min(geometry.cols, int((x_max + margin_um_x) / geometry.pitch_x_um) + 1)
        row_lo = max(0, int((y_min - margin_um_y) / geometry.pitch_y_um))
        row_hi = min(geometry.rows, int((y_max + margin_um_y) / geometry.pitch_y_um) + 1)
        col_hi = max(col_hi, col_lo + 10)
        row_hi = max(row_hi, row_lo + 10)

        sub_charge = charge_grid[row_lo:row_hi, col_lo:col_hi]

        fig = go.Figure()
        fig.add_trace(
            go.Heatmap(
                z=sub_charge,
                x=np.arange(col_lo, col_hi),
                y=np.arange(row_lo, row_hi),
                colorscale=INFERNO_COLORSCALE,
                zmin=0.0,
                zmax=max(float(sub_charge.max()), 1e-9),
                colorbar=dict(title="Charge (fC)"),
            )
        )

        for seg in track.segments:
            xs = [seg.p0_um[0] / geometry.pitch_x_um, seg.p1_um[0] / geometry.pitch_x_um]
            ys = [seg.p0_um[1] / geometry.pitch_y_um, seg.p1_um[1] / geometry.pitch_y_um]
            fig.add_trace(
                go.Scatter(
                    x=xs, y=ys, mode="lines",
                    line=dict(color="white", width=2),
                    showlegend=False, hoverinfo="skip",
                )
            )

        if flipped:
            fx = [c for (r, c) in flipped]
            fy = [r for (r, c) in flipped]
            fig.add_trace(
                go.Scatter(
                    x=fx, y=fy, mode="markers",
                    marker=dict(size=10, color="rgba(0,0,0,0)",
                                line=dict(color=COLOR_FLIP_OUTLINE, width=2)),
                    name="Flipped cell",
                )
            )

        for tap_y_um in geometry.tap_row_lines():
            tap_row = tap_y_um / geometry.pitch_y_um
            if row_lo <= tap_row <= row_hi:
                fig.add_hline(y=tap_row, line=dict(color="cyan", width=1, dash="dot"))

        fig.update_layout(
            title=title,
            xaxis_title="Column (bit/word index, physical)",
            yaxis_title="Row",
            height=550,
            paper_bgcolor="#0e1117",
            plot_bgcolor="#0e1117",
            font_color="#fafafa",
        )
        components.html(fig.to_html(full_html=False, include_plotlyjs=True), height=570)

    with col_right:
        st.metric("Cells flipped (Q > Qcrit)", n_flipped)
        st.metric("Peak cell charge (fC)", f"{charge_grid.max():.3f}")
        st.metric("Qcrit (fC)", f"{qcrit_fC:.2f}")

        st.subheader("Illustrative current pulse")
        st.caption(
            "Double-exponential pulse for the most-hit cell (illustrative "
            "shape only; a full model would use the bias-dependent model of "
            "Kauppila et al., NOT implemented here)."
        )
        peak_row, peak_col = np.unravel_index(np.argmax(charge_grid), charge_grid.shape)
        peak_q = float(charge_grid[peak_row, peak_col])
        t_ps, current = double_exp_pulse(
            peak_q, CFG["current_pulse"]["tr_ps"], CFG["current_pulse"]["tf_ps"]
        )
        pulse_fig = go.Figure()
        pulse_fig.add_trace(go.Scatter(x=t_ps, y=current, mode="lines", line=dict(color=COLOR_TRACK)))
        pulse_fig.update_layout(
            xaxis_title="Time (ps)", yaxis_title="Current (fC/ps, illustrative)",
            height=280, margin=dict(t=20),
            paper_bgcolor="#0e1117", plot_bgcolor="#0e1117", font_color="#fafafa",
        )
        components.html(pulse_fig.to_html(full_html=False, include_plotlyjs=True), height=300)

    st.subheader(f"Affected words at interleave degree d={interleave_degree}")
    imap = interleave_maps[interleave_degree]
    df = affected_words_dataframe(flipped, geometry, imap)
    if df.empty:
        st.info("No cells flipped at this Qcrit -- try a lower Qcrit, a neutron event, or a bigger strike.")
    else:
        st.dataframe(df, use_container_width=True)
        n_unc = (df["ecc_outcome"].isin(["detected_uncorrectable", "silent_miscorrection"])).sum()
        if n_unc > 0:
            st.warning(f"{n_unc} word(s) uncorrectable at d={interleave_degree}.")
        else:
            st.success(f"All affected words correctable (or clean) at d={interleave_degree}.")


# ---------------------------------------------------------------------------
# Sidebar: shared controls
# ---------------------------------------------------------------------------

st.sidebar.title("rel-mcu-demo")
st.sidebar.caption(
    "All physical parameters are **illustrative, not calibrated**. "
    "See the Assumptions & roadmap tab."
)

species = st.sidebar.selectbox("Particle type (Single event tab)", ["alpha", "neutron"])
seed = st.sidebar.number_input("Random seed (Single event tab)", min_value=0, value=42, step=1)
qcrit = st.sidebar.slider(
    "Flip threshold, Qcrit (fC)",
    min_value=float(CFG["qcrit"]["slider_min_fC"]),
    max_value=float(CFG["qcrit"]["slider_max_fC"]),
    value=float(CFG["qcrit"]["default_fC"]),
    step=0.1,
)

with st.sidebar.expander("Advanced controls"):
    interleave_degree = st.select_slider(
        "Interleave degree d", options=CFG["campaign"]["interleave_degrees"], value=4
    )
    tap_spacing = st.slider(
        "Well-tap spacing (rows)", min_value=4, max_value=32,
        value=CFG["array"]["tap_spacing_rows"], step=4,
    )

geometry = get_geometry(tap_spacing)
lam = CFG["attention"]["lambda_um"]
cutoff_lambdas = CFG["attention"]["sparse_cutoff_lambdas"]
spatial_hash = get_spatial_hash(tap_spacing, lam, cutoff_lambdas)
interleave_maps = get_interleave_maps(geometry.words_per_row, geometry.cols_per_word)

tab0, tab1, tab2, tab4, tab5, tab6, tab7, tab3 = st.tabs(
    [
        "Overview", "Single event", "Monte Carlo", "Click-to-strike", "Bit-pattern injection",
        "Hardware (SystemVerilog)", "32x64-bit array", "Assumptions & roadmap",
    ]
)

# ---------------------------------------------------------------------------
# Tab 0: Overview
# ---------------------------------------------------------------------------

with tab0:
    st.header("What this demo is, in plain terms")
    st.markdown(
        """
A cosmic ray or a stray particle hits a memory chip and flips a bit. That's
a single event upset. The question this demo explores: **when one particle
flips more than one bit at once, does your memory's error-correction code
still catch it?**

**The story in four steps:**

1. **A particle crosses the chip.** It leaves a trail of charge behind it,
   like a wake. If that trail passes near more than one memory cell, it can
   flip several bits in one hit — not just one.
2. **Each memory cell "listens" to the nearby trail.** The closer a cell is
   to the trail, the more charge it picks up. This demo borrows the
   attention mechanism from language models for that step (each cell
   "attends" to nearby track points) — but there's no learning or AI here,
   just a distance-weighted physics formula standing in for a real charge
   model.
3. **If a cell picks up enough charge, its bit flips.** Flipped bits then
   hit the memory's error-correcting code (ECC). A good code can fix one
   flipped bit per word on its own. Two or more in the *same* word is a
   problem a simple error model would miss.
4. **The demo measures that problem directly.** Across 5,000 simulated
   hits, word-correlated flips cause about 30x more uncorrectable errors
   than you'd expect if every flip were random and independent. Spreading
   bits of the same word further apart on the chip (interleaving) closes
   most of that gap.

**Why it also includes real chip-design code (Verilog).** The ECC and the
error-scrubbing logic below aren't just modeled in Python — they're written
in synthesizable SystemVerilog, the same language used to design real
chips, and checked bit-for-bit against the Python version. Here's the
actual decoder logic, unedited, straight from the repository:
"""
    )

    from pathlib import Path as _Path

    _overview_sv_path = _Path(__file__).resolve().parent / "sv" / "ecc_hsiao_39_32.sv"
    if _overview_sv_path.exists():
        _sv_lines = _overview_sv_path.read_text().splitlines()
        _snippet = "\n".join(_sv_lines[10:34])  # the module header + encoder block
        st.code(_snippet, language="verilog")
        st.caption(
            f"Lines 11-34 of `sv/ecc_hsiao_39_32.sv` — the real file in this repo, "
            "not a mock-up. It's synthesizable (no simulation-only constructs), "
            "and its correction logic is verified to agree with the Python "
            "decoder on 2,000 random test cases."
        )

    st.markdown(
        """
**What this demo does NOT claim.** Every number in it (how much charge a
particle deposits, how far its effect reaches, the flip threshold) is a
made-up but reasonable placeholder, not something measured in a lab or
calibrated to a real chip. Think of it as a working sketch of the idea,
built to be checked and argued with — not a finished result. The
"Assumptions & roadmap" tab lists every placeholder value and what would be
needed to replace it with the real thing.

Use the tabs above to see a single hit happen, run the full 5,000-event
study, aim a strike yourself, or look at the hardware-level checks.
"""
    )

# ---------------------------------------------------------------------------
# Tab 1: Single event
# ---------------------------------------------------------------------------

with tab1:
    st.header("Single event: track → attention charge → ECC verdict")
    st.caption(
        "The 'attention head' below is a physics-weighted distance kernel "
        "(Gaussian in lateral distance, cut off at 4λ), NOT a trained neural "
        "network. See `mcu/attention.py` for the exact formula."
    )

    run_rng = np.random.default_rng(int(seed))
    record, charge_grid = run_one_event(
        run_rng, f"single-{species}-{seed}", species, geometry, spatial_hash, CFG, qcrit
    )

    # Regenerate the track deterministically (same seed) purely for plotting
    # the overlay -- run_one_event already consumed the rng to build it, so
    # we rebuild with a fresh identical rng for the overlay coordinates.
    plot_rng = np.random.default_rng(int(seed))
    step_um = CFG["discretization"]["step_um"]
    if species == "alpha":
        acfg = dict(CFG["synthetic_alpha"])
        acfg["_step_um"] = step_um
        track = synthetic_alpha(plot_rng, "plot", geometry.extent_um, acfg)
    else:
        ncfg = dict(CFG["synthetic_neutron"])
        ncfg["_step_um"] = step_um
        track = synthetic_neutron(plot_rng, "plot", geometry.extent_um, ncfg)

    flipped = record.flipped_rowcols
    render_event_view(
        track, charge_grid, flipped, geometry, qcrit, interleave_degree, interleave_maps,
        title=f"Attention-weighted charge, {species} event (seed={seed})",
    )

# ---------------------------------------------------------------------------
# Tab 2: Monte Carlo
# ---------------------------------------------------------------------------

with tab2:
    st.header("Monte Carlo campaign")
    st.caption(
        "Track-driven (correlated multi-cell) upsets vs. an independent "
        "baseline that flips the same total number of bits uniformly at "
        "random, scored through Hsiao SECDED(39,32) at each interleave degree."
    )

    n_events = st.number_input(
        "Number of events", min_value=200, max_value=20000,
        value=CFG["campaign"]["n_events"], step=200,
    )
    run_mc = st.button("Run campaign", type="primary")

    if run_mc or "mc_result" in st.session_state:
        if run_mc:
            mc_cfg = dict(CFG)
            mc_cfg["array"] = dict(CFG["array"])
            mc_cfg["array"]["tap_spacing_rows"] = tap_spacing
            with st.spinner(f"Running {n_events} events..."):
                result = run_campaign(mc_cfg, qcrit_fC=qcrit, n_events=int(n_events))
            st.session_state["mc_result"] = result
        else:
            result = st.session_state["mc_result"]

        st.success(
            f"Ran {result.n_events} events in {result.wall_time_s:.2f} s "
            f"({result.total_bits_flipped_track} bits flipped, track-driven; "
            f"{result.total_bits_flipped_baseline} bits flipped, baseline -- "
            f"must match by construction)."
        )

        degrees = sorted(result.track_tallies.keys())
        bar_fig = go.Figure()
        bar_fig.add_trace(
            go.Bar(
                x=[str(d) for d in degrees],
                y=[result.track_tallies[d].uncorrectable_words for d in degrees],
                name="Track-driven",
                marker_color=COLOR_TRACK,
            )
        )
        bar_fig.add_trace(
            go.Bar(
                x=[str(d) for d in degrees],
                y=[result.baseline_tallies[d].uncorrectable_words for d in degrees],
                name="Independent baseline",
                marker_color=COLOR_BASELINE,
            )
        )
        bar_fig.update_layout(
            barmode="group",
            title="Uncorrectable ECC words vs. interleave degree",
            xaxis_title="Interleave degree d",
            yaxis_title=f"Uncorrectable words (of {result.n_events} events)",
            height=420,
            paper_bgcolor="#0e1117", plot_bgcolor="#0e1117", font_color="#fafafa",
            legend=dict(bgcolor="rgba(0,0,0,0)"),
        )
        components.html(bar_fig.to_html(full_html=False, include_plotlyjs=True), height=440)
        st.caption(
            "'Uncorrectable' = ECC decoder reports detected-uncorrectable OR "
            "silently miscorrects (decoder is confident but wrong). The gap "
            "between the two series, and how it narrows with interleave "
            "degree, is the ECC-verdict effect of correlated multi-cell "
            "upsets vs. the independent-flip assumption."
        )

        st.subheader("Multiplicity histogram by species")
        hist_fig = go.Figure()
        for sp, color in [("alpha", COLOR_ALPHA), ("neutron", COLOR_NEUTRON)]:
            vals = result.multiplicity_by_species.get(sp, [])
            if vals:
                hist_fig.add_trace(
                    go.Histogram(
                        x=vals, name=sp, marker_color=color, opacity=0.75,
                        xbins=dict(start=-0.5, end=max(vals) + 1.5, size=1),
                    )
                )
        hist_fig.update_layout(
            barmode="overlay",
            xaxis_title="Cells flipped per event (bit multiplicity)",
            yaxis_title="Event count",
            height=380,
            paper_bgcolor="#0e1117", plot_bgcolor="#0e1117", font_color="#fafafa",
            legend=dict(bgcolor="rgba(0,0,0,0)"),
        )
        components.html(hist_fig.to_html(full_html=False, include_plotlyjs=True), height=400)

        st.subheader("Sparse vs. dense attention cost")
        with st.spinner("Timing sparse vs dense on one representative event..."):
            ncfg = dict(CFG["synthetic_neutron"])
            ncfg["_step_um"] = CFG["discretization"]["step_um"]
            depth = CFG["collection"]["depth_um"]

            # Neutron vertices/secondaries sometimes land entirely outside the
            # [0, depth] collection window; try a few seeds and keep the
            # first with a non-trivial number of depth-filtered sub-steps so
            # the cost comparison is actually representative.
            mids = np.zeros((0, 3))
            for cmp_seed in range(1, 50):
                cmp_rng = np.random.default_rng(cmp_seed)
                cmp_track = synthetic_neutron(cmp_rng, "cmp", geometry.extent_um, ncfg)
                mids, lens, dqs = discretize_segments(cmp_track, CFG["discretization"]["step_um"])
                z = mids[:, 2]
                if ((z >= 0.0) & (z <= depth)).sum() >= 20:
                    break

            t0 = time.perf_counter()
            dense_res = dense_attention(geometry, mids, dqs, CFG["attention"], depth)
            t_dense = time.perf_counter() - t0

            t0 = time.perf_counter()
            sparse_res = sparse_attention(
                geometry, mids, dqs, CFG["attention"], depth, spatial_hash=spatial_hash
            )
            t_sparse = time.perf_counter() - t0

            max_diff = float(np.max(np.abs(dense_res.charge_fC - sparse_res.charge_fC)))

        cost_df = pd.DataFrame(
            [
                {"method": "Dense", "cell-step evaluations": dense_res.cells_evaluated, "time (s)": t_dense},
                {"method": "Sparse (spatial hash)", "cell-step evaluations": sparse_res.cells_evaluated, "time (s)": t_sparse},
            ]
        )
        st.dataframe(cost_df, use_container_width=True)
        speedup = dense_res.cells_evaluated / max(sparse_res.cells_evaluated, 1)
        st.caption(
            f"Max charge difference between sparse and dense: {max_diff:.2e} fC "
            f"(tolerance in tests: 1e-9 fC). Sparse touches "
            f"{speedup:,.0f}x fewer cell-step pairs on this event."
        )
    else:
        st.info("Click 'Run campaign' to execute the Monte Carlo campaign.")

# ---------------------------------------------------------------------------
# Tab 4: Click-to-strike
# ---------------------------------------------------------------------------

with tab4:
    st.header("Click-to-strike: aim a track yourself")
    st.caption(
        "Pick a spot on the array (row/column sliders below), choose alpha "
        "or neutron, angle and energy, then Fire. Useful for showing a "
        "specific 'what if it hits here, at this angle' scenario "
        "interactively."
    )
    st.info(
        "Implementation note: Plotly click/box-selection does not reliably "
        "report back to Streamlit in this installed version (verified "
        "against Streamlit's own click-selection documentation example, "
        "not just this app -- a box-drag selection registers the box "
        "coordinates but never the contained points). Row/column sliders "
        "are used instead of an actual mouse click on the array for "
        "reliability; the live preview marker below shows exactly where "
        "that location is.",
        icon="ℹ️",
    )

    col_r, col_c = st.columns(2)
    with col_r:
        strike_row = st.slider("Row", 0, geometry.rows - 1, geometry.rows // 2, key="strike_row")
    with col_c:
        strike_col = st.slider("Column", 0, geometry.cols - 1, geometry.cols // 2, key="strike_col")

    click_fig = go.Figure()
    click_fig.add_trace(
        go.Scatter(
            x=np.tile(np.arange(geometry.cols), geometry.rows),
            y=np.repeat(np.arange(geometry.rows), geometry.cols),
            mode="markers",
            marker=dict(size=4, color="#334155"),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    for tap_y_um in geometry.tap_row_lines():
        tap_row = tap_y_um / geometry.pitch_y_um
        if 0 <= tap_row <= geometry.rows:
            click_fig.add_hline(y=tap_row, line=dict(color="cyan", width=1, dash="dot"))
    click_fig.add_trace(
        go.Scatter(
            x=[strike_col], y=[strike_row], mode="markers",
            marker=dict(size=12, color="rgba(0,0,0,0)", line=dict(color="#facc15", width=3)),
            name="Strike location", showlegend=True,
        )
    )
    click_fig.update_layout(
        title=f"Strike location preview: row {strike_row}, column {strike_col}",
        xaxis_title="Column", yaxis_title="Row",
        height=380,
        paper_bgcolor="#0e1117", plot_bgcolor="#0e1117", font_color="#fafafa",
    )
    components.html(click_fig.to_html(full_html=False, include_plotlyjs=True), height=400)

    strike_species = st.radio("Species", ["alpha", "neutron"], horizontal=True, key="strike_species")
    energy_scale = st.slider(
        "Energy scale (x nominal dQ/dx)", min_value=0.25, max_value=3.0, value=1.0, step=0.25,
        key="strike_energy",
    )
    if strike_species == "alpha":
        theta_deg = st.slider("Angle from vertical (deg)", 0, 85, 20, key="strike_theta")
        phi_deg = st.slider("Azimuth (deg)", 0, 359, 0, key="strike_phi")
        st.caption(
            "A shallow angle (large value here) makes the track's in-plane "
            "footprint longer, which is how a single alpha can clip two "
            "adjacent cells instead of just one."
        )
    else:
        vertex_depth = st.slider(
            "Recoil vertex depth (um)", 0.0, float(CFG["synthetic_neutron"]["vertex_depth_max_um"]),
            0.3, 0.1, key="strike_depth",
        )
        st.caption(
            "Neutron recoil secondaries are drawn in random directions on "
            "every fire (a real recoil shower has no single preferred "
            "direction to 'aim'), so only vertex position/depth and energy "
            "are user-controlled here -- not an angle."
        )

    fire = st.button("Fire", type="primary", key="fire_button")

    if fire:
        st.session_state["shot_counter"] = st.session_state.get("shot_counter", 0) + 1
        shot_seed = 1_000_000 + st.session_state["shot_counter"]
        shot_rng = np.random.default_rng(shot_seed)
        x0 = (strike_col + 0.5) * geometry.pitch_x_um
        y0 = (strike_row + 0.5) * geometry.pitch_y_um
        acfg = dict(CFG["synthetic_alpha"])
        acfg["_step_um"] = CFG["discretization"]["step_um"]
        ncfg = dict(CFG["synthetic_neutron"])
        ncfg["_step_um"] = CFG["discretization"]["step_um"]

        if strike_species == "alpha":
            manual_track = manual_alpha_track(
                "manual-strike", (x0, y0), float(theta_deg), float(phi_deg), float(energy_scale), acfg
            )
        else:
            manual_track = manual_neutron_track(
                shot_rng, "manual-strike", (x0, y0), float(vertex_depth), float(energy_scale), ncfg
            )

        mids, lens, dqs = discretize_segments(manual_track, CFG["discretization"]["step_um"])
        depth = CFG["collection"]["depth_um"]
        manual_result = sparse_attention(
            geometry, mids, dqs, CFG["attention"], depth, spatial_hash=spatial_hash
        )
        manual_flipped = [
            (int(r), int(c)) for r, c in zip(*np.nonzero(manual_result.charge_fC > qcrit))
        ]
        st.session_state["strike_result"] = (
            manual_track, manual_result.charge_fC, manual_flipped, strike_species, strike_row, strike_col,
        )

    if "strike_result" in st.session_state:
        s_track, s_charge, s_flipped, s_species, s_row, s_col = st.session_state["strike_result"]
        render_event_view(
            s_track, s_charge, s_flipped, geometry, qcrit, interleave_degree, interleave_maps,
            title=f"Manual {s_species} strike at (row={s_row}, col={s_col})",
        )
    else:
        st.info("Choose a location and settings above, then click Fire.")

# ---------------------------------------------------------------------------
# Tab 5: Bit-pattern injection
# ---------------------------------------------------------------------------

with tab5:
    st.header("Manual bit-pattern injection")
    st.caption(
        "Directly flip a chosen physical pattern of cells (no physics "
        "involved) and show the ECC outcome at each interleave degree. "
        "This isolates 'does the ECC behave correctly' from 'does the "
        "physics produce these footprints' (shown in the other tabs)."
    )

    col_a, col_b, col_c, col_d = st.columns(4)
    with col_a:
        pattern = st.selectbox(
            "Pattern", PATTERN_CHOICES, format_func=lambda p: PATTERN_LABELS[p], key="pattern_choice"
        )
    with col_b:
        orientation = st.selectbox(
            "Orientation", ["horizontal", "vertical"], key="pattern_orientation",
            disabled=(pattern in ("single", "block2x2")),
        )
    n_rows, n_cols = pattern_extent(pattern, orientation)
    with col_c:
        pat_row0 = st.number_input(
            "Anchor row", min_value=0, max_value=geometry.rows - n_rows,
            value=min(geometry.rows // 2, geometry.rows - n_rows), key="pattern_row0",
        )
    with col_d:
        pat_col0 = st.number_input(
            "Anchor column", min_value=0, max_value=geometry.cols - n_cols,
            value=min(geometry.cols // 2, geometry.cols - n_cols), key="pattern_col0",
        )

    pattern_positions = bit_pattern_positions(int(pat_row0), int(pat_col0), pattern, orientation)

    # Small static diagram of the chosen pattern, zoomed to its neighborhood.
    margin = 4
    row_lo = max(0, int(pat_row0) - margin)
    row_hi = min(geometry.rows, int(pat_row0) + n_rows + margin)
    col_lo = max(0, int(pat_col0) - margin)
    col_hi = min(geometry.cols, int(pat_col0) + n_cols + margin)

    pat_fig = go.Figure()
    pat_fig.add_trace(
        go.Scatter(
            x=[c for c in range(col_lo, col_hi) for _ in range(row_lo, row_hi)],
            y=list(range(row_lo, row_hi)) * (col_hi - col_lo),
            mode="markers", marker=dict(size=4, color="#334155"), hoverinfo="skip", showlegend=False,
        )
    )
    pat_fig.add_trace(
        go.Scatter(
            x=[c for r, c in pattern_positions], y=[r for r, c in pattern_positions],
            mode="markers", marker=dict(size=14, color="#facc15"), name="Struck cell",
        )
    )
    for tap_y_um in geometry.tap_row_lines():
        tap_row = tap_y_um / geometry.pitch_y_um
        if row_lo <= tap_row <= row_hi:
            pat_fig.add_hline(y=tap_row, line=dict(color="cyan", width=1, dash="dot"))
    pat_fig.update_layout(
        title=f"{PATTERN_LABELS[pattern]} at row {pat_row0}, col {pat_col0}",
        xaxis_title="Column", yaxis_title="Row", height=320,
        paper_bgcolor="#0e1117", plot_bgcolor="#0e1117", font_color="#fafafa",
    )
    components.html(pat_fig.to_html(full_html=False, include_plotlyjs=True), height=340)

    st.subheader("ECC verdict at every interleave degree")
    rows_out = []
    for d in sorted(interleave_maps.keys()):
        words = {}
        for r, c in pattern_positions:
            w, b = interleave_maps[d].word_bit(c)
            words.setdefault((r, w), np.zeros(39, dtype=int))[b] = 1

        word_outcomes = [classify_error_mask(mask) for mask in words.values()]
        if any(o in ("detected_uncorrectable", "silent_miscorrection") for o in word_outcomes):
            verdict = "UNCORRECTABLE"
        elif any(o == "corrected" for o in word_outcomes):
            verdict = "corrected"
        else:
            verdict = "clean"
        rows_out.append(
            {
                "interleave degree d": d,
                "words affected": len(words),
                "per-word outcomes": ", ".join(sorted(word_outcomes)),
                "overall verdict": verdict,
            }
        )
    verdict_df = pd.DataFrame(rows_out)
    st.dataframe(verdict_df, use_container_width=True)
    st.caption(
        "'words affected' = how many distinct ECC words this pattern's "
        "physical cells land in after interleaving at that degree -- a "
        "pattern spread across more words at higher d is exactly why "
        "interleaving helps against spatially-correlated upsets."
    )

# ---------------------------------------------------------------------------
# Tab 6: Hardware (SystemVerilog)
# ---------------------------------------------------------------------------

with tab6:
    st.header("Hardware (SystemVerilog): behavioral cell + synthesizable ECC/scrubber")
    st.caption(
        "A separate, cross-checked hardware tier (sv/), not required for "
        "anything in the other tabs. The real-number 6T cell "
        "(`sv/rnm_cell.sv`) is a BEHAVIORAL model with illustrative, "
        "uncalibrated parameters -- NOT a SPICE/TCAD-accurate transistor "
        "model. The Hsiao SECDED(39,32) encoder/decoder and the scrubber "
        "FSM ARE synthesizable RTL. See the README's 'Hardware tier' "
        "section for the full breakdown."
    )

    import shutil as _shutil
    from pathlib import Path as _Path

    _REPO_ROOT = _Path(__file__).resolve().parent
    _SV_WORK = _REPO_ROOT / "sv" / "work"

    sim_available = _shutil.which("iverilog") is not None or _shutil.which("verilator") is not None
    run_clicked = st.button("Run SV simulation", disabled=not sim_available)
    sv = None

    if not sim_available:
        st.info(
            "No Verilog simulator (iverilog/verilator) found on this "
            "machine -- install Icarus Verilog (`brew install "
            "icarus-verilog`) to populate this tab."
        )
    elif not (run_clicked or "sv_cross_checks" in st.session_state):
        # IMPORTANT: this tab's checks are NOT run automatically. Streamlit
        # re-executes every `with tab:` block on every rerun regardless of
        # which tab is visible, so an unguarded auto-run here would compile
        # and simulate SystemVerilog on the very first interaction ANYWHERE
        # in the app (e.g. moving a slider in "Single event"), adding a
        # surprise multi-second stall -- or, on a fresh checkout missing a
        # generated file, an uncaught exception that would take down the
        # WHOLE app, not just this tab. Gating on the button (same pattern
        # as the Monte Carlo tab's "Run campaign") avoids both.
        st.info("Click 'Run SV simulation' above to compile and run the hardware-tier cross-checks.")
    else:
        # A failure here (missing simulator mid-session, a stale generated
        # file, a compile error) must not crash the rest of the app.
        try:
            if run_clicked:
                from scripts.compare_sv import (
                    cell_qcrit_sweep,
                    ecc_equivalence,
                    find_simulator,
                    interleave_equivalence,
                    macro_agreement,
                    run_macro_sim,
                )

                with st.spinner("Running SV cross-checks (ECC/interleave equivalence, Qcrit sweep, macro agreement)..."):
                    kind, version = find_simulator()
                    ecc = ecc_equivalence()
                    il = interleave_equivalence()
                    qcrit = cell_qcrit_sweep()
                    run_macro_sim()
                    macro = macro_agreement()
                st.session_state["sv_cross_checks"] = {
                    "kind": kind, "version": version, "ecc": ecc, "interleave": il,
                    "qcrit": qcrit, "macro": macro,
                }
            sv = st.session_state["sv_cross_checks"]
        except Exception as exc:  # noqa: BLE001 -- isolate this tab's failures from the rest of the app
            st.error(f"SV simulation failed: {exc}")
            sv = None

    if sv is not None:
        st.subheader("Simulator")
        st.write(f"**{sv['kind']}** -- `{sv['version']}`")

        st.subheader("ECC equivalence: SV Hsiao decoder vs `mcu.ecc.decode()`")
        ecc = sv["ecc"]
        if ecc["pass"]:
            st.success(f"PASS -- {ecc['n_cases']} random codewords (0/1/2-bit errors), 0 mismatches.")
        else:
            st.error(f"FAIL -- {ecc['n_mismatches']} / {ecc['n_cases']} mismatches.")
            st.dataframe(pd.DataFrame(ecc["mismatches"]), use_container_width=True)

        st.subheader("Interleave map equivalence: `sram_array_rnm.sv` vs `mcu.interleave.InterleaveMap`")
        il = sv["interleave"]
        if il["pass"]:
            st.success(f"PASS -- {il['n_checked']} (word, bit) pairs checked, 0 mismatches.")
        else:
            st.error(f"FAIL -- {il['n_mismatches']} / {il['n_checked']} mismatches.")
            st.dataframe(pd.DataFrame(il["mismatches"], columns=["word", "bit", "python_col", "sv_col"]), use_container_width=True)

        st.subheader("SV vs Python effective Qcrit")
        q = sv["qcrit"]
        qc1, qc2, qc3 = st.columns(3)
        qc1.metric(
            "SV effective Qcrit",
            f"{q['sv_effective_qcrit_fC']:.2f} fC" if q["sv_effective_qcrit_fC"] is not None else "n/a",
        )
        qc2.metric("Python Qcrit (default)", f"{q['python_qcrit_fC']:.2f} fC")
        qc3.metric(
            "Difference",
            f"{q['diff_fC']:+.2f} fC ({q['rel_diff']:+.0%})" if q["diff_fC"] is not None else "n/a",
        )
        st.warning(
            "These are two INDEPENDENT, uncalibrated parameter sets -- the "
            "SV cell's dynamics (`C_NODE_FF`, `GM`, `I_SAT` in "
            "`rnm_cell.sv`) were never tuned to match the Python attention "
            "model's Qcrit, so they disagree, and this app is not forcing "
            "them to agree. To bring them closer, the parameters to "
            "recalibrate are `C_NODE_FF` and/or `I_SAT` in `rnm_cell.sv` "
            "(lower capacitance and/or a weaker restoring current both "
            "lower the SV cell's effective flip threshold)."
        )

        st.subheader("Macro agreement: Python-predicted vs SV upset cells")
        st.caption(
            "Same event file (sv/work/events.txt), replayed through the "
            "full macro (array + ECC + scrubber) in tb_macro.sv."
        )
        m = sv["macro"]
        mc1, mc2, mc3 = st.columns(3)
        mc1.metric("Python-predicted upsets", m["n_python_upsets"])
        mc2.metric("SV upsets", m["n_sv_upsets"])
        mc3.metric("Agreement", f"{m['n_agree']} / {m['n_python_upsets']}")
        if m["only_sv"]:
            st.error(
                "SV reported upsets Python did NOT predict -- this "
                f"direction is NOT explained by the Qcrit gap above and "
                f"would indicate a real bug: {m['only_sv']}"
            )
        if m["only_python"]:
            st.caption(
                f"{len(m['only_python'])} cells Python predicts as upset "
                "that the SV cell did not flip for -- fully consistent "
                "with the Qcrit gap above (every single-event charge "
                "replayed in this run is well below the SV cell's "
                "effective threshold)."
            )
            with st.expander("Show the mismatched cells"):
                st.dataframe(pd.DataFrame(m["only_python"], columns=["row", "col"]), use_container_width=True)

        st.subheader("Scrubber counters (from the tb_macro run)")
        results_path = _SV_WORK / "macro_results.txt"
        words_corrected = words_uncorrectable = None
        word_rows = []
        if results_path.exists():
            for line in results_path.read_text().splitlines():
                parts = line.split()
                if len(parts) >= 3 and parts[0] == "SCRUB" and parts[1] == "words_corrected":
                    words_corrected = int(parts[2])
                elif len(parts) >= 3 and parts[0] == "SCRUB" and parts[1] == "words_uncorrectable":
                    words_uncorrectable = int(parts[2])
                elif len(parts) >= 3 and parts[0] == "WORD":
                    word_rows.append({"word": int(parts[1]), "outcome": parts[2]})
        sc1, sc2 = st.columns(2)
        sc1.metric("words_corrected", words_corrected if words_corrected is not None else "n/a")
        sc2.metric("words_uncorrectable", words_uncorrectable if words_uncorrectable is not None else "n/a")
        if word_rows:
            with st.expander(f"Per-word outcomes ({len(word_rows)} words)"):
                st.dataframe(pd.DataFrame(word_rows), use_container_width=True, height=200)

        st.subheader("Most-hit cell: q / qb vs time")
        st.caption(
            "Node voltages of the single physical cell that received the "
            "most total injected charge across all replayed events "
            "(from the tb_macro VCD dump). bit_out = (q > VDD/2); VDD/2 "
            "marked."
        )
        vcd_path = _SV_WORK / "most_hit_cell.vcd"
        if vcd_path.exists():
            vcd_times, vcd_q, vcd_qb = parse_vcd_real_pair(vcd_path)
            if vcd_times:
                vdd = CFG.get("hardware_tier", {}).get("vdd_v", 1.8)
                cell_fig = go.Figure()
                cell_fig.add_trace(go.Scatter(x=vcd_times, y=vcd_q, mode="lines", name="q", line=dict(color=COLOR_TRACK)))
                cell_fig.add_trace(go.Scatter(x=vcd_times, y=vcd_qb, mode="lines", name="qb", line=dict(color=COLOR_BASELINE)))
                cell_fig.add_hline(
                    y=vdd / 2, line_dash="dot", line_color="gray",
                    annotation_text=f"VDD/2 = {vdd / 2:.2f} V",
                )
                cell_fig.update_layout(
                    xaxis_title="time (ps)", yaxis_title="voltage (V)",
                    height=350, margin=dict(t=30),
                )
                components.html(cell_fig.to_html(full_html=False, include_plotlyjs=True), height=380)
            else:
                st.info("VCD found but no q/qb samples were parsed from it.")
        else:
            st.info("No VCD found yet -- click 'Run SV simulation' above.")

        st.subheader("Yosys synthesis (ecc_hsiao_39_32, scrubber)")
        if _shutil.which("yosys"):
            st.write("Yosys is installed. Run `make -C sv synth` to generate gate counts.")
            for log_name, title in [("synth_ecc.log", "ecc_hsiao_39_32"), ("synth_scrubber.log", "scrubber")]:
                log_path = _SV_WORK / log_name
                if log_path.exists():
                    with st.expander(f"Yosys stat: {title}"):
                        st.code(log_path.read_text())
        else:
            st.info(
                "Yosys is not installed on this machine, so synthesis cell "
                "counts are not available here. `make -C sv synth` detects "
                "this and skips cleanly; `make -C sv sim` does not need "
                "Yosys at all."
            )

        st.subheader("Macro block diagram")
        st.markdown(
            """
<div style="display:flex; align-items:center; gap:0; font-family:monospace; flex-wrap:wrap;">
  <div style="border:2px solid #2563eb; border-radius:8px; padding:14px 18px; text-align:center;">RNM array<br><span style="font-size:0.8em; color:#666;">(behavioral, real)</span></div>
  <div style="padding:0 10px; font-size:1.4em;">&rarr;</div>
  <div style="border:2px solid #666; border-radius:8px; padding:14px 18px; text-align:center;">Interleave<br>map</div>
  <div style="padding:0 10px; font-size:1.4em;">&rarr;</div>
  <div style="border:2px solid #0d9488; border-radius:8px; padding:14px 18px; text-align:center;">ECC<br>(Hsiao 39,32)<br><span style="font-size:0.8em; color:#666;">(synthesizable)</span></div>
  <div style="padding:0 10px; font-size:1.4em;">&rarr;</div>
  <div style="border:2px solid #0d9488; border-radius:8px; padding:14px 18px; text-align:center;">Scrubber<br>FSM<br><span style="font-size:0.8em; color:#666;">(synthesizable)</span></div>
  <div style="padding:0 10px; font-size:1.4em;">&rarr;</div>
  <div style="border:2px solid #666; border-radius:8px; padding:14px 18px; text-align:center;">Port<br>(we/addr/<br>wdata/rdata)</div>
</div>
""",
            unsafe_allow_html=True,
        )
        st.caption(
            "Teal boxes are synthesizable RTL; the blue box is the "
            "behavioral real-number cell tier. The scrubber shares the "
            "array's single read/write port with the external interface "
            "(see sram_macro_top.sv's arbitration comment); it only writes "
            "back a row when its own decode found a correctable error."
        )

# ---------------------------------------------------------------------------
# Tab 7: 32x64-bit array
# ---------------------------------------------------------------------------

with tab7:
    st.header("32 x 64-bit array: a second ECC/geometry tier")
    st.caption(
        "Same attention-head pipeline, a different array: 32 words, each "
        "64 data bits, protected by Hsiao SECDED(73,64) (`mcu.ecc.SECDED_64` "
        "-- 9 check bits, one more than a bit-optimal 8-check SECDED(72,64) "
        "design, because this demo's H-matrix construction only uses "
        "weight-3 columns; see `mcu/ecc.py` for why). One word per row, so "
        "there is nothing for bit-interleaving to do here: a correlated "
        "strike within a row always lands in that row's single word no "
        "matter what degree you'd pick -- this tab reports interleave "
        "degree 1 only, and that's a property of the geometry, not an "
        "oversight."
    )

    n_events_64 = st.number_input(
        "Number of events", min_value=200, max_value=20000,
        value=CFG["campaign_64"]["n_events"], step=200, key="n_events_64",
    )
    run_mc64 = st.button("Run 64-bit campaign", type="primary", key="run_mc64")

    if run_mc64 or "mc64_result" in st.session_state:
        if run_mc64:
            with st.spinner(f"Running {n_events_64} events on the 32x64-bit array..."):
                result64 = run_campaign(
                    CFG,
                    n_events=int(n_events_64),
                    array_key="array_64",
                    campaign_key="campaign_64",
                    ecc=SECDED_64,
                )
            st.session_state["mc64_result"] = result64
        else:
            result64 = st.session_state["mc64_result"]

        st.success(
            f"Ran {result64.n_events} events in {result64.wall_time_s:.2f} s "
            f"({result64.total_bits_flipped_track} bits flipped, track-driven; "
            f"{result64.total_bits_flipped_baseline} bits flipped, baseline -- "
            f"must match by construction)."
        )

        tally64 = result64.track_tallies[1]
        base64 = result64.baseline_tallies[1]
        m1, m2, m3 = st.columns(3)
        m1.metric("Uncorrectable words (track-driven)", tally64.uncorrectable_words)
        m2.metric("Uncorrectable words (independent baseline)", base64.uncorrectable_words)
        m3.metric("Events with >=1 uncorrectable word", tally64.events_with_uncorrectable)
        st.caption(
            "Compare this gap to the Monte Carlo tab's degree-1 bar: on "
            "this array it can never close by raising the interleave "
            "degree, since there is only one word per row -- the only "
            "lever left is choosing a wider ECC or a different row/word "
            "layout."
        )

        st.subheader("Multiplicity histogram by species")
        hist64_fig = go.Figure()
        for sp, color in [("alpha", COLOR_ALPHA), ("neutron", COLOR_NEUTRON)]:
            vals = result64.multiplicity_by_species.get(sp, [])
            if vals:
                hist64_fig.add_trace(
                    go.Histogram(
                        x=vals, name=sp, marker_color=color, opacity=0.75,
                        xbins=dict(start=-0.5, end=max(vals) + 1.5, size=1),
                    )
                )
        hist64_fig.update_layout(
            barmode="overlay",
            xaxis_title="Cells flipped per event (bit multiplicity)",
            yaxis_title="Event count",
            height=380,
            paper_bgcolor="#0e1117", plot_bgcolor="#0e1117", font_color="#fafafa",
            legend=dict(bgcolor="rgba(0,0,0,0)"),
        )
        components.html(hist64_fig.to_html(full_html=False, include_plotlyjs=True), height=400)
    else:
        st.info("Click 'Run 64-bit campaign' to execute the Monte Carlo campaign on the 32x64-bit array.")

# ---------------------------------------------------------------------------
# Tab 3: Assumptions & roadmap
# ---------------------------------------------------------------------------

with tab3:
    st.header("Assumptions & roadmap")
    st.warning(
        "**Every numeric parameter in this demo is illustrative, not "
        "calibrated** against any measured device, process, TCAD/SPICE "
        "simulation, or published dataset. Do not use any value here as a "
        "design or qualification number."
    )

    st.subheader("Parameter table")
    param_rows = []

    def add(section, key, value, unit, note=""):
        param_rows.append({"section": section, "parameter": key, "value": value, "unit": unit, "note": note})

    a = CFG["array"]
    add("array", "rows", a["rows"], "cells", "illustrative")
    add("array", "words_per_row", a["words_per_row"], "words", "illustrative")
    add("array", "cols_per_word", a["cols_per_word"], "bits (Hsiao 39,32)", "illustrative")
    add("array", "pitch_x", a["pitch_x_um"], "um", "illustrative")
    add("array", "pitch_y", a["pitch_y_um"], "um", "illustrative")
    add("array", "tap_spacing_rows", a["tap_spacing_rows"], "rows", "illustrative")
    add("collection", "depth", CFG["collection"]["depth_um"], "um", "illustrative")
    att = CFG["attention"]
    add("attention", "lambda", att["lambda_um"], "um", "illustrative (tuned, see config.yaml)")
    add("attention", "eta", att["eta"], "-", "illustrative")
    add("attention", "beta", att["beta"], "-", "illustrative (tuned, see config.yaml)")
    add("attention", "well_decay", att["well_decay_um"], "um", "illustrative")
    add("attention", "sparse_cutoff", att["sparse_cutoff_lambdas"], "x lambda", "illustrative")
    add("qcrit", "default", CFG["qcrit"]["default_fC"], "fC", "illustrative (tuned, see config.yaml)")
    sa = CFG["synthetic_alpha"]
    add("synthetic alpha", "range", sa["range_um"], "um", "illustrative, simple Bragg-like profile")
    add("synthetic alpha", "dQ/dx lo..hi", f"{sa['dqdx_lo_fC_per_um']}..{sa['dqdx_hi_fC_per_um']}", "fC/um", "illustrative")
    sn = CFG["synthetic_neutron"]
    add("synthetic neutron", "secondaries", f"{sn['secondaries_min']}..{sn['secondaries_max']}", "count", "illustrative")
    add("synthetic neutron", "secondary range", f"{sn['secondary_range_min_um']}..{sn['secondary_range_max_um']}", "um", "illustrative")
    add("synthetic neutron", "dQ/dx", f"{sn['dqdx_min_fC_per_um']}..{sn['dqdx_max_fC_per_um']}", "fC/um", "illustrative")
    cp = CFG["current_pulse"]
    add("current pulse", "tr / tf", f"{cp['tr_ps']} / {cp['tf_ps']}", "ps", "illustrative, display only")

    st.dataframe(pd.DataFrame(param_rows), use_container_width=True, height=500)

    st.subheader("Track JSON format (ray-tracer integration point)")
    st.code(
        '''{
  "event_id": "evt-0001",
  "species": "alpha",            // or "neutron"
  "segments": [
    {"p0_um": [x, y, z], "p1_um": [x, y, z], "dqdx_fC_per_um": 7.3},
    ...
  ]
}''',
        language="json",
    )
    st.markdown(
        "- Coordinates in micrometers, array-local frame: x along columns, "
        "y along rows (down the array), z = depth into silicon (z=0 at surface).\n"
        "- Each segment is a straight sub-track with constant dQ/dx; a curved "
        "or Bragg-varying track is a polyline of several segments.\n"
        "- Multiple segments can share one `event_id` (e.g. a neutron recoil "
        "vertex with several secondaries) so multi-cell upsets can be "
        "attributed to one physical event.\n"
        "- Loaded and validated by `mcu.tracks.load_tracks` -- see that module "
        "for the exact validation rules. Any ray tracer (e.g. Geant4/MRED-"
        "style) emitting this schema can replace the synthetic generators."
    )

    st.subheader("Roadmap (not implemented in this demo)")
    st.markdown(
        "- Plug in real ray-tracer output via the track JSON format above, "
        "in place of the synthetic alpha/neutron generators.\n"
        "- Bias-dependent single-event current pulse model (e.g. in the "
        "style of Kauppila et al.) in place of the generic double-exponential "
        "shown in the Single-event tab.\n"
        "- SPICE/TCAD calibration of the attention kernel's lambda/eta/beta "
        "against real charge-collection data.\n"
        "- SystemVerilog real-number cell models for circuit-level "
        "co-simulation ARE now built (see the 'Hardware (SystemVerilog)' "
        "tab) -- next: calibrate `rnm_cell.sv`'s C_NODE_FF/I_SAT so its "
        "effective Qcrit matches the Python model's (currently off by "
        "roughly 10x, reported honestly there).\n"
        "- Larger arrays and realistic floorplans (this demo: "
        f"{a['rows']}x{a['words_per_row'] * a['cols_per_word']} cells).\n"
        "- Stronger/alternate ECC (e.g. SEC-DED+ or BCH) for comparison "
        "against the Hsiao SECDED(39,32) used here."
    )
