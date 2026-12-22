"""Monte Carlo campaign: track-driven upsets vs an independent-bit-flip
baseline, scored through ECC at several interleave degrees.

RNG discipline: one master seed produces a numpy SeedSequence, which is
spawned into independent per-event child sequences (two per event: one for
track generation, one for the "same total bit count" independent baseline).
No global RNG state (`np.random.seed`) is used anywhere, so campaigns are
reproducible and events are statistically independent of each other and of
evaluation order.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from mcu.array import ArrayGeometry, SpatialHash
from mcu.attention import sparse_attention
from mcu.ecc import N_TOTAL, ECCCode, classify_error_mask
from mcu.interleave import InterleaveMap
from mcu.tracks import discretize_segments, synthetic_alpha, synthetic_neutron

UNCORRECTABLE_OUTCOMES = {"detected_uncorrectable", "silent_miscorrection"}


@dataclass
class EventRecord:
    event_id: str
    species: str
    n_flipped: int
    flipped_rowcols: list[tuple[int, int]]


@dataclass
class DegreeTally:
    degree: int
    clean_words: int = 0
    corrected_words: int = 0
    detected_uncorrectable_words: int = 0
    silent_miscorrection_words: int = 0
    events_with_uncorrectable: int = 0

    @property
    def uncorrectable_words(self) -> int:
        return self.detected_uncorrectable_words + self.silent_miscorrection_words


@dataclass
class CampaignResult:
    n_events: int
    track_tallies: dict[int, DegreeTally]
    baseline_tallies: dict[int, DegreeTally]
    multiplicity_by_species: dict[str, list[int]] = field(default_factory=dict)
    total_bits_flipped_track: int = 0
    total_bits_flipped_baseline: int = 0
    wall_time_s: float = 0.0


def _geometry_from_cfg(cfg: dict, array_key: str = "array") -> ArrayGeometry:
    a = cfg[array_key]
    return ArrayGeometry(
        rows=a["rows"],
        cols_per_word=a["cols_per_word"],
        words_per_row=a["words_per_row"],
        pitch_x_um=a["pitch_x_um"],
        pitch_y_um=a["pitch_y_um"],
        tap_spacing_rows=a["tap_spacing_rows"],
    )


def _flipped_cells(charge_fC: np.ndarray, qcrit_fC: float) -> list[tuple[int, int]]:
    rows_idx, cols_idx = np.nonzero(charge_fC > qcrit_fC)
    return list(zip(rows_idx.tolist(), cols_idx.tolist()))


def run_one_event(
    rng: np.random.Generator,
    event_id: str,
    species: str,
    geometry: ArrayGeometry,
    spatial_hash: SpatialHash,
    cfg: dict,
    qcrit_fC: float,
) -> tuple[EventRecord, np.ndarray]:
    """Generate one track, compute attention-weighted charge, return the
    event record plus the raw charge grid (for single-event app display)."""
    step_um = cfg["discretization"]["step_um"]
    depth_um = cfg["collection"]["depth_um"]
    extent = geometry.extent_um

    if species == "alpha":
        acfg = dict(cfg["synthetic_alpha"])
        acfg["_step_um"] = step_um
        track = synthetic_alpha(rng, event_id, extent, acfg)
    else:
        ncfg = dict(cfg["synthetic_neutron"])
        ncfg["_step_um"] = step_um
        track = synthetic_neutron(rng, event_id, extent, ncfg)

    mids, lens, dqs = discretize_segments(track, step_um)
    result = sparse_attention(
        geometry, mids, dqs, cfg["attention"], depth_um, spatial_hash=spatial_hash
    )
    flipped = _flipped_cells(result.charge_fC, qcrit_fC)
    record = EventRecord(event_id, species, len(flipped), flipped)
    return record, result.charge_fC


def independent_baseline_positions(
    rng: np.random.Generator, rows: int, cols: int, k: int
) -> list[tuple[int, int]]:
    """k uniformly random, distinct (row, col) cells across the whole array."""
    if k == 0:
        return []
    n_cells = rows * cols
    k = min(k, n_cells)
    flat = rng.choice(n_cells, size=k, replace=False)
    return [(int(idx // cols), int(idx % cols)) for idx in flat]


def score_positions(
    positions: list[tuple[int, int]],
    row_stride: int,
    interleave_maps: dict[int, InterleaveMap],
    n_total: int = N_TOTAL,
) -> dict[int, dict[tuple[int, int], np.ndarray]]:
    """For each interleave degree, group flipped physical (row,col) positions
    into per-(row, word) n_total-bit error masks via that degree's interleave
    map (n_total defaults to the 39-bit codeword used by the default array).
    """
    out: dict[int, dict[tuple[int, int], np.ndarray]] = {}
    for degree, imap in interleave_maps.items():
        words: dict[tuple[int, int], np.ndarray] = {}
        for row, col in positions:
            w, b = imap.word_bit(col)
            key = (row, w)
            if key not in words:
                words[key] = np.zeros(n_total, dtype=int)
            words[key][b] = 1
        out[degree] = words
    return out


def _tally_words(
    words_by_degree: dict[int, dict[tuple[int, int], np.ndarray]],
    tallies: dict[int, DegreeTally],
    ecc: ECCCode | None = None,
) -> None:
    classify = ecc.classify_error_mask if ecc is not None else classify_error_mask
    for degree, words in words_by_degree.items():
        tally = tallies[degree]
        event_uncorrectable = False
        for mask in words.values():
            outcome = classify(mask)
            if outcome == "clean":
                tally.clean_words += 1
            elif outcome == "corrected":
                tally.corrected_words += 1
            elif outcome == "detected_uncorrectable":
                tally.detected_uncorrectable_words += 1
                event_uncorrectable = True
            else:
                tally.silent_miscorrection_words += 1
                event_uncorrectable = True
        if event_uncorrectable:
            tally.events_with_uncorrectable += 1


def run_campaign(
    cfg: dict,
    qcrit_fC: float | None = None,
    n_events: int | None = None,
    array_key: str = "array",
    campaign_key: str = "campaign",
    ecc: ECCCode | None = None,
) -> CampaignResult:
    """Run a Monte Carlo campaign against the array config at cfg[array_key]
    and campaign config at cfg[campaign_key], scoring through `ecc` (defaults
    to the module-level 39-bit code, matching the original single-array
    behavior exactly)."""
    import time

    t0 = time.perf_counter()
    geometry = _geometry_from_cfg(cfg, array_key)
    ccfg = cfg[campaign_key]
    n_total = ecc.n_total if ecc is not None else N_TOTAL
    qcrit_fC = qcrit_fC if qcrit_fC is not None else cfg["qcrit"]["default_fC"]
    n_events = n_events if n_events is not None else ccfg["n_events"]
    alpha_fraction = ccfg["alpha_fraction"]
    degrees = ccfg["interleave_degrees"]
    master_seed = ccfg["master_seed"]

    lam = cfg["attention"]["lambda_um"]
    cutoff = cfg["attention"]["sparse_cutoff_lambdas"] * lam
    spatial_hash = SpatialHash(geometry, cell_size_um=cutoff)

    interleave_maps = {
        d: InterleaveMap(geometry.words_per_row, geometry.cols_per_word, d)
        for d in degrees
    }

    track_tallies = {d: DegreeTally(d) for d in degrees}
    baseline_tallies = {d: DegreeTally(d) for d in degrees}
    multiplicity: dict[str, list[int]] = {"alpha": [], "neutron": []}
    total_track_bits = 0
    total_baseline_bits = 0

    seed_seq = np.random.SeedSequence(master_seed)
    child_seqs = seed_seq.spawn(n_events * 2)

    for i in range(n_events):
        track_rng = np.random.default_rng(child_seqs[2 * i])
        baseline_rng = np.random.default_rng(child_seqs[2 * i + 1])

        species = "alpha" if track_rng.uniform() < alpha_fraction else "neutron"
        record, _charge = run_one_event(
            track_rng, f"evt-{i:05d}", species, geometry, spatial_hash, cfg, qcrit_fC
        )
        multiplicity[species].append(record.n_flipped)
        total_track_bits += record.n_flipped

        baseline_positions = independent_baseline_positions(
            baseline_rng, geometry.rows, geometry.cols, record.n_flipped
        )
        total_baseline_bits += len(baseline_positions)

        track_words = score_positions(record.flipped_rowcols, geometry.cols, interleave_maps, n_total)
        baseline_words = score_positions(baseline_positions, geometry.cols, interleave_maps, n_total)

        _tally_words(track_words, track_tallies, ecc)
        _tally_words(baseline_words, baseline_tallies, ecc)

    elapsed = time.perf_counter() - t0
    return CampaignResult(
        n_events=n_events,
        track_tallies=track_tallies,
        baseline_tallies=baseline_tallies,
        multiplicity_by_species=multiplicity,
        total_bits_flipped_track=total_track_bits,
        total_bits_flipped_baseline=total_baseline_bits,
        wall_time_s=elapsed,
    )
