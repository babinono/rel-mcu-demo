"""Physics-weighted "attention" heads mapping track charge onto cell charge.

IMPORTANT: this is NOT a trained neural network and has no learned weights.
"Attention" here means the same mathematical pattern as transformer attention
(a query position, a set of keys, a kernel that weights key contributions by
distance) applied to a fixed, hand-written physical kernel:

    Q_i = sum_k  dqdx_k * ds_k * eta * exp(-r_perp(i,k)^2 / (2 * lambda^2))
          + well term (see below)

where i indexes a cell (the "query": its sensitive-node position) and k
indexes a discretized track sub-step (a "key": its position and dq = dqdx*ds).
r_perp(i,k) is the lateral (x,y-plane) distance between cell i's center and
sub-step k's midpoint. Charge deposited outside the collection depth window
[0, depth_um] in z is excluded entirely (not weighted down -- dropped).

Dense attention evaluates every cell against every sub-step. Sparse attention
uses a spatial hash to only evaluate cells within `cutoff_lambdas * lambda` of
each sub-step. Both apply the SAME hard cutoff (beyond which the Gaussian
term is truncated to exactly zero), so sparse and dense direct-term results
agree exactly (to floating-point, see tests) -- the cutoff is part of the
model's definition, not an approximation sparse introduces. A real Gaussian
has nonzero tails beyond this cutoff; truncating it is itself an
illustrative simplification, documented here.

Well term: cells in the SAME well segment as a struck segment (see
mcu.array.ArrayGeometry.well_segment_id) additionally receive
    beta * Q_segment_total * exp(-d / well_decay_um)
where Q_segment_total is the total collected charge deposited in that well
segment (same z-window and charge, independent of cutoff) and d is the
distance (um, along the row/y direction) from the cell to the charge-weighted
y-centroid of the deposit within that segment. This term is cheap (one pass
per struck segment) and is computed identically for dense and sparse.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from mcu.array import ArrayGeometry, SpatialHash


@dataclass
class AttentionResult:
    charge_fC: np.ndarray  # shape (rows, cols)
    cells_evaluated: int  # cell-step (or cell-segment) distance evaluations performed
    elapsed_s: float


def _filter_by_depth(mids_xyz: np.ndarray, dqs: np.ndarray, depth_um: float):
    if mids_xyz.shape[0] == 0:
        return mids_xyz, dqs
    z = mids_xyz[:, 2]
    mask = (z >= 0.0) & (z <= depth_um)
    return mids_xyz[mask], dqs[mask]


def _well_term(
    geometry: ArrayGeometry,
    mids_xyz: np.ndarray,
    dqs: np.ndarray,
    beta: float,
    well_decay_um: float,
) -> np.ndarray:
    """Compute the well-funneling term for every cell. Shared by dense and
    sparse (cheap: O(struck segments), not O(cells x steps))."""
    rows, cols = geometry.rows, geometry.cols
    out = np.zeros((rows, cols))
    if mids_xyz.shape[0] == 0:
        return out

    seg_ids_grid = geometry.well_segment_ids()  # (rows, cols)

    col_idx = np.clip(
        (mids_xyz[:, 0] / geometry.pitch_x_um).astype(int), 0, cols - 1
    )
    row_idx = np.clip(
        (mids_xyz[:, 1] / geometry.pitch_y_um).astype(int), 0, rows - 1
    )
    n_blocks = rows // geometry.tap_spacing_rows + 2
    step_seg_ids = col_idx * n_blocks + (row_idx // geometry.tap_spacing_rows)

    struck_segments = np.unique(step_seg_ids)
    for seg_id in struck_segments:
        mask = step_seg_ids == seg_id
        q_total = float(dqs[mask].sum())
        if q_total <= 0:
            continue
        y_positions = mids_xyz[mask, 1]
        centroid_y = float(np.average(y_positions, weights=dqs[mask]))

        cell_mask = seg_ids_grid == seg_id
        if not cell_mask.any():
            continue
        row_grid, _ = np.meshgrid(
            np.arange(rows), np.arange(cols), indexing="ij"
        )
        cell_y = (row_grid + 0.5) * geometry.pitch_y_um
        d = np.abs(cell_y - centroid_y)
        contribution = beta * q_total * np.exp(-d / well_decay_um)
        out[cell_mask] += contribution[cell_mask]
    return out


def dense_attention(
    geometry: ArrayGeometry,
    mids_xyz: np.ndarray,
    dqs: np.ndarray,
    cfg: dict,
    depth_um: float,
) -> AttentionResult:
    t0 = time.perf_counter()
    mids_xyz, dqs = _filter_by_depth(mids_xyz, dqs, depth_um)

    lam = cfg["lambda_um"]
    eta = cfg["eta"]
    beta = cfg["beta"]
    well_decay = cfg["well_decay_um"]
    cutoff = cfg["sparse_cutoff_lambdas"] * lam

    centers = geometry.cell_centers_um()  # (rows, cols, 2)
    rows, cols = geometry.rows, geometry.cols
    charge = np.zeros((rows, cols))
    n_eval = rows * cols * mids_xyz.shape[0]

    if mids_xyz.shape[0] > 0:
        cx = centers[..., 0].reshape(-1)  # (N,)
        cy = centers[..., 1].reshape(-1)
        mx = mids_xyz[:, 0]  # (M,)
        my = mids_xyz[:, 1]
        # (N, M) pairwise squared distances
        dx = cx[:, None] - mx[None, :]
        dy = cy[:, None] - my[None, :]
        r2 = dx * dx + dy * dy
        within = r2 <= cutoff * cutoff
        weights = np.where(within, np.exp(-r2 / (2.0 * lam * lam)), 0.0)
        contrib = (weights * (dqs[None, :] * eta)).sum(axis=1)
        charge = contrib.reshape(rows, cols)

    charge += _well_term(geometry, mids_xyz, dqs, beta, well_decay)
    elapsed = time.perf_counter() - t0
    return AttentionResult(charge_fC=charge, cells_evaluated=n_eval, elapsed_s=elapsed)


def sparse_attention(
    geometry: ArrayGeometry,
    mids_xyz: np.ndarray,
    dqs: np.ndarray,
    cfg: dict,
    depth_um: float,
    spatial_hash: SpatialHash | None = None,
) -> AttentionResult:
    t0 = time.perf_counter()
    mids_xyz, dqs = _filter_by_depth(mids_xyz, dqs, depth_um)

    lam = cfg["lambda_um"]
    eta = cfg["eta"]
    beta = cfg["beta"]
    well_decay = cfg["well_decay_um"]
    cutoff = cfg["sparse_cutoff_lambdas"] * lam

    rows, cols = geometry.rows, geometry.cols
    charge = np.zeros((rows, cols))
    n_eval = 0

    if spatial_hash is None:
        spatial_hash = SpatialHash(geometry, cell_size_um=cutoff)

    flat_charge = charge.reshape(-1)
    for k in range(mids_xyz.shape[0]):
        point = mids_xyz[k, :2]
        dq = dqs[k]
        candidates = spatial_hash.query_radius(point, cutoff)
        if candidates.size == 0:
            continue
        cand_xy = spatial_hash.centers[candidates]
        dx = cand_xy[:, 0] - point[0]
        dy = cand_xy[:, 1] - point[1]
        r2 = dx * dx + dy * dy
        within = r2 <= cutoff * cutoff
        idx = candidates[within]
        w = np.exp(-r2[within] / (2.0 * lam * lam))
        np.add.at(flat_charge, idx, dq * eta * w)
        n_eval += candidates.size

    charge = flat_charge.reshape(rows, cols)
    charge += _well_term(geometry, mids_xyz, dqs, beta, well_decay)
    elapsed = time.perf_counter() - t0
    return AttentionResult(charge_fC=charge, cells_evaluated=n_eval, elapsed_s=elapsed)
