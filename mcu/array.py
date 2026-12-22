"""SRAM array geometry, well-stripe segmentation, and a spatial hash over cells.

Simplification documented here (per the brief): each cell is represented by a
single sensitive-node point at the cell's geometric center. A real SRAM cell
has several diffusion nodes (two storage nodes, access transistors, etc.) at
different offsets; collapsing this to one point per cell is a deliberate
simplification for this illustrative demo, not a modeling claim.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ArrayGeometry:
    rows: int
    cols_per_word: int
    words_per_row: int
    pitch_x_um: float
    pitch_y_um: float
    tap_spacing_rows: int

    @property
    def cols(self) -> int:
        return self.cols_per_word * self.words_per_row

    @property
    def n_cells(self) -> int:
        return self.rows * self.cols

    @property
    def extent_um(self) -> tuple[float, float]:
        """(x_max, y_max) in um, x along columns, y along rows."""
        return (self.cols * self.pitch_x_um, self.rows * self.pitch_y_um)

    def cell_centers_um(self) -> np.ndarray:
        """Return array of shape (rows, cols, 2) with (x_um, y_um) of each
        cell's sensitive-node center. x is column position, y is row position.
        """
        col_idx = np.arange(self.cols)
        row_idx = np.arange(self.rows)
        x = (col_idx + 0.5) * self.pitch_x_um
        y = (row_idx + 0.5) * self.pitch_y_um
        xx, yy = np.meshgrid(x, y)  # xx, yy shape (rows, cols)
        return np.stack([xx, yy], axis=-1)

    def well_segment_id(self, row: int, col: int) -> int:
        """Well stripes run along columns (i.e. vertically down a column),
        split into separate segments by taps every tap_spacing_rows rows.
        Each column has its own stripe; segments are identified by
        (col, tap_block) so that cells in the same column AND the same
        tap-bounded block share a well segment.
        """
        tap_block = row // self.tap_spacing_rows
        return col * (self.rows // self.tap_spacing_rows + 2) + tap_block

    def well_segment_ids(self) -> np.ndarray:
        """Shape (rows, cols) int array of well-segment ids for every cell."""
        row_idx = np.arange(self.rows).reshape(-1, 1)
        col_idx = np.arange(self.cols).reshape(1, -1)
        tap_block = row_idx // self.tap_spacing_rows
        n_blocks = self.rows // self.tap_spacing_rows + 2
        return (col_idx * n_blocks + tap_block) * np.ones(
            (self.rows, self.cols), dtype=int
        )

    def tap_row_lines(self) -> list[int]:
        """Row indices (in um, y-coordinate of tap boundaries) for plotting."""
        lines = []
        r = 0
        while r <= self.rows:
            lines.append(r * self.pitch_y_um)
            r += self.tap_spacing_rows
        return lines

    def row_col_to_bit(self, row: int, col: int) -> tuple[int, int]:
        """Map a physical (row, col) to (word_index_within_row, bit_index_within_word)."""
        word = col // self.cols_per_word
        bit = col % self.cols_per_word
        return word, bit

    def flat_index(self, row: int, col: int) -> int:
        return row * self.cols + col


class SpatialHash:
    """Uniform grid spatial hash over cell centers for fast nearby-cell queries."""

    def __init__(self, geometry: ArrayGeometry, cell_size_um: float):
        self.geometry = geometry
        self.cell_size_um = cell_size_um
        centers = geometry.cell_centers_um().reshape(-1, 2)
        self.centers = centers
        bucket_x = np.floor(centers[:, 0] / cell_size_um).astype(int)
        bucket_y = np.floor(centers[:, 1] / cell_size_um).astype(int)
        self._buckets: dict[tuple[int, int], list[int]] = {}
        for idx, (bx, by) in enumerate(zip(bucket_x, bucket_y)):
            self._buckets.setdefault((bx, by), []).append(idx)

    def query_radius(self, point_xy: np.ndarray, radius_um: float) -> np.ndarray:
        """Return flat cell indices (into geometry's row-major flattening)
        whose center is within radius_um of point_xy. May include a few false
        positives beyond the radius in corner buckets; callers should still
        apply an exact distance check if the 1e-9 fC equivalence matters
        (the attention module does).
        """
        bx0 = int(np.floor((point_xy[0] - radius_um) / self.cell_size_um))
        bx1 = int(np.floor((point_xy[0] + radius_um) / self.cell_size_um))
        by0 = int(np.floor((point_xy[1] - radius_um) / self.cell_size_um))
        by1 = int(np.floor((point_xy[1] + radius_um) / self.cell_size_um))
        out = []
        for bx in range(bx0, bx1 + 1):
            for by in range(by0, by1 + 1):
                out.extend(self._buckets.get((bx, by), []))
        return np.array(out, dtype=int)
