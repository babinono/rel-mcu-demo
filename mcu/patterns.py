"""Manual bit-pattern injection: deterministic physical (row, col) footprints
for the "prove the ECC behaves correctly" demo tab.

These patterns are defined purely in PHYSICAL array space (adjacent cells on
the die), exactly like a real multi-cell upset footprint would be, and are
then run through the SAME interleave + ECC pipeline used for physics-driven
events (see `mcu.campaign.score_positions` / `mcu.ecc.classify_error_mask`).
This separates two different claims: "the physics produces these footprints"
(the attention/charge-sharing model) from "the ECC decodes these footprints
correctly" (this module) -- an audience of SEE/ECC experts cares about being
able to tell the two apart.
"""

from __future__ import annotations

PATTERN_CHOICES = ["single", "pair", "triple", "block2x2"]

PATTERN_LABELS = {
    "single": "1 bit",
    "pair": "2 adjacent bits",
    "triple": "3 in a row",
    "block2x2": "2x2 block",
}


def bit_pattern_positions(
    row0: int, col0: int, pattern: str, orientation: str = "horizontal"
) -> list[tuple[int, int]]:
    """Physical (row, col) cells struck by `pattern`, anchored at (row0, col0).

    - "single": one cell.
    - "pair": two physically adjacent cells (horizontal: same row, columns
      col0 and col0+1; vertical: same column, rows row0 and row0+1).
    - "triple": three physically adjacent cells in a line, same orientation
      rule as "pair".
    - "block2x2": a 2x2 block of cells (rows row0, row0+1 x cols col0, col0+1);
      orientation has no effect on this one.
    """
    if pattern == "single":
        return [(row0, col0)]
    if pattern == "pair":
        if orientation == "horizontal":
            return [(row0, col0), (row0, col0 + 1)]
        return [(row0, col0), (row0 + 1, col0)]
    if pattern == "triple":
        if orientation == "horizontal":
            return [(row0, col0 + i) for i in range(3)]
        return [(row0 + i, col0) for i in range(3)]
    if pattern == "block2x2":
        return [(row0 + dr, col0 + dc) for dr in (0, 1) for dc in (0, 1)]
    raise ValueError(f"unknown pattern {pattern!r}, expected one of {PATTERN_CHOICES}")


def pattern_extent(pattern: str, orientation: str = "horizontal") -> tuple[int, int]:
    """(n_rows, n_cols) bounding-box size of `pattern`, for validating that a
    chosen anchor (row0, col0) stays inside the array."""
    if pattern == "single":
        return (1, 1)
    if pattern == "pair":
        return (2, 1) if orientation == "vertical" else (1, 2)
    if pattern == "triple":
        return (3, 1) if orientation == "vertical" else (1, 3)
    if pattern == "block2x2":
        return (2, 2)
    raise ValueError(f"unknown pattern {pattern!r}, expected one of {PATTERN_CHOICES}")
