"""Read domino half-cell pip faces from photographed cabinet rubbings.

Each half-cell has nine fixed engraving positions (a 3x3 lattice).  A lit dot
is an actual pip; a blank position reads zero pips.  The cabinet photograph is
described by a simple geometry map so the same reader serves the original
ledger capture and the independent repeat capture.
"""

from __future__ import annotations

import numpy as np

from .colour import luminance_from_frame
from .dominoes import CELLS, cell_id
from .frame import Frame
from .values import InputError, integer, mapping, value_range

# 3x3 pip lattice positions in unit half-cell coordinates.
LATTICE = ((0.25, 0.25), (0.5, 0.25), (0.75, 0.25),
           (0.25, 0.5), (0.5, 0.5), (0.75, 0.5),
           (0.25, 0.75), (0.5, 0.75), (0.75, 0.75))


def _grid(params):
    geometry = mapping(params.get("cabinet", {}), "Cabinet geometry")
    columns = integer(geometry.get("tray_columns", 7), "Trays per row", 1, 14)
    rows = integer(geometry.get("tray_rows", 2), "Tray rows", 1, 14)
    if columns * rows > 14:
        raise InputError("A double-six cabinet uses at most 14 trays.")
    margin_x = value_range(geometry.get("margin_x", 0.0), "Horizontal margin", 0.0, 0.45)
    margin_y = value_range(geometry.get("margin_y", 0.0), "Vertical margin", 0.0, 0.45)
    gap_x = value_range(geometry.get("tray_gap_x", 0.0), "Tray column gap", 0.0, 0.2)
    gap_y = value_range(geometry.get("tray_gap_y", 0.0), "Tray row gap", 0.0, 0.2)
    return columns, rows, margin_x, margin_y, gap_x, gap_y


def _cell_pixel(frame, tray, letter, columns, rows, margins, gaps):
    """Return the pixel (x, y) of every pip lattice site for one half-cell."""
    height, width = frame.shape
    mx, my = margins
    gx, gy = gaps
    tray_col, tray_row = tray % columns, tray // columns
    cell_w = (1.0 - 2 * mx) / (2 * columns)
    cell_h = (1.0 - 2 * my) / (2 * rows)
    origin_x = mx + tray_col * (2 * cell_w + gx * cell_w)
    origin_y = my + tray_row * (2 * cell_h + gy * cell_h)
    ci = CELLS.index(letter)
    col = ci % 2
    row = ci // 2
    x0 = origin_x + col * cell_w
    y0 = origin_y + row * cell_h
    points = []
    for ux, uy in LATTICE:
        x = int(round(width * (x0 + ux * cell_w)))
        y = int(round(height * (y0 + uy * cell_h)))
        points.append((min(max(x, 0), width - 1), min(max(y, 0), height - 1)))
    return points


def read_cabinet_faces(frame: Frame, params, *, allow_unknown=False):
    """Measure pip counts for every half-cell of a cabinet capture.

    ``allow_unknown`` lets the repeat reader return ``None`` for half-cells
    whose lattice sites fall outside the measured support (unphotographed).
    """
    columns, rows, mx, my, gx, gy = _grid(params)
    tray_count = columns * rows
    light, valid = luminance_from_frame(frame)
    threshold = value_range(params.get("pip_light_limit", 0.5),
                            "Pip luminance threshold", 0.01, 0.99)
    radius = integer(params.get("pip_radius_px", 1), "Pip sample radius", 0, 6)
    faces = {}
    diagnostics = []
    for tray in range(tray_count):
        for letter in CELLS:
            sites = _cell_pixel(frame, tray, letter, columns, rows, (mx, my), (gx, gy))
            lit = 0
            supported = 0
            for x, y in sites:
                window = light[max(0, y - radius):y + radius + 1,
                               max(0, x - radius):x + radius + 1]
                support = valid[max(0, y - radius):y + radius + 1,
                                max(0, x - radius):x + radius + 1]
                if not support.any():
                    continue
                supported += 1
                if np.nanmedian(window[support]) >= threshold:
                    lit += 1
            identifier = cell_id(tray, letter)
            if supported == 0:
                if not allow_unknown:
                    raise InputError(f"Half-cell {identifier} has no measured pixels.")
                faces[identifier] = None
                diagnostics.append({"cell": identifier, "lit": None, "sites": 0})
                continue
            if supported != 9 and not allow_unknown:
                raise InputError(
                    f"Half-cell {identifier} only shows {supported} of nine engraving sites."
                )
            faces[identifier] = lit
            diagnostics.append({"cell": identifier, "lit": lit, "sites": supported})
    return {"tray_count": tray_count, "faces": faces, "readings": diagnostics}
