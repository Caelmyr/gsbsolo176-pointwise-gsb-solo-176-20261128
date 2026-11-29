"""Double-six domino cabinet reconstruction and repeat verification.

Cabinet geometry used throughout
--------------------------------
A double-six set has 28 tiles, one for every unordered pair (a, b) with
0 <= a <= b <= 6.  The cabinet holds 14 trays ("托格"); every tray is a 2x2
block of four half-cells covered by exactly two whole tiles, each spanning an
adjacent pair of cells.  A 2x2 block has exactly two tilings:

* horizontal ``H``: pairs (a,b) and (c,d)
* vertical   ``V``: pairs (a,c) and (b,d)

where cell order is ``a`` top-left, ``b`` top-right, ``c`` bottom-left and
``d`` bottom-right.  Tiles never cross tray boundaries, so the 14 trays are
independent and a cabinet layout is a choice of H/V for each tray (2**14
candidates at most), filtered by the physical constraint that the 28 placed
tiles are exactly the distinct tiles of one double-six set.

Phase 1 (Plate surface ledger) knows the pip count of every half-cell and a
list of promised demo pairs (adjacent cells inside one tray).  A demo is
honoured exactly when its two cells are the two ends of one placed tile.

Phase 2 (Plate surface repeat) only knows independently re-photographed cell
readings (unknown cells allowed) and lift rubbings: for every tested tray one
tile covering the top-left cell was lifted and the two indented positions are
the ends of that tile.  Untested trays and unphotographed cells stay unknown.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product

PIPS = range(7)
CELLS = ("a", "b", "c", "d")  # top-left, top-right, bottom-left, bottom-right
TILINGS = {
    # tiling -> list of cell pairs covering the 2x2 block
    "H": (("a", "b"), ("c", "d")),
    "V": (("a", "c"), ("b", "d")),
}
# Adjacent unordered cell pairs that can ever be one tile inside a tray.
ADJACENT = frozenset(
    [("a", "b"), ("c", "d"), ("a", "c"), ("b", "d")]
)
DOUBLE_SIX = frozenset((a, b) for a in PIPS for b in range(a, 7))


def tile_type(first, second):
    """Canonical unordered domino identity (a, b) with a <= b."""
    return tuple(sorted((int(first), int(second))))


def cell_id(tray, cell):
    return f"t{tray}{cell}"


def split_cell(identifier):
    """Parse identifiers like ``t3c`` into (tray index, cell letter)."""
    if not isinstance(identifier, str) or len(identifier) < 3 or identifier[0] != "t":
        raise ValueError(f"Bad half-cell id {identifier!r}; expected t#<a|b|c|d>.")
    letter = identifier[-1]
    if letter not in CELLS:
        raise ValueError(f"Bad half-cell id {identifier!r}; cell must be one of {CELLS}.")
    try:
        tray = int(identifier[1:-1])
    except ValueError as exc:
        raise ValueError(f"Bad half-cell id {identifier!r}; tray index missing.") from exc
    return tray, letter


def _normalise_faces(raw, tray_count):
    """Turn a {cell_id: pips|None} mapping into per-tray 2x2 value tables."""
    faces = [[None] * 4 for _ in range(tray_count)]
    index = {letter: i for i, letter in enumerate(CELLS)}
    for identifier, value in raw.items():
        tray, letter = split_cell(identifier)
        if not 0 <= tray < tray_count:
            raise ValueError(f"Cell {identifier} is outside the {tray_count}-tray cabinet.")
        if value is None:
            continue
        if not isinstance(value, int) or value not in PIPS:
            raise ValueError(f"Pip count for {identifier} must be an integer 0..6 or null.")
        faces[tray][index[letter]] = value
    return faces


def _normalise_promises(raw, tray_count):
    """Validate demo promises as canonical (cell_id, cell_id) adjacent pairs."""
    promises = []
    seen = set()
    for entry in raw or []:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            raise ValueError(f"Demo promise {entry!r} must be a pair of half-cell ids.")
        left, right = sorted(entry)
        tray_l, cell_l = split_cell(left)
        tray_r, cell_r = split_cell(right)
        if tray_l != tray_r or not 0 <= tray_l < tray_count:
            raise ValueError(f"Demo promise {entry!r} must join two cells of one tray.")
        pair = tuple(sorted((cell_l, cell_r)))
        if pair not in ADJACENT:
            raise ValueError(f"Demo promise {entry!r} joins non-adjacent half-cells.")
        key = (tray_l, pair)
        if key in seen:
            continue
        seen.add(key)
        promises.append((tray_l, pair, (left, right)))
    return promises


def _normalise_lifts(raw, tray_count):
    """Validate lift rubbings: tested tray -> indented adjacent cell pair."""
    lifts = {}
    for entry in raw or []:
        tray = entry["tray"]
        if not isinstance(tray, int) or not 0 <= tray < tray_count:
            raise ValueError(f"Lift test tray {tray!r} is out of range.")
        pair = entry.get("ends")
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"Lift test for tray {tray} needs two end cell ids.")
        left, right = sorted(pair)
        tray_l, cell_l = split_cell(left)
        tray_r, cell_r = split_cell(right)
        if tray_l != tray or tray_r != tray:
            raise ValueError(f"Lift ends {pair!r} must both sit in tray {tray}.")
        canon = tuple(sorted((cell_l, cell_r)))
        if canon not in ADJACENT:
            raise ValueError(f"Lift ends {pair!r} are not adjacent half-cells.")
        # The lifted tile is always drawn from the top-left half-cell.
        if "a" not in canon:
            raise ValueError(f"Lift ends {pair!r} must include top-left cell a.")
        if tray in lifts:
            raise ValueError(f"Tray {tray} has more than one lift rubbing.")
        lifts[tray] = canon
    return lifts


@dataclass(frozen=True)
class Placement:
    tile: tuple            # canonical (a, b), a <= b
    cells: tuple           # (cell_id, cell_id) in ascending id order
    tray: int

    def public(self):
        return {"tile": list(self.tile), "cells": list(self.cells), "tray": self.tray}


@dataclass
class Layout:
    """One full physical cabinet arrangement consistent with the readings."""

    tilings: tuple                 # H/V choice per tray
    faces: list                    # completed 2x2 pip tables (None entries possible)
    placements: tuple = ()         # 28 Placement records
    fulfilled: tuple = ()          # demo promise indices actually liftable
    restores_original: bool = False
    keeps_promises: bool = False

    def placement_map(self):
        return {cell: placement for placement in self.placements for cell in placement.cells}

    def public(self, promises=None):
        data = {
            "tilings": list(self.tilings),
            "faces": {
                cell_id(tray, CELLS[i]): value
                for tray, table in enumerate(self.faces)
                for i, value in enumerate(table)
                if value is not None
            },
            "tiles": [placement.public() for placement in self.placements],
            "fulfilled_promises": list(self.fulfilled),
        }
        if promises is not None:
            data["demo_promises"] = [list(pair) for pair in promises]
        return data


def _build_layout(tilings, faces, promises, complete=False):
    """Construct a Layout from chosen per-tray tilings.

    ``complete`` means every cell was photographed: then the 28 placed tiles
    must be exactly the distinct double-six set.  With unknown cells the known
    tile identities only have to stay pairwise distinct.
    """
    placements = []
    used = set()
    for tray, mode in enumerate(tilings):
        table = faces[tray]
        for left_cell, right_cell in TILINGS[mode]:
            i, j = CELLS.index(left_cell), CELLS.index(right_cell)
            left_value, right_value = table[i], table[j]
            cells = tuple(sorted((cell_id(tray, left_cell), cell_id(tray, right_cell))))
            if left_value is None or right_value is None:
                placements.append(Placement(("?", "?"), cells, tray))
                continue
            identity = tile_type(left_value, right_value)
            if identity in used:
                return None
            used.add(identity)
            placements.append(Placement(identity, cells, tray))
    if complete and (used != DOUBLE_SIX or len(placements) != 28):
        return None
    fulfilled = []
    if promises:
        paired = {tuple(sorted(placement.cells)) for placement in placements}
        for index, (tray, pair, _raw_pair) in enumerate(promises):
            ids = tuple(sorted((cell_id(tray, pair[0]), cell_id(tray, pair[1]))))
            if ids in paired:
                fulfilled.append(index)
    return Layout(tuple(tilings), [list(table) for table in faces],
                  tuple(placements), tuple(fulfilled))


def enumerate_layouts(faces, tray_count, promises=(), lifts=None, original_faces=None):
    """Enumerate every full layout compatible with the given evidence.

    Each tray independently offers H and V; lift rubbings pin the tiling of a
    tested tray, and observed faces constrain the distinct-tile requirement.
    """
    lifts = lifts or {}
    complete = not any(value is None for table in faces for value in table)
    options = []
    for tray in range(tray_count):
        if tray in lifts:
            required_pair = lifts[tray]
            modes = [mode for mode, pairs in TILINGS.items() if required_pair in pairs]
            if not modes:
                return []
            options.append(modes)
        else:
            options.append(["H", "V"])

    layouts = []
    for choice in product(*options):
        layout = _build_layout(choice, faces, promises, complete=complete)
        if layout is None:
            continue
        if original_faces is not None:
            layout.restores_original = all(
                table[i] is None or table[i] == original_faces[tray][i]
                for tray, table in enumerate(faces) for i in range(4)
            )
            layout.keeps_promises = (not promises) or len(layout.fulfilled) == len(promises)
        layouts.append(layout)
    return layouts


def _require_complete(faces, tray_count):
    missing = [
        cell_id(tray, CELLS[i])
        for tray, table in enumerate(faces) for i, value in enumerate(table)
        if value is None
    ]
    if missing:
        raise ValueError(
            "The original ledger must give every half-cell a pip count; missing: " + ", ".join(missing)
        )


def solve_ledger(payload):
    """Phase 1: reconstruct the cabinet from the complete original rubbing."""
    tray_count = int(payload.get("tray_count", 14))
    if tray_count <= 0:
        raise ValueError("tray_count must be positive.")
    faces = _normalise_faces(payload["faces"], tray_count)
    _require_complete(faces, tray_count)
    promises = _normalise_promises(payload.get("promises", []), tray_count)
    layouts = enumerate_layouts(faces, tray_count, promises)
    if not layouts:
        return {
            "status": "no-layout",
            "reason": "No tiling of the 2x2 trays uses the 28 distinct double-six tiles.",
            "tray_count": tray_count,
            "faces": payload["faces"],
        }
    best = max(len(layout.fulfilled) for layout in layouts)
    winners = [layout for layout in layouts if len(layout.fulfilled) == best]
    winners.sort(key=lambda item: item.tilings)
    primary, alternate = winners[0], None
    primary_map = primary.placement_map()
    for candidate in winners[1:]:
        if candidate.placement_map() != primary_map:
            alternate = candidate
            break
    promise_rows = [
        {"promise": list(raw), "honoured": index in primary.fulfilled}
        for index, (_tray, _pair, raw) in enumerate(promises)
    ]
    return {
        "status": "restored",
        "tray_count": tray_count,
        "compatible_layouts": len(layouts),
        "maximum_demos": best,
        "promised_demos": len(promises),
        "demo_results": promise_rows,
        "primary": primary.public([raw for (_t, _p, raw) in promises]),
        "alternate": alternate.public([raw for (_t, _p, raw) in promises]) if alternate else None,
        "alternate_available": alternate is not None,
    }


def verify_repeat(payload):
    """Phase 2: test repeat readings and lift rubbings against the saved order.

    The saved finding carries the demos it actually committed to (the subset of
    circled pairs that were liftable in the chosen layout) in
    ``original.saved_demos``.  Verification requires every compatible layout to
    restore all original faces and to keep every *committed* demo.  Circled
    pairs that the finding never promised remain context only.
    """
    tray_count = int(payload.get("tray_count", 14))
    original = payload["original"]
    original_faces = _normalise_faces(original["faces"], tray_count)
    _require_complete(original_faces, tray_count)
    all_promises = _normalise_promises(original.get("promises", []), tray_count)
    if "saved_demos" in original:
        committed = _normalise_promises(original["saved_demos"], tray_count)
        committed_keys = {(tray, pair) for tray, pair, _ in committed}
        promise_keys = {(tray, pair) for tray, pair, _ in all_promises}
        unknown = [key for key in committed_keys if key not in promise_keys]
        if unknown:
            raise ValueError("saved_demos contains a pair that was not circled in the ledger.")
        promises = committed
    else:
        # Without an explicit saved list, treat every circled pair as promised.
        promises = all_promises
    observed = _normalise_faces(payload.get("observed_faces", {}), tray_count)
    lifts = _normalise_lifts(payload.get("lift_tests", []), tray_count)

    # Observed pip counts must not contradict the original paper faces.
    conflicts = [
        cell_id(tray, CELLS[i])
        for tray, table in enumerate(observed)
        for i, value in enumerate(table)
        if value is not None and original_faces[tray][i] is not None
        and value != original_faces[tray][i]
    ]

    # Complete the face table: unknown cells keep None and are free in search.
    layouts = enumerate_layouts(
        observed, tray_count, promises, lifts=lifts, original_faces=original_faces
    )
    if not layouts:
        return {
            "status": "no-layout",
            "reason": "The repeat receipt cannot be explained by one physical double-six set.",
            "reading_conflicts": conflicts,
            "tray_count": tray_count,
        }
    restore_ok = all(layout.restores_original for layout in layouts)
    promise_ok = all(layout.keeps_promises for layout in layouts)
    any_failure = all(
        (not layout.restores_original) or (not layout.keeps_promises) for layout in layouts
    )
    if restore_ok and promise_ok:
        verdict = "verified"
    elif any_failure:
        verdict = "unqualified"
    else:
        verdict = "inconclusive"
    return {
        "status": verdict,
        "tray_count": tray_count,
        "compatible_layouts": len(layouts),
        "reading_conflicts": conflicts,
        "all_layouts_restore_original_faces": restore_ok,
        "all_layouts_keep_promised_demos": promise_ok,
        "tested_trays": sorted(lifts),
        "layout_checks": [
            {
                "tilings": list(layout.tilings),
                "restores_original_faces": layout.restores_original,
                "keeps_promised_demos": layout.keeps_promises,
                "fulfilled_promises": list(layout.fulfilled),
            }
            for layout in layouts
        ],
        "examples": {
            "best": max(
                layouts,
                key=lambda item: (item.restores_original, item.keeps_promises, len(item.fulfilled)),
            ).public(),
        },
    }
