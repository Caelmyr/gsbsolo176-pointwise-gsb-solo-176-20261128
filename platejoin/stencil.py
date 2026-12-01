"""Stencil cutting sheet (Plate surface ledger) and back-photo verification (Plate surface repeat).

A stencil template is planned on a single original photograph:

* cells whose linear luminance is at most the dark threshold are original character
  strokes and are cut open so paint can pass;
* lighter cells are plate material that must stay behind;
* the four-sided border ring is always retained;
* light cells enclosed by strokes ("hearts" / counters) must stay connected to the
  border through retained material, or the piece is an unsupported island that falls
  out during cutting and cannot be accepted;
* only the work-card bridge cells (original dark cells) may be deliberately kept as
  tie bars;
* fixtures hide listed original cells; a clamp is independently provable only when
  every heart reaches the frame using cells visible to that one fixture alone, so two
  back photos can never be combined into one proof.
"""
from collections import deque
from itertools import combinations

import numpy as np

from .colour import rgb_luma
from .etch_overlap import overlap_box, saved_box, scoped
from .values import InputError, integer, rounded, value_range

NEIGHBOURS = ((1, 0), (-1, 0), (0, 1), (0, -1))
MAX_BRIDGE_CELLS = 12
MAX_FIXTURES = 8
DARK_LIMIT = 0.20


def _window(shape, box):
    height, width = shape
    left, top, right, bottom = box
    if not (0 <= left <= right < width and 0 <= top <= bottom < height):
        raise InputError("The stencil window must lie inside the original detector grid.")
    if right - left < 3 or bottom - top < 3:
        raise InputError("The stencil window needs at least three rows and three columns.")
    return left, top, right, bottom


def _to_local(points, box, label):
    cells = set()
    for item in points:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise InputError(f"{label} cells must be [column, row] pairs.")
        x = integer(item[0], f"{label} column", box[0], box[2])
        y = integer(item[1], f"{label} row", box[1], box[3])
        if (x, y) in cells:
            raise InputError(f"{label} lists the cell {x},{y} more than once.")
        cells.add((x, y))
    return cells


def _border_set(box):
    left, top, right, bottom = box
    border = set()
    for x in range(left, right + 1):
        border.add((x, top))
        border.add((x, bottom))
    for y in range(top, bottom + 1):
        border.add((left, y))
        border.add((right, y))
    return border


def _enclosed_hearts(retained, box):
    """4-connected light components that never touch the retained border ring."""
    left, top, right, bottom = box
    height, width = bottom - top + 1, right - left + 1
    seen = np.zeros((height, width), dtype=bool)
    border = {(x - left, y - top) for (x, y) in _border_set(box)}
    hearts = []
    for r in range(height):
        for c in range(width):
            gx, gy = left + c, top + r
            if not retained[gy, gx] or seen[r, c]:
                continue
            queue = deque([(r, c)])
            seen[r, c] = True
            component = []
            touches_border = False
            while queue:
                cr, cc = queue.popleft()
                component.append((left + cc, top + cr))
                if (cr, cc) in border:
                    touches_border = True
                for dr, dc in NEIGHBOURS:
                    nr, nc = cr + dr, cc + dc
                    if not (0 <= nr < height and 0 <= nc < width) or seen[nr, nc]:
                        continue
                    if retained[top + nr, left + nc]:
                        seen[nr, nc] = True
                        queue.append((nr, nc))
            if not touches_border:
                hearts.append(component)
    return hearts


def _hearts_reach_border(retained, visible, hearts, box):
    """Return {heart_index: border_reachable} using retained cells visible to one fixture."""
    material = retained & visible
    border = _border_set(box)
    result = {}
    for index, heart in enumerate(hearts):
        starts = [cell for cell in heart if material[cell[1], cell[0]]]
        if not starts:
            result[index] = False
            continue
        seen = set(starts)
        queue = deque(starts)
        reached = False
        while queue:
            x, y = queue.popleft()
            if (x, y) in border:
                reached = True
                break
            for dx, dy in NEIGHBOURS:
                neighbour = (x + dx, y + dy)
                if neighbour in seen:
                    continue
                nx, ny = neighbour
                if 0 <= ny < material.shape[0] and 0 <= nx < material.shape[1] and material[ny, nx]:
                    seen.add(neighbour)
                    queue.append(neighbour)
        result[index] = reached
    return result


def _plan_stencil(frame, params):
    box = _window(frame.shape, overlap_box(frame, params))
    left, top, right, bottom = box
    limit = value_range(params.get("dark_limit", DARK_LIMIT), "Maximum original stroke linear light", 0.001, 0.95)
    light = rgb_luma(frame.rgb)
    region, outline = scoped(frame.shape, box)
    measured = region & frame.valid
    if not measured.any():
        raise InputError("The stencil window has no measured original pixels.")
    dark = region & frame.valid & (light <= limit)
    border = _border_set(box)
    border_conflicts = sorted(cell for cell in border if dark[cell[1], cell[0]])

    bridge_cells = _to_local(params.get("bridge_cells", ()), box, "Bridge")
    if len(bridge_cells) > MAX_BRIDGE_CELLS:
        raise InputError(f"A work card may list at most {MAX_BRIDGE_CELLS} bridge cells.")
    not_dark = sorted(cell for cell in bridge_cells if not dark[cell[1], cell[0]])
    if not_dark:
        raise InputError(f"Bridge cell {not_dark[0][0]},{not_dark[0][1]} is not an original dark stroke cell.")
    on_border = sorted(cell for cell in bridge_cells if cell in border)
    if on_border:
        raise InputError(f"Bridge cell {on_border[0][0]},{on_border[0][1]} already belongs to the retained border.")

    fixtures_raw = params.get("fixtures", [])
    if not isinstance(fixtures_raw, list) or not fixtures_raw:
        raise InputError("List at least one fixture and the original cells it hides.")
    if len(fixtures_raw) > MAX_FIXTURES:
        raise InputError(f"At most {MAX_FIXTURES} fixtures may be compared on one cutting sheet.")
    fixtures = []
    for entry in fixtures_raw:
        if not isinstance(entry, dict):
            raise InputError("Each fixture needs a name and the hidden original cells.")
        name = str(entry.get("name", "")).strip() or f"fixture {len(fixtures) + 1}"
        hidden = _to_local(entry.get("hidden_cells", ()), box, f"Fixture {name}")
        outside = sorted(cell for cell in hidden if cell not in bridge_cells)
        if outside:
            raise InputError(
                f"Fixture {name} hides {outside[0][0]},{outside[0][1]}, which is not an eligible bridge cell."
            )
        fixtures.append({"name": name[:60], "hidden_cells": sorted(hidden)})

    # The border ring is always retained, even if the original photograph read dark there.
    border_mask = np.zeros(frame.shape, dtype=bool)
    for x, y in border:
        border_mask[y, x] = True
    cut_strokes = dark & ~border_mask
    base_retained = (~cut_strokes) & region
    base_hearts = _enclosed_hearts(base_retained, box)

    candidates = []
    bridge_list = sorted(bridge_cells)
    for size in range(len(bridge_list) + 1):
        for kept_tuple in combinations(bridge_list, size):
            kept = set(kept_tuple)
            retained = base_retained.copy()
            for x, y in kept:
                retained[y, x] = True
            reach = _hearts_reach_border(retained, np.ones_like(retained), base_hearts, box)
            if not all(reach.values()):
                continue
            fixture_results = []
            self_proof = 0
            for fixture in fixtures:
                visible = np.ones(frame.shape, dtype=bool)
                for x, y in fixture["hidden_cells"]:
                    visible[y, x] = False
                reach = _hearts_reach_border(retained, visible, base_hearts, box)
                provable = all(reach.values())
                self_proof += int(provable)
                fixture_results.append({
                    "fixture": fixture["name"],
                    "hidden_bridge_cells": [list(cell) for cell in fixture["hidden_cells"]],
                    "hearts_independently_proved": int(sum(reach.values())),
                    "heart_count": len(base_hearts),
                    "self_sufficient": provable,
                })
            candidates.append({
                "kept_bridges": sorted(kept),
                "masked_stroke_cells": len(kept),
                "self_proving_fixtures": self_proof,
                "fixture_results": fixture_results,
            })

    if not candidates:
        decision = {
            "usable": False,
            "verdict": "unworkable",
            "reason": "No combination of the listed bridge cells keeps every enclosed heart connected to the frame.",
        }
        chosen = {"kept_bridges": [], "masked_stroke_cells": 0, "self_proving_fixtures": 0,
                  "fixture_results": [], "candidate_count": 0}
    else:
        # Primary objective: mask as few original strokes as possible.
        # Secondary objective: maximise clamps that prove every heart on their own photo.
        ranked = sorted(candidates, key=lambda item: (item["masked_stroke_cells"], -item["self_proving_fixtures"]))
        best = ranked[0]
        chosen = dict(best)
        chosen["candidate_count"] = len(candidates)
        minimum_mask = best["masked_stroke_cells"]
        chosen["equivalent_minimal_plans"] = sum(1 for item in ranked if item["masked_stroke_cells"] == minimum_mask)
        max_proof = max(item["self_proving_fixtures"] for item in candidates)
        if best["self_proving_fixtures"] == len(fixtures):
            tradeoff = (
                "No conflict: the minimum-mask sheet already lets every fixture prove all hearts on its own back photo."
            )
        else:
            richer = next((item for item in candidates if item["self_proving_fixtures"] > best["self_proving_fixtures"]), None)
            if richer is None:
                tradeoff = (
                    f"The two aims do not conflict on this card: no sheet lets more than "
                    f"{best['self_proving_fixtures']} fixture(s) self-prove, so the minimum-mask sheet is also the most provable."
                )
            else:
                tradeoff = (
                    f"Conflicting aims: the minimum-mask sheet keeps {minimum_mask} original stroke cell(s) and lets "
                    f"{best['self_proving_fixtures']} of {len(fixtures)} fixtures self-prove. Keeping "
                    f"{richer['masked_stroke_cells']} stroke cells would let {richer['self_proving_fixtures']} fixtures self-prove, "
                    "but masks extra original strokes, so this sheet protects minimum stroke masking first."
                )
        decision = {
            "usable": True,
            "verdict": "workable",
            "reason": (
                f"Kept {best['masked_stroke_cells']} original dark cells as tie bars; "
                f"{best['self_proving_fixtures']} of {len(fixtures)} fixtures prove every heart without a second photo."
            ),
            "tradeoff": tradeoff,
            "maximum_self_proving_fixtures_available": max_proof,
        }

    kept_bridges = set(chosen.get("kept_bridges", ()))
    template_retained = base_retained.copy()
    for x, y in kept_bridges:
        template_retained[y, x] = True
    cut_open = region & ~template_retained
    bridge_mask = np.zeros(frame.shape, dtype=bool)
    for x, y in bridge_cells:
        bridge_mask[y, x] = True
    kept_bridge_mask = np.zeros(frame.shape, dtype=bool)
    for x, y in kept_bridges:
        kept_bridge_mask[y, x] = True
    heart_mask = np.zeros(frame.shape, dtype=bool)
    for heart in base_hearts:
        for x, y in heart:
            heart_mask[y, x] = True

    cell_rows = []
    for y in range(top, bottom + 1):
        for x in range(left, right + 1):
            cell_rows.append({
                "column": x, "row": y,
                "linear_light": rounded(float(light[y, x]), 6) if frame.valid[y, x] else None,
                "original_cell": "dark-stroke" if dark[y, x] else "light-material",
                "border_cell": (x, y) in border,
                "eligible_bridge": (x, y) in bridge_cells,
                "kept_bridge": (x, y) in kept_bridges,
                "template": "retained" if template_retained[y, x] else "cut-open",
            })

    alternatives = [
        {
            "kept_bridge_cells": [list(cell) for cell in item["kept_bridges"]],
            "masked_stroke_cells": item["masked_stroke_cells"],
            "self_proving_fixtures": item["self_proving_fixtures"],
        }
        for item in candidates[:24]
    ]

    report = {
        "title": "Plate surface ledger · stencil cutting sheet",
        "annotation": outline,
        "statistics": {
            "window_cells": int(region.sum()),
            "measured_cells": int(measured.sum()),
            "dark_stroke_cells": int(dark.sum()),
            "border_dark_conflicts": len(border_conflicts),
            "eligible_bridge_cells": len(bridge_cells),
            "enclosed_hearts": len(base_hearts),
            "kept_bridge_cells": len(kept_bridges),
            "cut_open_cells": int(cut_open.sum()),
            "retained_cells": int(template_retained.sum()),
            "masked_original_strokes": len(kept_bridges),
            "self_proving_fixtures": chosen.get("self_proving_fixtures", 0),
            "fixture_count": len(fixtures),
            "workable_plans_evaluated": len(candidates),
        },
        "guidance": {
            "bounds_xyxy": list(box), "grid": list(frame.shape),
            "orientation": frame.metadata.orientation, "scale_mm": frame.metadata.mm_per_pixel,
            "dark_limit": limit,
            "bridge_cells": [list(cell) for cell in bridge_list],
            "fixtures": fixtures,
            "hearts": [[list(cell) for cell in heart] for heart in base_hearts],
            "kept_bridge_cells": [list(cell) for cell in sorted(kept_bridges)],
            # Carried inside the saved guidance so a repeat finding can reopen it through the
            # standard saved-finding selector without needing the surrounding report tables.
            "stencil_cells": cell_rows,
        },
        "decision": decision,
        "fixture_verification": chosen.get("fixture_results", []),
        "plan_alternatives": alternatives,
        "stencil_cells": cell_rows,
        "legend": (
            "Dark cells at or below the linear-light limit are cut open except kept bridge cells; "
            "light cells and the border are retained. A fixture proves the sheet only if every heart "
            "reaches the frame through cells visible in that single back photo."
        ),
    }
    arrays = {
        "main": np.where(measured, light, np.nan),
        "support": measured,
        "selection": cut_open,
        "path": kept_bridge_mask,
        "edge": bridge_mask & ~kept_bridge_mask,
        "bare_substrate": heart_mask,
        "uncertain": region & ~frame.valid,
    }
    return report, arrays


def stencil_ledger(frame, params):
    return _plan_stencil(frame, params)


def _observed_material(back, box, limit):
    region, _ = scoped(back.shape, box)
    measured = region & back.valid
    light = rgb_luma(back.rgb)
    # Back lighting: bright cells are open holes, dark cells are solid retained material.
    bright = measured & (light > limit)
    retained = measured & (light <= limit)
    return region, measured, light, bright, retained


def stencil_repeat(frame, params):
    saved = params.get("stencil_finding")
    if not isinstance(saved, dict):
        raise InputError("Choose the saved stencil cutting sheet to verify.")
    box = saved_box(frame, saved)
    guide = saved
    limit = value_range(guide.get("dark_limit", DARK_LIMIT), "Stored stencil light threshold", 0.001, 0.95)
    region, measured, light, bright, retained_photo = _observed_material(frame, box, limit)
    left, top, right, bottom = box
    border = _border_set(box)

    bridge_cells = {tuple(cell) for cell in guide.get("bridge_cells", ())}
    planned_kept = {tuple(cell) for cell in guide.get("kept_bridge_cells", ())}
    planned_hearts = [[tuple(cell) for cell in heart] for heart in guide.get("hearts", ())]

    # Recover the planned template directly from the stored window.
    original_dark = set()
    original_light = set()
    for row in guide.get("stencil_cells", ()):
        cell = (row["column"], row["row"])
        if row["original_cell"] == "dark-stroke":
            original_dark.add(cell)
        else:
            original_light.add(cell)
    if not original_dark and not original_light:
        raise InputError("The saved stencil sheet does not carry its original cell classification.")

    miscuts = []
    blocked = []
    unknown_cells = []
    for y in range(top, bottom + 1):
        for x in range(left, right + 1):
            cell = (x, y)
            if cell in border or not measured[y, x]:
                if not measured[y, x] and cell not in border:
                    unknown_cells.append({"column": x, "row": y, "reason": "back photo does not measure this cell"})
                continue
            if cell in original_light:
                # Original material must remain; a bright cell here means it was cut through.
                if bright[y, x]:
                    miscuts.append({"column": x, "row": y, "observed": "open-hole",
                                    "planned": "retained-material", "reason": "original light cell cut open"})
            elif cell in original_dark:
                if cell in bridge_cells:
                    continue  # any eligible work-card bridge may serve as the actual tie bar
                if retained_photo[y, x]:
                    blocked.append({"column": x, "row": y, "observed": "solid-material",
                                    "planned": "cut-open", "reason": "unregistered original stroke left blocked"})

    # Heart connectivity through the actually retained, actually photographed material.
    heart_rows = []
    disconnected = []
    incomplete_hearts = False
    for index, heart in enumerate(planned_hearts, 1):
        visible_retained = np.zeros(frame.shape, dtype=bool)
        visible_retained[retained_photo] = True
        reach = _hearts_reach_border(visible_retained, np.ones(frame.shape, dtype=bool), [heart], box)
        connected = reach[0]
        observed_heart = [cell for cell in heart if measured[cell[1], cell[0]]]
        if len(observed_heart) != len(heart):
            incomplete_hearts = True
        heart_rows.append({
            "heart": index, "cells": len(heart), "observed_cells": len(observed_heart),
            "connected_to_frame": connected,
        })
        if not connected:
            # Distinguish a proven break from a break that could run through an unphotographed cell.
            unknown_neighbours = any(
                0 <= y + dy < frame.shape[0] and 0 <= x + dx < frame.shape[1]
                and not measured[y + dy, x + dx]
                for (x, y) in heart for dx, dy in NEIGHBOURS
            )
            disconnected.append({
                "heart": index,
                "status": "unphotographed connection possible" if unknown_neighbours else "proven disconnected",
            })
            if unknown_neighbours:
                incomplete_hearts = True

    confirmed_faults = bool(miscuts or blocked or any(item["status"] == "proven disconnected" for item in disconnected))
    if confirmed_faults:
        verdict, usable = "reject", False
        reason = "The back photo proves a mis-cut, a blocked unregistered stroke or a heart detached from the frame."
    elif unknown_cells or incomplete_hearts:
        verdict, usable = "incomplete", False
        reason = "No fault is proven, but missing back-photo cells leave one or more checks undecided; retake the hidden cells."
    else:
        verdict, usable = "pass", True
        reason = "Every planned check is proven by this single back photo."

    report = {
        "title": "Plate surface repeat · stencil back-photo verification",
        "annotation": [[left, top], [right, top], [right, bottom], [left, bottom]],
        "statistics": {
            "window_cells": int(region.sum()), "measured_cells": int(measured.sum()),
            "open_hole_cells": int(bright.sum()), "solid_material_cells": int(retained_photo.sum()),
            "unmeasured_cells": int((region & ~frame.valid).sum()),
            "miscut_light_cells": len(miscuts), "blocked_stroke_cells": len(blocked),
            "eligible_bridge_cells": len(bridge_cells), "planned_kept_bridges": len(planned_kept),
            "hearts_checked": len(planned_hearts), "hearts_connected": sum(1 for row in heart_rows if row["connected_to_frame"]),
        },
        "decision": {"usable": usable, "verdict": verdict, "reason": reason},
        "mis_cuts": miscuts,
        "blocked_strokes": blocked,
        "unmeasured": unknown_cells,
        "heart_connectivity": heart_rows,
        "disconnected_hearts": disconnected,
        "legend": (
            "Back-lit cells above the stored light threshold are open holes; cells at or below it are solid "
            "retained material. Original light cells must stay solid, unregistered dark strokes must be open, "
            "and every original heart must share an edge with solid material reaching the frame."
        ),
    }
    arrays = {
        "main": np.where(measured, light, np.nan),
        "support": measured,
        "selection": bright,
        "path": retained_photo,
        "edge": np.zeros(frame.shape, dtype=bool),
        "bare_substrate": _mask_of(frame.shape, planned_hearts),
        "uncertain": region & ~frame.valid,
    }
    # Mark concrete faults as overlays for the saved view.
    for item in miscuts:
        arrays["edge"][item["row"], item["column"]] = True
    for item in blocked:
        arrays["edge"][item["row"], item["column"]] = True
    return report, arrays


def _mask_of(shape, groups):
    mask = np.zeros(shape, dtype=bool)
    for group in groups:
        for x, y in group:
            mask[y, x] = True
    return mask
