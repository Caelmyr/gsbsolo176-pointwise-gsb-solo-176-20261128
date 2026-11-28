#!/usr/bin/env python3 -I
"""Exercise native seam selection and single-source groove width evidence."""
import sys
import tempfile
from pathlib import Path

for extra in ("/opt/pointwise-env/site-packages",):
    if Path(extra).is_dir() and extra not in sys.path:
        sys.path.append(extra)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from platejoin.demo import survey_frames
from platejoin.etch_overlap import overlap_ledger, overlap_width, native_width, plan_seam, seam_request
from platejoin.frame import Frame, Scene
from platejoin.values import InputError
from platejoin.store import WorkspaceStore
from platejoin.operations import reproduce
from platejoin.reviews import eligibility

PASS = 0


def check(name, condition, detail=""):
    global PASS
    assert condition, f"FAILED: {name} {detail}"
    PASS += 1
    print(f"ok - {name}")


def scene(i):
    base = survey_frames()[i].metadata
    return base


def make_frame(rgb, valid, i=0):
    return Frame(rgb.astype(np.uint8), valid.astype(bool), scene(i))


def synthetic_pair(height=40, width=60, holes_left=(), holes_right=()):
    rng = np.random.default_rng(7)
    rgb_l = rng.integers(60, 220, (height, width, 3))
    rgb_r = rgb_l.copy()
    # Right view carries a brightness ramp so edge differences vary across columns.
    ramp = np.linspace(0, 40, width, dtype=float)
    rgb_r = np.clip(rgb_r + ramp[None, :, None], 0, 255)
    vl = np.ones((height, width), bool)
    vr = np.ones((height, width), bool)
    for y, x in holes_left:
        vl[y, x] = False
    for y, x in holes_right:
        vr[y, x] = False
    return make_frame(rgb_l, vl, 0), make_frame(rgb_r, vr, 1)


# ---------------------------------------------------------------- legacy mode
left, right = synthetic_pair()
box = [10, 5, 40, 30]
legacy_report, legacy_arrays = overlap_ledger(left, right, {"points": [[10, 5], [40, 30]]})
check("legacy ledger keeps averaging guidance", "seam_columns" not in legacy_report["guidance"])
check("legacy ledger has no seam_rows table", "seam_rows" not in legacy_report)
check("legacy planes unchanged", set(legacy_arrays) == {"main", "support", "selection", "uncertain", "edge"})

# ------------------------------------------------------------- smooth seam DP
cands = list(range(box[0], box[2]))  # all columns left..right-1
smooth_report, smooth_arrays = overlap_ledger(
    left, right, {"points": [[10, 5], [40, 30]], "seam_mode": "smooth",
                  "candidate_columns": cands, "max_seam_step": 1})
seam_cols = smooth_report["guidance"]["seam_columns"]
check("one seam column per row", len(seam_cols) == box[3] - box[1] + 1)
check("seam columns inside candidate range", all(box[0] <= c <= box[2] - 1 for c in seam_cols))
steps = {abs(b - a) for a, b in zip(seam_cols, seam_cols[1:])}
check("adjacent seam rows differ by at most one column", max(steps) <= 1)

# Stitched values must equal native originals, never averages.
from platejoin.colour import luminance_from_frame
la, lvalid = luminance_from_frame(left)
rb, rvalid = luminance_from_frame(right)
for i, y in enumerate(range(box[1], box[3] + 1)):
    s = seam_cols[i]
    for x in range(box[0], s + 1):
        assert np.isclose(smooth_arrays["main"][y, x], la[y, x]), (y, x)
    for x in range(s + 1, box[2] + 1):
        assert np.isclose(smooth_arrays["main"][y, x], rb[y, x]), (y, x)
check("stitched pixels are native left/right values, never averages", True)
check("left_native plane marks left side", smooth_arrays["left_native"][box[1], box[0]])
check("right_native plane marks right side", smooth_arrays["right_native"][box[1], box[2]])

# DP optimality: total edge difference equals the best constrained path cost.
request = seam_request({"seam_mode": "smooth", "candidate_columns": cands, "max_seam_step": 1}, box)
plan = plan_seam(left, right, box, request)
brute = np.full((len(seam_cols), len(cands)), np.inf)
for j, s in enumerate(cands):
    brute[0, j] = abs(la[box[1], s] - rb[box[1], s + 1])
for i in range(1, len(seam_cols)):
    y = box[1] + i
    for j, s in enumerate(cands):
        brute[i, j] = abs(la[y, s] - rb[y, s + 1]) + min(
            brute[i - 1, k] for k in range(max(0, j - 1), min(len(cands), j + 2)))
check("reported total is the constrained minimum",
      np.isclose(plan["total_edge_difference"], brute[-1].min()))
check("report total matches plan",
      smooth_report["statistics"]["seam_total_edge_difference"] == plan["total_edge_difference"])

# Candidate subset is honoured.
subset = [box[0], box[0] + 4, box[2] - 5, box[2] - 1]
sub_report, _ = overlap_ledger(
    left, right, {"points": [[10, 5], [40, 30]], "candidate_columns": subset})
check("subset seam columns are members of the subset",
      all(c in subset for c in sub_report["guidance"]["seam_columns"]))

# Invalid candidate list rejected.
for bad in ({"candidate_columns": [12, 12, 30]},
            {"candidate_columns": [11, 39]},
            {"candidate_columns": [10, 15, 40]}):
    try:
        overlap_ledger(left, right, {"points": [[10, 5], [40, 30]], **bad})
        raise AssertionError("expected InputError for " + str(bad))
    except InputError:
        PASS += 1
print("ok - invalid candidate columns rejected")

# --------------------------------------------- missing native evidence blocks
# Every seam needs the left view at its seam column; remove the whole left row
# (including the box's left edge, the only all-right seam boundary) to block it.
hl, hr = synthetic_pair()
hl.valid[20, 10:41] = False
try:
    overlap_ledger(hl, hr, {"points": [[10, 5], [40, 30]], "candidate_columns": cands})
    raise AssertionError("expected failure from unmeasured seam options")
except InputError as exc:
    check("missing evidence reports what is lacking", "No usable seam" in str(exc), str(exc))

# Right-side gap: every seam needs the right view at the column just past the seam;
# remove that whole right row so no seam has a measured right edge.
hl2, hr2 = synthetic_pair()
hr2.valid[21, 10:41] = False
try:
    overlap_ledger(hl2, hr2, {"points": [[10, 5], [40, 30]], "candidate_columns": cands})
    raise AssertionError("expected right-side evidence failure")
except InputError as exc:
    check("right-side gap blocks every seam", "No usable seam" in str(exc), str(exc))

# Step limit disconnecting adjacent rows. A seam at s needs the left view
# measured on box_left..s and the right view on s+1..box_right. With box
# columns 2..6, seam 2's right span is 3..6 and seam 5's span is just column 6,
# so one blocked column cleanly isolates each seam without touching the other's
# required span.
sh, sw = 12, 9
box_l, box_r = 2, 6
small_rgb = np.full((sh, sw, 3), 120, np.uint8)
svl = np.ones((sh, sw), bool)
svr = np.ones((sh, sw), bool)
smeta = scene(0)
# Row 5: keep only seam column 2. Block left columns 3,4,5: seam 5 needs them
# on its left span; seam 2's left span is column 2 only.
svl[5, 3:6] = False
# Row 7: keep only seam column 5. Block right column 3: seam 2 needs columns
# 3..6 on its right side and fails; seam 5's single right column 6 is measured.
svr[7, 3] = False
sleft = Frame(small_rgb.copy(), svl, smeta)
sright = Frame(small_rgb.copy(), svr, smeta)
candidate_cols = [2, 5]
expected = {}
for y in (5, 6, 7):
    expected[y] = [
        s for s in candidate_cols
        if all(svl[y, c] for c in range(box_l, s + 1))
        and all(svr[y, c] for c in range(s + 1, box_r + 1))
    ]
# Row 6 bridges neither side: force it onto the small seam, so the jump to
# row 7's large seam must happen within one adjacent-row transition.
svl[6, 3:6] = False
sleft = Frame(small_rgb.copy(), svl, smeta)
expected[6] = [2]
assert expected == {5: [2], 6: [2], 7: [5]}, expected
try:
    overlap_ledger(sleft, sright, {"points": [[2, 5], [6, 7]],
                                   "candidate_columns": candidate_cols, "max_seam_step": 1})
    raise AssertionError("expected step-limit failure")
except InputError as exc:
    check("disconnected step limit reports failure", "step limit" in str(exc).lower(), str(exc))
# A larger step reconnects rows 6 and 7.
wide_report, _ = overlap_ledger(sleft, sright, {"points": [[2, 5], [6, 7]],
                                                "candidate_columns": candidate_cols, "max_seam_step": 3})
check("wider step reconnects the seam", len(wide_report["guidance"]["seam_columns"]) == 3)

# ------------------------------------------------------------ groove mode
# Carve a dark groove into both views at rows 12..14, columns 20..23 with bright edges.
gl, gr = synthetic_pair()
gl.rgb[12:15, 19:25] = np.array([30, 30, 30], dtype=np.uint8)
gr.rgb[12:15, 19:25] = np.array([30, 30, 30], dtype=np.uint8)
gl.rgb[12:15, [18, 25]] = np.array([230, 230, 230], dtype=np.uint8)
gr.rgb[12:15, [18, 25]] = np.array([230, 230, 230], dtype=np.uint8)
# A second narrow groove at columns 15..17 with bright edges 14 and 18, wholly
# left of every groove-mode seam (which is at column 23 or beyond on these rows).
gl.rgb[12:15, 15:18] = np.array([28, 28, 28], dtype=np.uint8)
gr.rgb[12:15, 15:18] = np.array([28, 28, 28], dtype=np.uint8)
gl.rgb[12:15, [14, 18]] = np.array([232, 232, 232], dtype=np.uint8)
gr.rgb[12:15, [14, 18]] = np.array([232, 232, 232], dtype=np.uint8)
segments = [{"row": 12, "start_column": 19, "end_column": 23},
            {"row": 13, "start_column": 19, "end_column": 23},
            {"row": 14, "start_column": 19, "end_column": 23}]
g_report, g_arrays = overlap_ledger(
    gl, gr, {"points": [[10, 5], [40, 30]], "seam_mode": "groove",
             "candidate_columns": cands, "groove_segments": segments})
g_seam = g_report["guidance"]["seam_columns"]
for row in (12, 13, 14):
    idx = row - 5
    check(f"groove row {row} seam keeps whole segment left-native", g_seam[idx] >= 23)
    entry = next(item for item in g_report["seam_rows"] if item["original_row"] == row)
    check(f"groove row {row} flagged left evidence", entry["groove_left_evidence"] is True)
check("groove mode records three segments", g_report["statistics"]["groove_segments_left_native"] == 3)

# Groove mode fails when left view misses a bright/dark pixel inside a segment.
gl_bad, gr_bad = synthetic_pair()
gl_bad.rgb[12:15, 19:25] = np.array([30, 30, 30], dtype=np.uint8)
gr_bad.rgb[12:15, 19:25] = np.array([30, 30, 30], dtype=np.uint8)
gl_bad.valid[13, 21] = False  # dark pixel missing in left view
try:
    overlap_ledger(gl_bad, gr_bad, {"points": [[10, 5], [40, 30]], "seam_mode": "groove",
                                    "candidate_columns": cands, "groove_segments": segments})
    raise AssertionError("expected groove evidence failure")
except InputError as exc:
    check("groove failure names missing left evidence", "left-original" in str(exc), str(exc))

# Groove mode fails when no seam can place the whole segment on the left (segment near right edge).
try:
    edge_segments = [{"row": 12, "start_column": 38, "end_column": 40},
                     {"row": 13, "start_column": 38, "end_column": 40},
                     {"row": 14, "start_column": 38, "end_column": 40}]
    overlap_ledger(gl, gr, {"points": [[10, 5], [40, 30]], "seam_mode": "groove",
                            "candidate_columns": cands, "groove_segments": edge_segments})
    raise AssertionError("expected groove placement failure")
except InputError as exc:
    check("segment without right bright in box rejected", "bright" in str(exc).lower(), str(exc))

# --------------------------------------------- groove review: same-source OK
# Review a transect whose narrow groove sits entirely left of the saved seam.
review_report, review_arrays = overlap_width(
    gl, gr, {"plate_finding": g_report["guidance"], "points": [[10, 13], [20, 13]], "dark_limit": 0.3})
grooves = review_report["grooves"]
# The narrow groove dark run cols 15..17 sits wholly left of the row-13 seam
# (column >= 23), so its bright edges (14 and 18) and every dark pixel are
# measured in the left original alone.
left_runs = [g for g in grooves if g["left_dark"] == 15 and g["right_dark"] == 17]
check("left-only groove found on transect", bool(left_runs))
run = left_runs[0]
check("left-only groove is single source", run["single_source"] is True)
check("confirmed width uses the original ruler",
      run["confirmed_width_mm"] == round((run["right_dark"] - run["left_dark"] + 1) * 0.025, 6))
check("confirmed source names left original", run["evidence_source"] == "left original")
check("review marks decision usable", review_report["decision"]["usable"] is True)
check("review statistics count confirmed run",
      review_report["statistics"]["confirmed_single_source_runs"] >= 1)

# --------------------------------------------- groove review: cross-source NOT confirmed
# Force a guide whose seam at row 13 lands inside the carved groove (col 21).
forced = [21] * (box[3] - box[1] + 1)
forced_guide = dict(g_report["guidance"])
forced_guide["seam_columns"] = forced
cut_report, cut_arrays = overlap_width(
    gl, gr, {"plate_finding": forced_guide, "points": [[10, 13], [30, 13]], "dark_limit": 0.3})
cross = [g for g in cut_report["grooves"] if g["left_dark"] <= 21 <= g["right_dark"]]
check("cross-source groove run detected", bool(cross))
crun = cross[0]
check("cross-source run not single source", crun["single_source"] is False)
check("cross-source run has no confirmed width", crun["confirmed_width_mm"] is None)
check("cross-source run keeps apparent width reading", crun["apparent_width_mm"] is not None)
check("cross-source run records original row", crun["cross_source_rows"] == [13])
check("cross_source overlay marks the seam", bool(cut_arrays["cross_source"].any()))
blocked_arrays = cut_arrays

# When every run is cross-source, decision unusable and verify blocked.
all_cross = all(not g["single_source"] for g in cut_report["grooves"])
if all_cross:
    check("fully cross-source review unusable", cut_report["decision"]["usable"] is False)

# --------------------------------------------------- native single-photo width
native_report, _ = native_width(gl, {"points": [[10, 13], [30, 13]], "dark_limit": 0.3})
n_runs = [g for g in native_report["grooves"] if 19 <= g["left_dark"] <= 24]
check("native width confirms groove", n_runs and n_runs[0]["single_source"] is True)
check("native report always single source", all(g["single_source"] for g in native_report["grooves"]))

# ------------------------------------------------- persistence and reproduction
with tempfile.TemporaryDirectory() as tmp:
    store = WorkspaceStore(tmp)
    ws = store.create_workspace("Seam test", "bench")
    handles = [store.add_capture(ws["id"], gl), store.add_capture(ws["id"], gr)]
    params = {"points": [[10, 5], [40, 30]], "seam_mode": "groove",
              "candidate_columns": cands, "groove_segments": segments}
    # Go through the same compute() path the web API uses, so the saved report
    # carries its captures block and reproduces byte-for-byte.
    from platejoin.operations import compute
    handles, params, full_report, full_arrays = compute(
        store, ws["id"], "plate-ledger", [h.id for h in handles], params)
    result = store.create_result(ws["id"], "plate-ledger", handles, params, full_report, full_arrays)
    check("seam finding saved with full seam + originals",
          result.report["guidance"]["seam_columns"] == g_seam and len(result.captures) == 2)
    replay = reproduce(store, result)
    check("saved seam finding reproduces exactly", replay["match"] is True)
    # Review with a confirmed groove finding.
    r2_report, r2_arrays = overlap_width(gl, gr, {"plate_finding": result.report["guidance"],
                                                  "points": [[10, 13], [20, 13]], "dark_limit": 0.3})
    r2 = store.create_result(ws["id"], "groove-review", handles,
                             {"plate_finding": result.report["guidance"],
                              "points": [[10, 13], [20, 13]], "dark_limit": 0.3}, r2_report, r2_arrays)
    elig = eligibility(r2, r2_arrays)
    check("single-source groove finding eligible to verify", elig["eligible"] is True, elig.get("reason"))
    # Cross-source finding must be blocked.
    r3 = store.create_result(ws["id"], "groove-review", handles,
                             {"plate_finding": forced_guide, "points": [[10, 13], [30, 13]], "dark_limit": 0.3},
                             cut_report, blocked_arrays)
    elig3 = eligibility(r3, blocked_arrays)
    if all_cross:
        check("cross-source groove finding blocked from verify", elig3["eligible"] is False)
        check("block reason names original row", "13" in elig3["reason"], elig3["reason"])
    else:
        check("partially cross-source review still has a confirmed groove elsewhere", elig3["eligible"] is True)
    # Legacy averaged finding stays reviewable under the generic four-pixel rule.
    legacy = store.create_result(ws["id"], "plate-ledger", handles,
                                 {"points": [[10, 5], [40, 30]]}, legacy_report, legacy_arrays)
    check("legacy averaged finding still eligible", eligibility(legacy, legacy_arrays)["eligible"] is True)

# --------------------------------------------------- demo frames end to end
frames = survey_frames()
dl, dr = frames[0], frames[1]
# Use a box that clears the demo support holes (left holes rows 141..145 and
# right holes rows 145..149) so every box row has a fully measured seam option.
dbox = [172, 102, 270, 140]
dcands = list(range(dbox[0], dbox[2]))
d_report, d_arrays = overlap_ledger(dl, dr, {"points": [[172, 102], [270, 140]],
                                             "candidate_columns": dcands})
check("demo workspace smooth seam computed",
      len(d_report["guidance"]["seam_columns"]) == dbox[3] - dbox[1] + 1)
dsteps = {abs(b - a) for a, b in zip(d_report["guidance"]["seam_columns"],
                                     d_report["guidance"]["seam_columns"][1:])}
check("demo seam respects step limit", max(dsteps) <= 1)
d_review, _ = overlap_width(dl, dr, {"plate_finding": d_report["guidance"],
                                     "points": [[183, 130], [252, 130]], "dark_limit": 0.3})
check("demo groove review returns provenance per run",
      all("evidence_source" in g and "original_row" in g for g in d_review["grooves"]))
check("demo review profile carries source labels",
      "evidence_source" in d_review["profile"])

print(f"\n{PASS} checks passed")
