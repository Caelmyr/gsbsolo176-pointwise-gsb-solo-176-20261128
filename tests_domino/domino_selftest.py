"""Generate a synthetic double-six cabinet and exercise both ledger phases."""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from platejoin.dominoes import (  # noqa: E402
    ADJACENT, CELLS, DOUBLE_SIX, TILINGS, cell_id, solve_ledger, verify_repeat,
)

TRAY_COUNT = 14


def build_cabinet(rng):
    """Place the 28 distinct tiles on 14 trays; return faces, tilings, edges."""
    tiles = [list(tile) for tile in DOUBLE_SIX]
    rng.shuffle(tiles)
    faces = {}
    tilings = []
    edges = []
    for tray in range(TRAY_COUNT):
        mode = rng.choice(["H", "V"])
        tilings.append(mode)
        first, second = tiles[2 * tray], tiles[2 * tray + 1]
        rng.shuffle(first)
        rng.shuffle(second)
        (e1, e2) = TILINGS[mode]
        table = {e1[0]: first[0], e1[1]: first[1], e2[0]: second[0], e2[1]: second[1]}
        for letter in CELLS:
            faces[cell_id(tray, letter)] = table[letter]
        edges.append([tuple(sorted(e1)), tuple(sorted(e2))])
    return faces, tilings, edges


def main():
    rng = random.Random(20261129)
    faces, tilings, edges = build_cabinet(rng)
    tilings = tuple(tilings)

    # Three promises on genuine tile edges (always honourable) plus one promise
    # on an adjacent edge that is a tile edge only under the other tiling.
    good_trays = rng.sample(range(TRAY_COUNT), 3)
    promises = []
    for tray in good_trays:
        pair = rng.choice(edges[tray])
        promises.append(sorted((cell_id(tray, pair[0]), cell_id(tray, pair[1]))))
    awkward = next(t for t in range(TRAY_COUNT) if t not in good_trays)
    cross_edge = next(iter(ADJACENT - set(edges[awkward])))
    promises.append(sorted((cell_id(awkward, cross_edge[0]),
                            cell_id(awkward, cross_edge[1]))))

    ledger = {"tray_count": TRAY_COUNT, "faces": faces, "promises": promises}
    result = solve_ledger(ledger)
    print("phase1 status:", result["status"])
    print("compatible layouts:", result["compatible_layouts"])
    print("maximum demos:", result["maximum_demos"], "of", result["promised_demos"])
    for row in result["demo_results"]:
        print("  ", row)
    assert result["status"] == "restored"
    assert result["maximum_demos"] == 3
    primary_tiles = {tuple(t["tile"]) for t in result["primary"]["tiles"]}
    assert primary_tiles == DOUBLE_SIX
    assert len(result["primary"]["tiles"]) == 28
    # The awkward promise must be the one dropped.
    assert result["demo_results"][-1]["honoured"] is False
    assert all(row["honoured"] for row in result["demo_results"][:3])

    # Lift rubbings consistent with the saved primary layout: every tested tray
    # lifts the tile that covers its top-left half-cell.
    saved_tilings = tuple(result["primary"]["tilings"])
    saved_demos = [row["promise"] for row in result["demo_results"] if row["honoured"]]
    assert len(saved_demos) == 3

    def lifts_for(mode_sequence, trays):
        lifts = []
        for tray in trays:
            edge = next(pair for pair in TILINGS[mode_sequence[tray]] if "a" in pair)
            lifts.append({"tray": tray,
                          "ends": sorted((cell_id(tray, edge[0]), cell_id(tray, edge[1])))})
        return lifts

    full_lifts = lifts_for(saved_tilings, range(TRAY_COUNT))
    original_order = {"faces": faces, "promises": promises, "saved_demos": saved_demos}
    repeat = {
        "tray_count": TRAY_COUNT,
        "original": original_order,
        "observed_faces": dict(faces),
        "lift_tests": full_lifts,
    }
    verdict_a = verify_repeat(repeat)
    print("phase2a verdict:", verdict_a["status"], "layouts:", verdict_a["compatible_layouts"])
    assert verdict_a["status"] == "verified"

    # Partial repeat: half the cell photos and half the lift tests.  Unknowns
    # leave room for rearrangements, so the honest verdict is inconclusive.
    partial_faces = {k: v for i, (k, v) in enumerate(sorted(faces.items())) if i % 2 == 0}
    verdict_b = verify_repeat({**repeat, "observed_faces": partial_faces,
                               "lift_tests": full_lifts[::2]})
    print("phase2b verdict:", verdict_b["status"], "layouts:", verdict_b["compatible_layouts"])
    assert verdict_b["status"] == "inconclusive"

    # Same half photos, but every tray lift-tested: tilings are fully pinned,
    # so every compatible layout must restore the original faces and demos.
    verdict_b2 = verify_repeat({**repeat, "observed_faces": partial_faces,
                                "lift_tests": full_lifts})
    print("phase2b2 verdict:", verdict_b2["status"], "layouts:", verdict_b2["compatible_layouts"])
    assert verdict_b2["status"] == "verified"
    assert verdict_b2["all_layouts_restore_original_faces"]
    assert verdict_b2["all_layouts_keep_promised_demos"]

    # Rearrange a committed-demo tray to the opposite tiling with two fresh,
    # distinct tiles (the tiles from the other 13 trays stay untouched).
    victim = good_trays[0]
    used_types = set()
    for tray in range(TRAY_COUNT):
        if tray == victim:
            continue
        for pair in edges[tray]:
            used_types.add(tuple(sorted((faces[cell_id(tray, pair[0])],
                                          faces[cell_id(tray, pair[1])]))))
    spare = sorted(DOUBLE_SIX - used_types)
    assert len(spare) == 2
    opposite = "V" if saved_tilings[victim] == "H" else "H"
    e1, e2 = TILINGS[opposite]
    reordered = dict(faces)
    for edge, tile in zip((e1, e2), spare):
        for letter, value in zip(edge, tile):
            reordered[cell_id(victim, letter)] = value
    new_edge = next(pair for pair in TILINGS[opposite] if "a" in pair)
    bad_lift = [{"tray": victim,
                 "ends": sorted((cell_id(victim, new_edge[0]),
                                 cell_id(victim, new_edge[1])))}]
    # Observe only the four rearranged cells and the one lift: enough to pin
    # the new tiling, which necessarily breaks the committed demo on this tray.
    verdict_c = verify_repeat({
        "tray_count": TRAY_COUNT,
        "original": original_order,
        "observed_faces": {k: reordered[k] for k in
                           [cell_id(victim, letter) for letter in CELLS]},
        "lift_tests": bad_lift,
    })
    print("phase2c verdict:", verdict_c["status"], "layouts:", verdict_c["compatible_layouts"])
    assert verdict_c["status"] == "unqualified"
    assert all(not check["keeps_promised_demos"] for check in verdict_c["layout_checks"])

    # Nearly no evidence: a single lift and no cell photos is underdetermined.
    verdict_d = verify_repeat({
        "tray_count": TRAY_COUNT,
        "original": original_order,
        "observed_faces": {},
        "lift_tests": full_lifts[:1],
    })
    print("phase2d verdict:", verdict_d["status"], "layouts:", verdict_d["compatible_layouts"])
    assert verdict_d["status"] == "inconclusive"

    # A direct reading contradiction with the original paper can never verify.
    clash = dict(faces)
    clash[cell_id(0, "a")] = (clash[cell_id(0, "a")] + 1) % 7
    verdict_e = verify_repeat({**repeat, "observed_faces": clash})
    print("phase2e verdict:", verdict_e["status"], "conflicts:",
          verdict_e["reading_conflicts"][:3])
    assert cell_id(0, "a") in verdict_e["reading_conflicts"]
    assert verdict_e["status"] in ("no-layout", "unqualified")

    out = Path(__file__).resolve().parent / "synthetic_ledger.json"
    out.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", out)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
