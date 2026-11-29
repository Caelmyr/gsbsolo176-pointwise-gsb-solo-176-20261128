"""End-to-end test: cabinet image -> ledger API -> saved finding -> repeat API."""
import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from platejoin.web import create_app  # noqa: E402
from platejoin.dominoes import CELLS, DOUBLE_SIX, TILINGS, cell_id  # noqa: E402

# Standard 3x3 domino pip patterns (index order matches cabinet_io.LATTICE).
PATTERNS = {
    0: [],
    1: [4],
    2: [0, 8],
    3: [0, 4, 8],
    4: [0, 2, 6, 8],
    5: [0, 2, 4, 6, 8],
    6: [0, 3, 6, 2, 5, 8],
}
WIDTH, HEIGHT = 560, 320
TRAY_COLUMNS, TRAY_ROWS = 7, 2
CELL_W, CELL_H = WIDTH // 14, HEIGHT // 4


def lattice_xy(tray, letter, site):
    col = tray % TRAY_COLUMNS * 2 + CELLS.index(letter) % 2
    row = tray // TRAY_COLUMNS * 2 + CELLS.index(letter) // 2
    ux, uy = ((0.25, 0.5, 0.75)[site % 3], (0.25, 0.5, 0.75)[site // 3])
    return int((col + ux) * CELL_W), int((row + uy) * CELL_H)


def cabinet_image(faces, hidden_cells=()):
    rgb = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)  # dark metal
    support = np.ones((HEIGHT, WIDTH), dtype=bool)
    for identifier, value in faces.items():
        if value is None:
            continue
        tray, letter = identifier[1:-1], identifier[-1]
        tray = int(tray)
        for site in PATTERNS[value]:
            x, y = lattice_xy(tray, letter, site)
            rgb[max(0, y - 2):y + 3, max(0, x - 2):x + 3] = 240
    for identifier in hidden_cells:
        tray = int(identifier[1:-1])
        letter = identifier[-1]
        col = tray % TRAY_COLUMNS * 2 + CELLS.index(letter) % 2
        row = tray // TRAY_COLUMNS * 2 + CELLS.index(letter) // 2
        support[row * CELL_H:(row + 1) * CELL_H, col * CELL_W:(col + 1) * CELL_W] = False
    return rgb, support


def upload(client, workspace_id, rgb, support):
    photo = io.BytesIO()
    Image.fromarray(rgb).save(photo, format="PNG")
    mask = io.BytesIO()
    Image.fromarray((support * 255).astype(np.uint8)).save(mask, format="PNG")
    photo.seek(0); mask.seek(0)
    resp = client.post(f"/api/workspaces/{workspace_id}/captures",
                       data={"photo": (photo, "cabinet.png"),
                             "support": (mask, "mask.png"),
                             "name": "Cabinet rubbing",
                             "captured_at": "2026-11-29T03:00:00+00:00",
                             "orientation": "upright", "light_mode": "reflected"},
                       content_type="multipart/form-data")
    assert resp.status_code == 201, resp.get_data(as_text=True)
    return resp.get_json()["id"]


def main():
    ledger = json.load(open(Path(__file__).resolve().parent / "synthetic_ledger.json"))
    faces = ledger["faces"]
    promises = ledger["promises"]

    with tempfile.TemporaryDirectory() as tmp:
        app = create_app(tmp)
        client = app.test_client()
        ws = client.post("/api/workspaces", json={"title": "Domino cabinet"}).get_json()
        ws_id = ws["id"]

        rgb, support = cabinet_image(faces)
        capture_id = upload(client, ws_id, rgb, support)

        # 1. Plate surface ledger reconstruction through the API.
        resp = client.post(f"/api/workspaces/{ws_id}/domino/ledger",
                           json={"capture": capture_id, "promises": promises,
                                 "params": {"pip_light_limit": 0.5, "pip_radius_px": 1}})
        assert resp.status_code == 200, resp.get_data(as_text=True)
        solution = resp.get_json()
        print("ledger api:", solution["status"], "demos", solution["maximum_demos"],
              "layouts", solution["compatible_layouts"])
        assert solution["status"] == "restored"
        assert solution["reading"]["faces"] == faces
        assert {tuple(t["tile"]) for t in solution["primary"]["tiles"]} == DOUBLE_SIX

        # 2. Save finding.
        resp = client.post(f"/api/workspaces/{ws_id}/domino/save",
                           json={"finding": {
                               "tray_count": solution["tray_count"],
                               "faces": faces,
                               "demo_results": solution["demo_results"],
                           }})
        assert resp.status_code == 201, resp.get_data(as_text=True)
        finding = resp.get_json()
        finding_id = finding["id"]
        print("saved finding:", finding_id, "committed demos:",
              len(finding["report"]["saved_demos"]))
        assert len(finding["report"]["saved_demos"]) == 3

        # 3. Repeat: hide 10 half-cells (unknown) and lift 7 trays.
        hidden = sorted(faces)[3:13]
        rgb2, support2 = cabinet_image(faces, hidden_cells=hidden)
        repeat_capture = upload(client, ws_id, rgb2, support2)
        tilings = finding["report"]["tilings"]
        lifts = []
        for tray in range(7):
            edge = next(pair for pair in TILINGS[tilings[tray]] if "a" in pair)
            lifts.append({"tray": tray,
                          "ends": sorted((cell_id(tray, edge[0]), cell_id(tray, edge[1])))})
        resp = client.post(f"/api/workspaces/{ws_id}/domino/repeat",
                           json={"finding_id": finding_id, "capture": repeat_capture,
                                 "lift_tests": lifts,
                                 "params": {"pip_light_limit": 0.5, "pip_radius_px": 1}})
        assert resp.status_code == 200, resp.get_data(as_text=True)
        verdict = resp.get_json()
        unknowns = [k for k, v in verdict["reading"]["faces"].items() if v is None]
        print("repeat verdict:", verdict["status"], "unknown cells:", len(unknowns),
              "layouts:", verdict["compatible_layouts"])
        assert sorted(unknowns) == hidden
        assert verdict["status"] in ("verified", "inconclusive")

        # 4. Full repeat photo + all lifts must verify.
        rgb3, support3 = cabinet_image(faces)
        full_capture = upload(client, ws_id, rgb3, support3)
        full_lifts = []
        for tray in range(14):
            edge = next(pair for pair in TILINGS[tilings[tray]] if "a" in pair)
            full_lifts.append({"tray": tray,
                               "ends": sorted((cell_id(tray, edge[0]),
                                               cell_id(tray, edge[1])))})
        resp = client.post(f"/api/workspaces/{ws_id}/domino/repeat",
                           json={"finding_id": finding_id, "capture": full_capture,
                                 "lift_tests": full_lifts,
                                 "params": {"pip_light_limit": 0.5, "pip_radius_px": 1}})
        verdict_full = resp.get_json()
        print("full repeat verdict:", verdict_full["status"])
        assert verdict_full["status"] == "verified"

        # 5. Contradictory photo (one lit cell changed) can never verify.
        clash = dict(faces)
        clash["t0a"] = (clash["t0a"] + 2) % 7
        rgb4, support4 = cabinet_image(clash)
        clash_capture = upload(client, ws_id, rgb4, support4)
        resp = client.post(f"/api/workspaces/{ws_id}/domino/repeat",
                           json={"finding_id": finding_id, "capture": clash_capture,
                                 "lift_tests": full_lifts,
                                 "params": {"pip_light_limit": 0.5, "pip_radius_px": 1}})
        bad = resp.get_json()
        print("clash verdict:", bad["status"], "conflicts:", bad["reading_conflicts"][:3])
        assert bad["status"] in ("no-layout", "unqualified")
        assert "t0a" in bad["reading_conflicts"]

        # 6. Verify finding is refused unless the repeat verdict is verified.
        resp = client.post(f"/api/results/{finding_id}/domino-verify",
                           json={"observed_faces": clash, "lift_tests": full_lifts,
                                 "reviewer": "QA-1", "revision": 0})
        print("guarded verify on clash:", resp.status_code)
        assert resp.status_code == 400

        full_observed = {cell: value for cell, value in faces.items()}
        resp = client.post(f"/api/results/{finding_id}/domino-verify",
                           json={"observed_faces": full_observed, "lift_tests": full_lifts,
                                 "reviewer": "QA-1", "revision": 0})
        assert resp.status_code == 201, resp.get_data(as_text=True)
        print("guarded verify when complete:", resp.get_json()["verdict"]["status"])

        # 7. Generic review pipeline still accepts the saved finding (2x2 plane).
        resp = client.post(f"/api/results/{finding_id}/review",
                           json={"status": "note", "reviewer": "QA-1",
                                 "note": "repeat workflow wired", "revision": 1})
        print("generic review status:", resp.status_code)
        assert resp.status_code == 201, resp.get_data(as_text=True)

    print("E2E CHECKS PASSED")


if __name__ == "__main__":
    main()
