"""Local Flask workbench for loading, measuring and reviewing surface inspection scan images."""

from io import BytesIO
from pathlib import Path
import os
import json
import re

import numpy as np
from flask import Flask, g, jsonify, make_response, request, send_file
from werkzeug.exceptions import RequestEntityTooLarge

from .archive import create_exchange, public_check, verify_exchange
from .cabinet_io import read_cabinet_faces
from .demo import TRAINING_LABEL, TRAINING_SOURCE, survey_frames
from .dominoes import solve_ledger, verify_repeat
from .export import capture_uploads, encoded_csv, fields_for, graphic, grid_csv
from .frame import Scene, from_upload
from .fieldreport import field_sheets
from .intake import commit_capture_batch, example_manifest, stage_capture_batch
from .restore import create_restored_survey, receipt
from .survey_index import GROUPS, REVIEW_OPTIONS, event_timeline, search_saved
from .operations import TOOLS, compute, known_operation, reproduce
from .colour import inspect_point
from .render import LAYERS, PALETTES, inspection_view, png_bytes, result_image
from .reviews import change_status, review_directory
from .spot_sheet import contact_sheet, replay_spots
from .store import BrokenEvidence, MissingRecord, StaleRecord, WorkspaceStore
from .values import InputError, boolean, integer, mapping, sequence, text_value


STATIC = Path(__file__).resolve().parent.parent / "static"


def settings():
    return {key: request.args[key] for key in ("palette", "low", "high") if key in request.args}


def payload():
    return mapping(request.get_json(silent=True), "Request input")


def field(name, description, *, required=False):
    upload = request.files.get(name)
    if upload is None or not upload.filename:
        if required:
            raise InputError(f"Choose {description}.")
        return None
    return upload.stream


def image_response(rgb, used=None):
    response = make_response(png_bytes(rgb))
    response.mimetype = "image/png"
    response.headers["Cache-Control"] = "no-store"
    if used is not None:
        response.headers["X-Display-Lower"] = f"{used.low:.5g}"
        response.headers["X-Display-Upper"] = f"{used.high:.5g}"
        response.headers["X-Unmeasured"] = str(used.unsupported)
    return response


def download(data, mime, name):
    safe = re.sub(r"[^a-zA-Z0-9_.-]+", "-", name).strip("-")[:115] or "evidence"
    return send_file(BytesIO(data), mimetype=mime, as_attachment=True, download_name=safe)


def create_app(data_root=None):
    app = Flask(__name__, static_folder=str(STATIC), static_url_path="/assets")
    app.config["MAX_CONTENT_LENGTH"] = 63 * 1024**2
    app.config["MAX_FORM_MEMORY_SIZE"] = 600 * 1024
    app.config["MAX_FORM_PARTS"] = 30
    store = WorkspaceStore(data_root or os.getenv("PLATEJOIN_DATA", "data"))

    @app.after_request
    def shape_response(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = "default-src 'self'; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; script-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'"
        if request.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")
        return response

    @app.errorhandler(InputError)
    def invalid(error):
        return jsonify(error=str(error)), 400

    @app.errorhandler(MissingRecord)
    def missing(error):
        return jsonify(error=error.args[0]), 404

    @app.errorhandler(StaleRecord)
    def changed(error):
        return jsonify(error=str(error)), 409

    @app.errorhandler(BrokenEvidence)
    def broken(error):
        return jsonify(error=str(error)), 422

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_):
        return jsonify(error="The selected upload exceeds the allowed request size."), 413

    @app.get("/")
    def index():
        return app.send_static_file("index.html")

    @app.get("/health")
    def health():
        return jsonify(status="ready", service="platejoin")

    @app.get("/api/tools")
    def tools():
        return jsonify(tools={key: tool.public() for key, tool in TOOLS.items()}, palettes=list(PALETTES))

    @app.get("/api/workspaces")
    def workspaces():
        return jsonify(workspaces=store.workspaces())

    @app.post("/api/workspaces")
    def workspace_create():
        data = payload()
        return jsonify(store.create_workspace(data.get("title"), data.get("location", ""))), 201

    @app.post("/api/workspaces/demo")
    def demo():
        workspace = store.create_demo(TRAINING_SOURCE, TRAINING_LABEL, "Synthetic engraved metal and aligned original views", survey_frames())
        return jsonify(workspace)

    @app.get("/api/workspaces/<workspace_id>")
    def workspace_read(workspace_id):
        overview = store.find_workspace(workspace_id)
        captures = store.list_captures(workspace_id)
        return jsonify(workspace=overview, captures=[handle.public() for handle in captures])

    @app.put("/api/workspaces/<workspace_id>")
    def workspace_update(workspace_id):
        data = payload()
        title = text_value(data.get("title"), "Survey title", 100)
        location = text_value(data.get("location", ""), "Location", 150, required=False)
        revision = integer(data.get("revision"), "Survey revision", 1, 100000)
        tags = [text_value(tag, "Label", 38) for tag in sequence(data.get("tags", []), "Labels", 0, 14)]
        return jsonify(store.update_workspace(workspace_id, title, location, list(dict.fromkeys(tags)), revision))

    @app.post("/api/workspaces/<workspace_id>/captures")
    def capture_upload(workspace_id):
        store.find_workspace(workspace_id)
        photo = field("photo", "a colour inspection scan image", required=True)
        mask = field("support", "a grayscale detector-support mask")
        frame = from_upload(photo, dict(request.form), support_upload=mask)
        return jsonify(store.add_capture(workspace_id, frame).public()), 201

    @app.get("/api/captures/<capture_id>")
    def capture_information(capture_id):
        item = store.find_capture(capture_id)
        return jsonify(item.public())

    @app.post("/api/captures/<capture_id>/scale-copy")
    def capture_calibration(capture_id):
        old = store.find_capture(capture_id)
        body = payload()
        metadata = old.measurement.payload()
        allowed = {"name", "instrument", "light_mode", "orientation", "specimen_kind", "specimen_part", "mm_per_pixel", "notes"}
        metadata.update({key: value for key, value in body.items() if key in allowed})
        return jsonify(store.copy_with_scale(capture_id, Scene.read(metadata, synthetic=old.measurement.synthetic)).public()), 201

    @app.get("/api/captures/<capture_id>/view.png")
    def capture_view(capture_id):
        handle = store.find_capture(capture_id)
        frame = store.load_frame(handle)
        mode = request.args.get("view", "original")
        plane, used = inspection_view(frame, mode, settings())
        return image_response(plane, used)

    @app.get("/api/captures/<capture_id>/data/<name>")
    def capture_export(capture_id, name):
        handle = store.find_capture(capture_id)
        originals = capture_uploads(store.load_frame(handle))
        if name not in originals:
            raise MissingRecord("The selected data file does not exist in this capture.")
        return download(originals[name], "image/png", "platejoin-" + name)

    @app.get("/api/captures/<capture_id>/spots")
    def spot_list(capture_id):
        return jsonify(spots=store.spot_readings(capture_id))

    @app.get("/api/captures/<capture_id>/read")
    def on_hover_read(capture_id):
        capture = store.find_capture(capture_id)
        frame = store.load_frame(capture)
        return jsonify(inspect_point(frame, request.args.get("x"), request.args.get("y"), request.args.get("radius", 0)))

    @app.post("/api/captures/<capture_id>/spots")
    def store_spot(capture_id):
        data = payload()
        capture = store.find_capture(capture_id)
        title = text_value(data.get("title", ""), "Spot name", 80)
        notes = text_value(data.get("notes", ""), "Spot notes", 500, required=False)
        observation = inspect_point(store.load_frame(capture), data.get("x"), data.get("y"), data.get("radius", 0))
        if not observation["valid"]:
            raise InputError("The selected spot has no valid measured colour samples.")
        return jsonify(store.add_spot(capture, title, notes, observation)), 201

    @app.post("/api/workspaces/<workspace_id>/measure")
    def measure(workspace_id):
        store.find_workspace(workspace_id)
        data = payload()
        operation = data.get("operation")
        frames, params, report, arrays = compute(
            store, workspace_id, operation, data.get("captures"), data.get("params", {})
        )
        save = boolean(data.get("save", False), "Save result")
        if save:
            result = store.create_result(workspace_id, operation, frames, params, report, arrays)
            return jsonify(result.public()), 201
        return jsonify(operation=operation, report=report, params=params)

    @app.get("/api/workspaces/<workspace_id>/results")
    def evidence_list(workspace_id):
        return jsonify(results=store.list_results(workspace_id))

    @app.get("/api/results/<result_id>")
    def evidence_read(result_id):
        result = store.find_result(result_id)
        store.verify_result_sources(result)
        state = review_directory(store, result)
        return jsonify(result.public() | {"review": state, "tables": fields_for(result.report), "restore_receipt": receipt(store, result)})

    @app.get("/api/results/<result_id>/view.png")
    def evidence_view(result_id):
        result = store.find_result(result_id)
        arrays = store.load_result_arrays(result)
        requested = request.args.get("layer")
        layer = result.report.get("default_layer") if requested is None else requested
        if layer == "none":
            layer = None
        if layer is not None and layer not in LAYERS:
            raise InputError("Select a supported evidence layer.")
        plane, used = result_image(arrays, settings(), layer)
        return image_response(plane, used)

    @app.get("/api/results/<result_id>/layers")
    def evidence_layers(result_id):
        result = store.find_result(result_id)
        arrays = store.load_result_arrays(result)
        return jsonify(layers=[key for key in arrays if key in LAYERS and arrays[key].dtype.kind == "b"])

    @app.post("/api/results/<result_id>/reproduce")
    def evidence_reproduce(result_id):
        return jsonify(reproduce(store, store.find_result(result_id)))

    @app.post("/api/results/<result_id>/review")
    def evidence_review(result_id):
        return jsonify(change_status(store, result_id, payload())), 201

    @app.get("/api/results/<result_id>/table.csv")
    def evidence_table(result_id):
        result = store.find_result(result_id)
        table = request.args.get("name", "statistics")
        rows = encoded_csv(result.report, table)
        return download(rows, "text/csv", result.operation + "-" + table + ".csv")

    @app.get("/api/results/<result_id>/grid.csv")
    def evidence_grid(result_id):
        result = store.find_result(result_id)
        rows = grid_csv(store.load_result_arrays(result), request.args.get("window"))
        return download(rows, "text/csv", f"{result.operation}-grid.csv")

    @app.get("/api/results/<result_id>/plate.png")
    def evidence_plate(result_id):
        result = store.find_result(result_id)
        layer = request.args.get("layer", result.report.get("default_layer"))
        if layer == "none":
            layer = None
        if layer is not None and layer not in LAYERS:
            raise InputError("Select a supported evidence layer.")
        plate = graphic(result, store.load_result_arrays(result), settings(), layer)
        return download(plate, "image/png", result.operation + "-plate.png")

    @app.post("/api/workspaces/<workspace_id>/exchange")
    def exchange_create(workspace_id):
        workspace = store.find_workspace(workspace_id)
        data = payload()
        include = boolean(data.get("include_captures", True), "Include source frames")
        encoded = create_exchange(store, workspace, data.get("results"), include)
        return download(encoded, "application/zip", f"platejoin-{workspace_id[:8]}.zip")

    @app.post("/api/exchange/verify")
    def exchange_verify():
        zipstream = field("bundle", "an evidence ZIP", required=True)
        return jsonify(public_check(verify_exchange(zipstream)))

    @app.get("/api/intake/example.json")
    def intake_example():
        data = json.dumps(example_manifest(), ensure_ascii=False, indent=2).encode("utf-8")
        return download(data, "application/json", "captures.json")

    @app.post("/api/workspaces/<workspace_id>/intake/preview")
    def prepare_intake(workspace_id):
        store.find_workspace(workspace_id)
        source = field("bundle", "a batch capture ZIP", required=True)
        group = stage_capture_batch(source)
        return jsonify(group.report())

    @app.post("/api/workspaces/<workspace_id>/intake/commit")
    def commit_intake(workspace_id):
        store.find_workspace(workspace_id)
        source = field("bundle", "a batch capture ZIP", required=True)
        group = stage_capture_batch(source)
        if request.form.get("checksum") != group.checksum:
            raise InputError("Preview this capture ZIP before writing it to the survey.")
        return jsonify(commit_capture_batch(store, workspace_id, group))

    @app.post("/api/workspaces/<workspace_id>/field-sheet.pdf")
    def field_report(workspace_id):
        survey = store.find_workspace(workspace_id)
        data = field_sheets(store, survey, payload())
        return download(data, "application/pdf", "platejoin-field-sheet.pdf")

    @app.get("/api/workspaces/<workspace_id>/timeline")
    def timeline(workspace_id):
        return jsonify(event_timeline(store, workspace_id))

    @app.get("/api/workspaces/<workspace_id>/findings")
    def search_findings(workspace_id):
        store.find_workspace(workspace_id)
        result = search_saved(store, workspace_id, request.args)
        return jsonify(result | {"groups": GROUPS, "review_options": REVIEW_OPTIONS})

    @app.post("/api/exchange/restore")
    def exchange_restore():
        stream = field("bundle", "an evidence ZIP containing the original capture planes", required=True)
        raw = stream.read(60 * 1024**2 + 1)
        return jsonify(create_restored_survey(store, raw, request.form.get("survey_title"))), 201

    @app.get("/api/captures/<capture_id>/spot-sheet.png")
    def spot_sheet(capture_id):
        capture = store.find_capture(capture_id)
        spots = store.spot_readings(capture_id)
        data = contact_sheet(store.load_frame(capture), spots, request.args.get("radius", 12))
        return download(data, "image/png", "platejoin-spot-sheet.png")

    @app.get("/api/captures/<capture_id>/spots/replay")
    def spot_replay(capture_id):
        capture = store.find_capture(capture_id)
        spots = store.spot_readings(capture_id)
        return jsonify(replay_spots(store.load_frame(capture), spots))

    @app.post("/api/workspaces/<workspace_id>/domino/ledger")
    def domino_ledger(workspace_id):
        """Plate surface ledger: read the original rubbing and reconstruct it."""
        store.find_workspace(workspace_id)
        data = payload()
        capture = store.find_capture(data.get("capture"), workspace_id)
        frame = store.load_frame(capture)
        reading = read_cabinet_faces(frame, data.get("params", {}))
        solution = solve_ledger({
            "tray_count": reading["tray_count"],
            "faces": reading["faces"],
            "promises": data.get("promises", []),
        })
        solution["reading"] = reading
        solution["capture"] = capture.public()
        return jsonify(solution)

    @app.post("/api/workspaces/<workspace_id>/domino/save")
    def domino_save(workspace_id):
        """Persist a reconstructed layout finding (tile cells + committed demos)."""
        store.find_workspace(workspace_id)
        data = payload()
        finding = mapping(data.get("finding"), "Domino finding")
        required = ("tray_count", "faces", "demo_results")
        missing = [key for key in required if key not in finding]
        if missing:
            raise InputError("The finding is missing " + ", ".join(missing) + ".")
        # Re-derive the solution from the stored faces so a saved finding cannot
        # claim more demos than the cabinet physically supports.
        promises = [row["promise"] for row in sequence(
            finding.get("demo_results", []), "Demo results", 0, 28)]
        checked = solve_ledger({
            "tray_count": integer(finding.get("tray_count"), "Tray count", 1, 14),
            "faces": mapping(finding.get("faces"), "Original faces"),
            "promises": promises,
        })
        if checked["status"] != "restored":
            raise InputError(checked.get("reason", "The cabinet cannot be reconstructed."))
        saved_demos = [row["promise"] for row in checked["demo_results"] if row["honoured"]]
        record = {
            "title": "Domino cabinet ledger",
            "decision": {"usable": True},
            "kind": "domino-ledger",
            "tray_count": checked["tray_count"],
            "faces": checked["primary"]["faces"],
            "tilings": checked["primary"]["tilings"],
            "tiles": checked["primary"]["tiles"],
            "promises": promises,
            "saved_demos": saved_demos,
            "maximum_demos": checked["maximum_demos"],
            "compatible_layouts": checked["compatible_layouts"],
            "alternate": checked["alternate"],
        }
        result = store.create_result(
            workspace_id, "domino-ledger", [], data.get("params", {}), record,
            {"main": np.zeros((2, 2), dtype=np.float32),
             "support": np.ones((2, 2), dtype=bool)},
        )
        return jsonify(result.public()), 201

    @app.post("/api/workspaces/<workspace_id>/domino/repeat")
    def domino_repeat(workspace_id):
        """Plate surface repeat: verify independent photos and lift rubbings."""
        store.find_workspace(workspace_id)
        data = payload()
        finding_id = data.get("finding_id")
        saved = store.find_result(finding_id) if finding_id else None
        if saved is not None and saved.operation != "domino-ledger":
            raise InputError("Choose a saved domino ledger finding.")
        original = saved.report if saved is not None else mapping(data.get("original"), "Original order")
        capture_id = data.get("capture")
        if capture_id is not None:
            handle = store.find_capture(capture_id, workspace_id)
            reading = read_cabinet_faces(store.load_frame(handle), data.get("params", {}),
                                         allow_unknown=True)
            observed = reading["faces"]
        else:
            reading = None
            observed = data.get("observed_faces", {})
        verdict = verify_repeat({
            "tray_count": original.get("tray_count", 14),
            "original": {
                "faces": original["faces"],
                "promises": original.get("promises", []),
                "saved_demos": original.get("saved_demos", []),
            },
            "observed_faces": observed,
            "lift_tests": sequence(data.get("lift_tests", []), "Lift rubbings", 0, 14),
        })
        if reading is not None:
            verdict["reading"] = reading
        return jsonify(verdict)

    @app.post("/api/results/<result_id>/domino-verify")
    def domino_verify(result_id):
        """Allow Verify finding only when every compatible layout fully passes."""
        result = store.find_result(result_id)
        if result.operation != "domino-ledger":
            raise InputError("This decision applies to domino ledger findings only.")
        body = payload()
        check = verify_repeat({
            "tray_count": result.report["tray_count"],
            "original": {
                "faces": result.report["faces"],
                "promises": result.report.get("promises", []),
                "saved_demos": result.report.get("saved_demos", []),
            },
            "observed_faces": mapping(body.get("observed_faces", {}), "Observed faces"),
            "lift_tests": sequence(body.get("lift_tests", []), "Lift rubbings", 0, 14),
        })
        if check["status"] != "verified":
            raise InputError(
                "Verify finding refused: repeat verdict is " + check["status"] + "."
            )
        review = change_status(store, result_id, {
            "status": "verified",
            "reviewer": text_value(body.get("reviewer", ""), "Inspector initials", 50),
            "note": body.get("note", "Domino repeat verification passed."),
            "revision": integer(body.get("revision", 0), "Previous review revision", 0, 100000),
        })
        return jsonify({"verdict": check, "review": review}), 201

    return app


def main():
    bind = os.getenv("PLATEJOIN_BIND", "0.0.0.0")
    port = int(os.getenv("PLATEJOIN_PORT", "8080"))
    create_app().run(host=bind, port=port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
