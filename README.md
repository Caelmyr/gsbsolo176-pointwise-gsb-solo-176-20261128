# PlateJoin

PlateJoin inspects two aligned original views of an engraved metal plate. It retains actual detector samples and support masks and records small engraved details.

Run `docker compose up --build -d` and open `http://127.0.0.1:8247/`. For an offline build, supply the pinned wheels in `.wheelhouse/` and use the local Python 3.11 image. Captures, findings and source data persist in a Compose volume.

- Open the synthetic M-2 plate or import separate aligned originals.
- Choose the left view, open **Plate overlap ledger**, choose the right original and mark the overlap's opposite corners. The ordinary preview averages pairs and shows which values were observed.
- In **Groove width review**, choose **Saved plate overlap** and mark one horizontal detector row. The saved overlap restores the two actual original captures and rectangle. The current result measures the displayed overlap.
- **Original groove width** reads a true single photograph. **Plate surface ledger** and **Plate surface repeat** preserve a separate surface patch.
- Save a finding to verify or reproduce it, or keep its original values and masks in an evidence archive.

## Double-six domino cabinet workflow

The cabinet holds one complete double-six set (28 tiles) in 14 trays. Each
tray is a 2×2 block of half-cells covered by two whole tiles, each spanning an
adjacent horizontal or vertical pair; a tray has exactly two tilings, and
tiles never cross trays.

- `platejoin/dominoes.py` is the reconstruction and verification engine.
  - `solve_ledger` takes the complete original half-cell faces (0–6 pips per
    cell, blank is zero) and the circled demo pairs, enumerates every
    H/V tiling that uses the 28 distinct tiles exactly once, maximises the
    number of liftable demos, and returns a primary layout plus, when
    possible, an equally good alternate that lifts different physical tiles.
  - `verify_repeat` takes the saved faces, the demos the finding actually
    committed to, independently re-photographed faces (unknown cells
    allowed) and lift rubbings (tested tray → the two indented end cells,
    always including top-left). It returns `verified` only when **every**
    compatible layout restores all original faces and keeps every committed
    demo; `unqualified` when no compatible layout does; `inconclusive`
    otherwise. A receipt that cannot be explained by one physical set is
    `no-layout`, with the contradicting cells listed.
- `platejoin/cabinet_io.py` reads pip counts from a cabinet photograph using
  the nine fixed 3×3 engraving positions of each half-cell; unphotographed
  cells become unknown on repeat captures.
- HTTP endpoints: `POST /api/workspaces/<id>/domino/ledger`,
  `…/domino/save` (persists tile cells and the demos truly promised),
  `…/domino/repeat`, and `POST /api/results/<id>/domino-verify` (refuses the
  `verified` review unless the repeat verdict is verified).
- CLI for plain JSON receipts: `python -m platejoin.domino_cli ledger|repeat file.json`.
- End-to-end and solver tests live in `tests_domino/` and run without a
  server (synthetic cabinet images are generated in-process).

The exercise uses procedural workshop imagery. The application needs already aligned inputs. Width is reported for a dark run bounded by observed native light on that row.
