# PlateJoin

PlateJoin inspects two aligned original views of an engraved metal plate. It retains actual detector samples and support masks and records small engraved details.

Run `docker compose up --build -d` and open `http://127.0.0.1:8247/`. For an offline build, supply the pinned wheels in `.wheelhouse/` and use the local Python 3.11 image. Captures, findings and source data persist in a Compose volume.

- Open the synthetic M-2 plate or import separate aligned originals.
- Choose the left view, open **Plate overlap ledger**, choose the right original and mark the overlap's opposite corners. The ordinary preview averages pairs and shows which values were observed.
- In **Groove width review**, choose **Saved plate overlap** and mark one horizontal detector row. The saved overlap restores the two actual original captures and rectangle. The current result measures the displayed overlap.
- **Original groove width** reads a true single photograph. **Plate surface ledger** and **Plate surface repeat** preserve a separate surface patch.
- **Stencil cutting sheet** (Plate surface ledger group) plans a cut-open/kept template on one reflected original: cells at or below the linear-light limit are character strokes to cut, lighter cells and the four-sided border are retained material, enclosed light counters ("hearts") are detected by shared edges, and only the listed work-card bridge cells may be kept as tie bars. It enumerates every feasible bridge subset, keeps the sheet that masks the fewest original strokes (then maximises fixtures that prove all hearts from their own single back photo), and records the trade-off. Each fixture's hidden cells are tested independently so two back photos can never be combined into one proof.
- **Stencil back-photo check** (Plate surface repeat group) reopens the saved sheet against a same-grid back-lit photo: bright cells are open holes and dark cells are retained material, using the stored light threshold. It flags mis-cut original light cells, blocked strokes outside the registered bridge cells, and any heart without shared-edge solid material reaching the frame. A proven fault rejects the finding; an unphotographed cell that keeps a result possible returns an incomplete verdict naming the positions to retake; a fully proven sheet can be verified. Eligible bridge cells may carry different actual tie bars than the planned sheet.
- Save a finding to verify or reproduce it, or keep its original values and masks in an evidence archive.

The exercise uses procedural workshop imagery. The application needs already aligned inputs. Width is reported for a dark run bounded by observed native light on that row.
