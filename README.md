# PlateJoin

PlateJoin inspects two aligned original views of an engraved metal plate. It retains actual detector samples and support masks and records small engraved details.

Run `docker compose up --build -d` and open `http://127.0.0.1:8247/`. For an offline build, supply the pinned wheels in `.wheelhouse/` and use the local Python 3.11 image. Captures, findings and source data persist in a Compose volume.

- Open the synthetic M-2 plate or import separate aligned originals.
- Choose the left view, open **Plate overlap ledger**, choose the right original and mark the overlap's opposite corners. The ordinary preview averages pairs and shows which values were observed.
- In **Groove width review**, choose **Saved plate overlap** and mark one horizontal detector row. The saved overlap restores the two actual original captures and rectangle. The current result measures the displayed overlap.
- **Original groove width** reads a true single photograph. **Plate surface ledger** and **Plate surface repeat** preserve a separate surface patch.
- Save a finding to verify or reproduce it, or keep its original values and masks in an evidence archive.

The exercise uses procedural workshop imagery. The application needs already aligned inputs. Width is reported for a dark run bounded by observed native light on that row.
