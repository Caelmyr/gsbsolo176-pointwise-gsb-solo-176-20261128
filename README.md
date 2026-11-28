# PlateJoin

PlateJoin inspects two aligned original views of an engraved metal plate. It retains actual detector samples and support masks and records small engraved details.

Run `docker compose up --build -d` and open `http://127.0.0.1:8247/`. For an offline build, supply the pinned wheels in `.wheelhouse/` and use the local Python 3.11 image. Captures, findings and source data persist in a Compose volume.

- Open the synthetic M-2 plate or import separate aligned originals.
- Choose the left view, open **Plate overlap ledger**, choose the right original and mark the overlap's opposite corners. Without seam options the ordinary preview averages pairs and shows which values were observed.
- Add `seam_mode` (`smooth` or `groove`), `candidate_columns`, `max_seam_step` and, for groove mode, three `groove_segments` in the advanced options to choose a native seam. Each row's seam column is the last column taken from the left original; later columns come from the right original, and paired values are never averaged. A seam is only accepted where every taken pixel was actually measured in its source view, and adjacent rows move the seam by at most `max_seam_step` columns. Smooth mode minimises the total absolute linear-light difference across the two native seam-edge values; groove mode first forces every segment (both side bright images and all dark images) onto measured left-original pixels, then minimises the same difference. When no seam fits the requested purpose the response states what evidence is missing.
- **Save finding** stores the whole per-row seam, its candidate evidence and both original captures through the normal result pipeline.
- In **Groove width review**, choose **Saved plate overlap** and mark one horizontal detector row. A stitched finding rebuilds the mosaic from its saved seam and labels every transect pixel with the original it came from; an averaged finding keeps its previous readout.
- A groove width is only confirmed when both bright side images and every dark image across the run are native measurements from the same single original photograph. Runs assembled across the two originals, or missing a native bright/dark value, keep an apparent width but get no confirmed width, record the original row position and cannot pass **Verify finding**.
- **Original groove width** reads a true single photograph. **Plate surface ledger** and **Plate surface repeat** preserve a separate surface patch.
- Save a finding to verify or reproduce it, or keep its original values and masks in an evidence archive.

The exercise uses procedural workshop imagery. The application needs already aligned inputs. Width is reported for a dark run bounded by observed native light on that row.
