# parts-level mode — experimental strawberry drafts

This is a separate W4ND tab and **lossless sidecar**, not a change to existing flat
project labels or YOLO/COCO export. Use the same oriented source photograph for
both maps. Do not publish the server or expose the paid action to other users.

* Offline: select Original, an opaque black-background PNG with a different flat
  color per strawberry including its calyx, and a semantic PNG (red = flesh,
  green = calyx plus attached short stem, black = other). Confirm nearest-neighbor
  alignment only for matching aspect ratios. Press **Build nested masks**.
* Online: use the existing key setup or GEMINI_API_KEY. Check the paid consent
  box, then **Generate both maps + build draft**. Each click sends the original
  to Google in two independent sequential requests using the configured
  NANOBANANA_MODEL_ID (default gemini-nano-banana-3), no redirects or retries.
  Successful intermediate maps are shown even if later processing fails.
  The paid action assumes same-aspect nearest-neighbor resampling. A repeated
  click is a new billable operation. No calls on startup or offline import.
* Inspect the photo/overlay, especially disputed amber areas, thin tips,
  touching neighbors and white/unripe fruit. Correct the original PNG maps in
  an external mask editor and re-import; the native SAM3 editor cannot edit
  this sidecar yet. Do not treat drafts as ground truth.

Offline CLI from the repository root (Pillow, NumPy, OpenCV; choose a fresh output directory):

    python -m src.sam3_annotation_tool.parts_level source.jpg instances.png semantic.png run01 --allow-resize

Tests (no key or calls):

    python -m unittest discover -s tests -p test_parts_level.py

## Identity and limits

The ZIP holds parts.json; owner.png is uint16 (zero = background or pending);
N.png is the parent, N-1.png fruit flesh, N-2.png leafy calyx/stem. Parent and
child masks are full-size binary PNGs, not resized fruit cutouts. Uncertain
pixels are retained in review.png, unassigned_leaf.png, unassigned_fruit.png
and the two aligned RGB maps. Child masks are intersections with an instance,
so they never overlap each other or expand outside it. This does not guarantee
correct identity: a wrong model boundary can transfer a leaf to its neighbor.
The separate review mask is not a rejection mask or a probability map.

Each spatially separate, locally flat color core is a candidate. Nearby color
fringes grow no more than 6 px. Colors alone never merge separated objects.
IDs follow first raster position, start at 1 and preserve gaps when candidates
are withheld. They are reproducible for identical maps, not persistent tracking
IDs across changed instance maps. Thresholds are provisional for a dense tray:
at least max(4 pixels, floor(image area/3000), floor(3% of candidate area))
of fruit is required. Real distant and occluded berries can be withheld;
these go into unassigned rather than silently becoming extra parents.
A leaf connected across parents (at least 5 pixels and 5% of that component
in each), multiple fruit cores and fragmentary regions trigger review. No
geometric registration or model accuracy is inferred from agreement. Even
high foreground overlap can hide a swap or merge. All outputs require review.
The API integration was tested with mocked calls; real uploaded maps were
tested through the offline decoder, not by billing another UI trial.
