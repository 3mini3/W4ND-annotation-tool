"""Sequential SAM3 text inference. The caller owns the model for the whole pass."""
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .schemas import ObjectState, SelectorInput

Box = tuple[int, int, int, int]  # half-open, in original image coordinates
MAX_OUTPUT_MASK_BYTES = 512 * 1024**2


def _starts(start, stop, size, stride):
    """Cover the last pixel, distributing overlap rather than adding a sliver."""
    span = max(0, stop - start - size)
    steps = (span + stride - 1) // stride
    for i in range(steps + 1):
        yield start + i * span // max(1, steps)


@dataclass
class _Candidate:
    tile: Box
    box: Box
    label: str
    score: float
    area: int
    clipped: bool
    bits: np.ndarray

    def unpack(self):
        x, y, r, b = self.box
        return np.unpackbits(self.bits, count=(r-x)*(b-y)).reshape(b-y, r-x)


def _compact(obj, tile, region):
    left, top, right, bottom = tile
    mask = np.asarray(obj.binary_mask, dtype=bool)
    if mask.shape != (bottom-top, right-left):
        raise ValueError("SAM3 returned a mask with unexpected tile dimensions.")
    rows = np.flatnonzero(mask.any(axis=1))
    if not rows.size:
        return None
    cols = np.flatnonzero(mask.any(axis=0))
    x, r = int(cols[0]), int(cols[-1])+1
    y, b = int(rows[0]), int(rows[-1])+1
    box = x+left, y+top, r+left, b+top
    clipped = any(edge == border != outer for edge, border, outer in zip(box, tile, region))
    crop = mask[y:b, x:r]
    return _Candidate(tile, box, obj.class_name, obj.score, int(crop.sum()), clipped,
                      np.packbits(crop))


def _duplicate(a, b):
    if a.label != b.label or a.tile == b.tile:
        return False
    ax, ay, ar, ab = a.box
    bx, by, br, bb = b.box
    x, y, r, bottom = max(ax,bx), max(ay,by), min(ar,br), min(ab,bb)
    if x >= r or y >= bottom:
        return False
    shared = np.count_nonzero(
        a.unpack()[y-ay:bottom-ay, x-ax:r-ax] &
        b.unpack()[y-by:bottom-by, x-bx:r-bx]
    )
    if shared >= 0.60 * (a.area + b.area - shared):
        return True
    # A truncated edge copy can have tiny IoU even when almost fully contained.
    small, large = (a,b) if a.area < b.area else (b,a)
    return (small.clipped and shared >= 0.90 * small.area and
            any(v == edge and v != other for v, edge, other in
                zip(small.box, small.tile, large.box)))


def _predict_one(request, predict, tile, region):
    # No ObjectState, mask view or GPU tensor from this tile survives this call.
    local = request.model_copy(update={"image": request.image.crop(tile), "crop_box": None})
    compact = []
    for obj in predict(local):
        candidate = _compact(obj, tile, region)
        if candidate is not None:
            compact.append(candidate)
    return compact


def search_tiled(selector_input: SelectorInput,
                 predict: Callable[[SelectorInput], list[ObjectState]], *,
                 tile_size: int = 1024, overlap: float = 0.25) -> list[ObjectState]:
    """Use only the SAM3 selector callback, never the editor's existing masks.

    Candidate storage is one bit per tight-box pixel. The editor still needs
    one full-size CPU boolean mask per surviving instance, shared with undo.
    Objects larger than the overlap may split if neither tile sees them whole.
    """
    if selector_input.input_boxes or selector_input.input_labels:
        raise ValueError("Tiled inference supports text prompts only. Disable it for boxes.")
    if not (selector_input.prompts or (selector_input.text or "").strip()):
        raise ValueError("Tiled inference requires a text prompt or preset.")
    if not isinstance(tile_size, int) or tile_size < 1 or not 0 <= overlap <= 0.5:
        raise ValueError("Use a positive integer tile size and overlap from 0 to 0.5.")
    width, height = selector_input.image.size
    x, y, r, b = selector_input.crop_box or (0, 0, width, height)
    region = max(0, x), max(0, y), min(width, r), min(height, b)
    x, y, r, b = region
    if r <= x or b <= y:
        raise ValueError("Empty crop for tiled inference.")
    if r-x <= tile_size and b-y <= tile_size and region == (0, 0, width, height):
        return predict(selector_input.model_copy(update={"crop_box": None}))

    stride = max(1, int(tile_size * (1-overlap)))
    candidates = []
    packed_bytes = 0
    for top in _starts(y, b, tile_size, stride):
        for left in _starts(x, r, tile_size, stride):
            tile = left, top, min(left+tile_size, r), min(top+tile_size, b)
            for candidate in _predict_one(selector_input, predict, tile, region):
                packed_bytes += candidate.bits.nbytes
                if packed_bytes > 256 * 1024**2 or len(candidates) >= 16384:
                    raise MemoryError("Too many tiled candidates. Select a smaller crop.")
                candidates.append(candidate)

    kept = []
    # For two truncated views prefer the one that retains more of the instance.
    candidates.sort(key=lambda t: (t.clipped, -t.area if t.clipped else 0, -t.score))
    for c in candidates:
        if not any(_duplicate(c, k) for k in kept):
            kept.append(c)

    # Small packed candidates can still expand into a huge dense editor result.
    if len(kept) * width * height > MAX_OUTPUT_MASK_BYTES:
        raise MemoryError("Tiled masks exceed the editor's memory limit. Select a smaller crop.")

    objects = []
    for c in kept:
        x, y, r, b = c.box
        mask = np.zeros((height, width), dtype=bool)
        mask[y:b, x:r] = c.unpack()
        objects.append(ObjectState(class_name=c.label, score=c.score,
                                   anchor_box=[x, y, r-1, b-1],
                                   binary_mask=mask, initial_mask=mask))
    return objects
