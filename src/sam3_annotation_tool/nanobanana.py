"""Nano Banana 3 (Google, Gemini API): a second opinion for masks that SAM3 or Molmo3 cut out badly.

Two buttons in the editor, for the selected masks only (it sends their surroundings, not the whole
photo). Every call is billed: needs an API key (Google AI Studio).

- Re-cut each (`recut`): a better outline for one mask at a time, one call per mask.
- Split into objects (`split`): one call for the whole selection, which is replaced by the single
  objects found there: for masks that hold several objects, or that miss some.

It is an image model, used as Google's guide describes
(https://aistudio.google.com/learn/visual-perception-with-nano-banana-3): the prompt gives boxes,
each with a color, or asks for one color per object, and the model paints a flat map on black
that is decoded by color. For `recut` the existing masks provide the boxes: one for the mask to
re-cut, and one in another color for each neighbor, so that touching objects are told apart.
"""
import base64
import io
import json
import os
import time
from typing import Optional

import cv2
import numpy as np
from PIL import Image

from .utils import mask_bbox, mask_iou

NAME = "nanobanana3"
MODEL_ID = os.environ.get("NANOBANANA_MODEL_ID", "gemini-nano-banana-3")
# PNG output is only available in v1beta; v1 serves image/jpeg only, which blurs the colors
API_VERSION = "v1beta"
API_KEY_ENV = "GEMINI_API_KEY"
TIMEOUT_MS = 300_000 # 2K with high thinking is slow
RETRIES = 3

# As in the guide's benchmarks. Lower values are cheaper and faster, but less exact
IMAGE_SIZE = "2K"
THINKING_LEVEL = "high"

# One color per box, far apart so that slightly wrong colors still decode. The first is the mask to re-cut.
COLORS = ["#FF0000", "#00FF00", "#0000FF", "#FFFF00", "#FF00FF", "#00FFFF"]
RECUT_PROMPT = """Generate a flat-color segmentation map aligned 1:1 with this image corresponding to the \
following geometric prompt annotations (normalized [0, 1000] coordinates where box_2d is [ymin, xmin, ymax, xmax]):
{annotations}
Each box_2d marks exactly one individual object; the first one is: {name}. The boxes come from rough masks, so follow \
the true outline of each object, even where it leaves its box. Objects of the same kind that touch or overlap are \
separate: each pixel gets the color of the object that is visible there. Render everything else in pure black \
(#000000). No outlines, no shading, no gradients, no text, just solid colors."""
SPLIT_PROMPT = """Generate an instance segmentation map aligned 1:1 with this image. Paint each individual {name} in \
its own distinct solid color. Find every one of them, also small, partly hidden or differently colored ones. \
Objects that touch or overlap are separate and must get clearly different, bright colors. All other pixels are \
pure black (#000000). No outlines, no borders, no shading, no gradients, no text, just solid colors."""
# Surroundings sent along on each side, as a share of the mask's longer side
RECUT_MARGIN = 0.4
SPLIT_MARGIN = 0.1
# A result that overlaps the old mask less than this (IoU) is another object
RECUT_MIN_IOU = 0.1
# Separate bits smaller than this share of the biggest one are painting errors
MIN_BIT_SHARE = 0.05
# split: a pixel belongs to an object if its brightest channel is above this
BLACK_LEVEL = 64
# split: inside an object, neighboring pixels differ by less than this per channel
FLAT_TOLERANCE = 24
# split: objects smaller than this share of the painted picture are specks
MIN_OBJECT_SHARE = 0.0001

_CLIENT = None


# The key entered in the UI is saved here, in the user's home folder (not in the project, so it
# can't be committed or zipped along with it). It is plain text: protect the folder like any secret.
KEY_FILE = os.path.join(os.path.expanduser("~"), ".sam3_annotation_tool", "gemini_api_key")


def _saved_key() -> str:
    try:
        with open(KEY_FILE, encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return ""


def api_key() -> str:
    """The key to use: the one saved from the UI, else the GEMINI_API_KEY environment variable."""
    return _saved_key() or os.environ.get(API_KEY_ENV, "").strip()


def key_status() -> str:
    """Where the key comes from, for the UI. Never contains the key itself."""
    if _saved_key(): return f"✅ API key saved in {KEY_FILE}"
    if os.environ.get(API_KEY_ENV, "").strip(): return f"✅ API key from the {API_KEY_ENV} environment variable"
    return "⚠️ No API key yet: enter one below."


def save_api_key(key: str) -> str:
    """Save the key for the next starts and use it from now on. Returns the status text."""
    global _CLIENT
    key = (key or "").strip()
    if not key: raise ValueError("The API key is empty.")
    if any(c.isspace() for c in key): raise ValueError("The API key must not contain spaces or line breaks.")
    os.makedirs(os.path.dirname(KEY_FILE), exist_ok=True)
    with open(KEY_FILE, "w", encoding="utf-8") as f:
        f.write(key)
    try:
        os.chmod(KEY_FILE, 0o600)  # Owner only (little effect on Windows, where the home folder is private)
    except OSError:
        pass
    _CLIENT = None  # Rebuilt with the new key on the next call
    return key_status()


def delete_api_key() -> str:
    """Remove the saved key (the environment variable, if any, is used again)."""
    global _CLIENT
    try:
        os.remove(KEY_FILE)
    except FileNotFoundError:
        pass
    _CLIENT = None
    return key_status()


def _client():
    """The Gemini client (once), built with the key from api_key()."""
    global _CLIENT
    if _CLIENT is not None: return _CLIENT
    key = api_key()
    if not key:
        raise RuntimeError(f"{NAME} needs an API key: enter it in the editor under \"Nano Banana 3 key\", or set "
                           f"the {API_KEY_ENV} environment variable (a Google AI Studio key).")
    try:
        from google import genai
    except ImportError as e:
        raise RuntimeError(f"{NAME} needs the google-genai package: run `uv sync`.") from e
    _CLIENT = genai.Client(api_key=key, http_options={"api_version": API_VERSION, "timeout": TIMEOUT_MS})
    return _CLIENT


def _paint(image: Image.Image, prompt: str) -> Image.Image:
    """One API call: the picture the model paints for a square image. Retries on rate limits and
    temporary server errors."""
    client = _client()  # First: a missing key or package is reported before anything else
    buf = io.BytesIO()
    image.save(buf, "PNG")
    data = base64.b64encode(buf.getvalue()).decode()
    for attempt in range(1, RETRIES + 1):
        try:
            interaction = client.interactions.create(
                model=MODEL_ID,
                input=[{"type": "text", "text": prompt},
                       {"type": "image", "data": data, "mime_type": "image/png"}],
                response_format={"type": "image", "image_size": IMAGE_SIZE, "aspect_ratio": "1:1",
                                 "mime_type": "image/png"},
                generation_config={"thinking_level": THINKING_LEVEL},
            )
            break
        except Exception as e:
            temporary = any(code in str(e) for code in ("429", "500", "503", "UNAVAILABLE", "RESOURCE_EXHAUSTED"))
            if attempt == RETRIES or not temporary: raise
            wait = 2 ** attempt
            print(f"   ⚠️  {NAME}: {str(e)[:100]} - retrying in {wait}s")
            time.sleep(wait)
    if interaction.status != "completed":
        raise RuntimeError(f"{NAME} did not complete the request (status: {interaction.status}); "
                           "the image or prompt may have been blocked.")
    for step in getattr(interaction, "steps", None) or []:
        if getattr(step, "type", None) != "model_output": continue
        for block in step.content or []:
            if getattr(block, "type", None) == "image" and getattr(block, "data", None):
                return Image.open(io.BytesIO(base64.b64decode(block.data))).convert("RGB")
    raise RuntimeError(f"{NAME} returned no image.")


def _check_square(painted: Image.Image):
    if abs(painted.width / painted.height - 1) > 0.02:
        raise RuntimeError(f"{NAME} returned a {painted.width}x{painted.height} image instead of a square one.")


class _Square:
    """A square around a mask, so the result can't be stretched. Outside the photo it is black."""
    def __init__(self, mask: np.ndarray, margin: float):
        y0, y1, x0, x1 = mask_bbox(mask)
        self.shape = h, w = mask.shape
        self.side = side = int(max(x1 - x0, y1 - y0) * (1 + 2 * margin)) + 16
        self.left, self.top = left, top = (x0 + x1 - side) // 2, (y0 + y1 - side) // 2
        cx0, cy0, cx1, cy1 = max(0, left), max(0, top), min(w, left + side), min(h, top + side)
        self.photo = np.s_[cy0:cy1, cx0:cx1]                              # the covered part of the photo
        self.inside = np.s_[cy0 - top:cy1 - top, cx0 - left:cx1 - left]   # the same part in the square

    def image(self, image: Image.Image) -> Image.Image:
        return image.convert("RGB").crop((self.left, self.top, self.left + self.side, self.top + self.side))

    def cut(self, mask: np.ndarray) -> np.ndarray:
        out = np.zeros((self.side, self.side), dtype=bool)
        out[self.inside] = mask[self.photo]
        return out

    def paste(self, mask: np.ndarray) -> np.ndarray:
        out = np.zeros(self.shape, dtype=bool)
        out[self.photo] = mask[self.inside]
        return out


def _neighbors(mask: np.ndarray, others, limit: int) -> list[np.ndarray]:
    """The masks (cut to the same square) that need their own color, biggest first. Duplicates of
    `mask`, and masks inside or around it, are left out: they would claim its pixels."""
    found = []
    for other in others:
        area = int(np.count_nonzero(other))
        if not area: continue
        shared = int(np.count_nonzero(mask & other))
        if shared > 0.5 * min(area, int(np.count_nonzero(mask))): continue
        found.append((area, other))
    return [m for _, m in sorted(found, key=lambda f: -f[0])[:limit]]


def _decode(painted: Image.Image, colors, side: int) -> np.ndarray:
    """recut: the pixels painted in the first color, at `side` x `side`. Every pixel counts as the closest
    color, black included: the model's colors can be slightly off."""
    _check_square(painted)
    palette = np.array([[0, 0, 0], *[[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in colors]], dtype=np.int32)
    pixels = np.asarray(painted.convert("RGB"), dtype=np.int32)
    distances = np.stack([((pixels - color) ** 2).sum(axis=-1) for color in palette])
    target = (distances.argmin(axis=0) == 1).astype(np.float32)
    method = cv2.INTER_AREA if painted.width > side else cv2.INTER_LINEAR
    target = (cv2.resize(target, (side, side), interpolation=method) > 0.5).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(target, connectivity=8)
    if n < 2: return target.astype(bool)
    # An object can be in several parts (something in front of it): only drop the small bits
    areas = stats[:, cv2.CC_STAT_AREA].copy()
    areas[0] = 0
    return np.isin(labels, np.flatnonzero(areas >= MIN_BIT_SHARE * areas.max()))


def recut(image: Image.Image, mask: np.ndarray, class_name: str, others=()) -> Optional[np.ndarray]:
    """A new outline for the object under `mask` (full-image size), with one paid call.
    `others`: the other masks of the image. None if the result doesn't match the old mask."""
    if not np.any(mask): return None
    square = _Square(mask, RECUT_MARGIN)
    side = square.side
    old = square.cut(mask)
    targets = [old, *_neighbors(old, (square.cut(m) for m in others), len(COLORS) - 1)]
    annotations = []
    for m, color in zip(targets, COLORS):
        b = mask_bbox(m)
        annotations.append({"box_2d": [round(1000 * b[k] / side) for k in (0, 2, 1, 3)], "mask_hex_color": color})
    annotations.append({"label": "segmentation background", "mask_hex_color": "#000000"})
    prompt = RECUT_PROMPT.format(annotations=json.dumps(annotations), name=class_name)

    painted = _paint(square.image(image), prompt)
    new = square.paste(_decode(painted, COLORS[:len(targets)], side))
    iou = mask_iou(new, mask)
    print(f"   - {NAME} '{class_name}' {side}x{side}, {len(targets) - 1} neighbor(s) -> {painted.size}, IoU with the old mask {iou:.2f}")
    return new if iou >= RECUT_MIN_IOU else None


def _decode_instances(painted: Image.Image, side: int) -> list[np.ndarray]:
    """split: one mask per painted object, at `side` x `side`.

    The colors aren't known, so objects are told apart by where the color changes: connected flat
    areas are the cores, and the blurred pixels between them go to the closest core. Two objects
    painted alike are one if they touch; one object in two separate parts becomes two."""
    _check_square(painted)
    pixels = np.asarray(painted.convert("RGB"))
    foreground = pixels.max(axis=-1) > BLACK_LEVEL
    kernel = np.ones((3, 3), dtype=np.uint8)
    flat = (cv2.dilate(pixels, kernel).astype(int) - cv2.erode(pixels, kernel)).max(axis=-1) < FLAT_TOLERANCE
    _, labels, stats, _ = cv2.connectedComponentsWithStats((flat & foreground).astype(np.uint8), connectivity=4)
    big = stats[:, cv2.CC_STAT_AREA] >= MIN_OBJECT_SHARE * foreground.size
    big[0] = False
    cores = np.where(big[labels], labels, 0)
    if not cores.any(): return []
    # For each pixel, the number of the closest core pixel -> the label of that core
    distance, nearest = cv2.distanceTransformWithLabels((cores == 0).astype(np.uint8), cv2.DIST_L2, 5,
                                                        labelType=cv2.DIST_LABEL_PIXEL)
    label_of = np.zeros(nearest.max() + 1, dtype=np.int32)
    label_of[nearest[cores > 0]] = cores[cores > 0]
    # Only the soft edge of an object: specks further away belong to none
    grown = np.where(foreground & (distance <= 4), label_of[nearest], 0)
    grown = cv2.resize(grown.astype(np.int32), (side, side), interpolation=cv2.INTER_NEAREST)
    return [grown == i for i in np.unique(grown) if i]


def split(image: Image.Image, mask: np.ndarray, class_name: str) -> list[np.ndarray]:
    """The single objects of this kind in the area of `mask`, the union of the selected masks
    (full-image size), with one paid call."""
    if not np.any(mask): return []
    square = _Square(mask, SPLIT_MARGIN)
    painted = _paint(square.image(image), SPLIT_PROMPT.format(name=class_name))
    found = [m for m in map(square.paste, _decode_instances(painted, square.side)) if m.any()]
    print(f"   - {NAME} split '{class_name}' {square.side}x{square.side} -> {painted.size}, {len(found)} object(s)")
    return found
