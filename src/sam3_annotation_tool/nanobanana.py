"""Nano Banana 3 (Google, Gemini API) as the text-prompt segmentation model, instead of SAM3's selector.

Chosen at startup (`python app.py --model nanobanana3`). The model is called through the API, so
the image leaves this computer and every call is billed: needs GEMINI_API_KEY (an AI Studio key).

It isn't a segmentation model: asked to "decompose the layers", it returns a background layer and
RGBA layers of the objects. Their alpha channel is the mask (the layers keep the image's size and
positions). A layer can hold several objects, so each connected region of it becomes one object.
Touching objects stay in one region: split them in the editor or refine them with SAM3 clicks.

As with Molmo3, SAM3's text model isn't loaded; only its tracker stays (refinement, points).
"""
import base64
import io
import os
import time
from typing import Optional

import cv2
import numpy as np
from PIL import Image

from .schemas import ObjectState

NAME = "nanobanana3"
MODEL_ID = os.environ.get("NANOBANANA_MODEL_ID", "gemini-nano-banana-3")
# PNG (transparency) output is only available in v1beta; v1 serves image/jpeg only
API_VERSION = "v1beta"
API_KEY_ENV = "GEMINI_API_KEY"
TIMEOUT_MS = 120_000
RETRIES = 3

# What the model is asked for each text prompt. The text can be a word or a description
# ("the sheep facing left"): the model reads it as an instruction, not as a class label.
PROMPT = ("Decompose the layers in this image, but only extract: {}. "
          "Return every matching object as its own transparent layer, keeping its original "
          "position and size, plus one background layer.")

ALPHA_THRESHOLD = 128
# A layer covering more of the image than this is the background, not an object
BACKGROUND_COVERAGE = 0.9
# Regions smaller than this share of the image are specks (matting fringes), not objects
MIN_AREA_FRACTION = 0.0003
MIN_AREA_PIXELS = 20

_CLIENT = None


def is_nanobanana(model_name: Optional[str]) -> bool:
    return model_name == NAME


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
        raise RuntimeError(f"{NAME} needs an API key: enter it in the API key field of the Input tab, or set "
                           f"the {API_KEY_ENV} environment variable (a Google AI Studio key).")
    try:
        from google import genai
    except ImportError as e:
        raise RuntimeError(f"{NAME} needs the google-genai package: run `uv pip install google-genai` "
                           "(or start the app with `uv run --with google-genai app.py ...`).") from e
    _CLIENT = genai.Client(api_key=key, http_options={"api_version": API_VERSION, "timeout": TIMEOUT_MS})
    return _CLIENT


def _generate_layers(image: Image.Image, prompt: str) -> list[Image.Image]:
    """One API call: the layers the model returns (background first). Retries on rate limits
    and temporary server errors."""
    client = _client()  # First: a missing key or package is reported before anything else
    from google.genai import interactions
    buf = io.BytesIO()
    image.save(buf, "PNG")
    data = base64.b64encode(buf.getvalue()).decode()
    for attempt in range(1, RETRIES + 1):
        try:
            interaction = client.interactions.create(
                model=MODEL_ID,
                input=[interactions.ImageContent(data=data, mime_type="image/png"),
                       interactions.TextContent(text=prompt)],
                response_format=[interactions.ImageResponseFormat(mime_type="image/png")],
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
    layers = []
    for step in getattr(interaction, "steps", None) or []:
        if getattr(step, "type", None) != "model_output": continue
        for block in step.content or []:
            if getattr(block, "type", None) == "image" and getattr(block, "data", None):
                layers.append(Image.open(io.BytesIO(base64.b64decode(block.data))))
    return layers


def layers_to_objects(layers: list[Image.Image], class_name: str, image_size, offset=(0, 0)) -> list[ObjectState]:
    """Every object in the foreground layers as an object of `class_name`, in full-image pixels.

    `layers` have the size of the (cropped) image the model saw, which starts at `offset` in the
    full image of `image_size` (w, h). The alpha channel is the mask; a layer with no alpha
    channel, or one that covers almost everything, is the background and is skipped."""
    from .inference import get_bbox_from_mask
    w, h = image_size
    ox, oy = offset
    objects = []
    for layer in layers:
        if layer.mode != "RGBA": continue
        alpha = np.asarray(layer.getchannel("A")) > ALPHA_THRESHOLD
        if alpha.mean() > BACKGROUND_COVERAGE: continue
        n, labels = cv2.connectedComponents(alpha.astype(np.uint8), connectivity=8)
        min_area = max(MIN_AREA_PIXELS, MIN_AREA_FRACTION * alpha.size)
        for i in range(1, n):
            region = labels == i
            if region.sum() < min_area: continue
            mask = np.zeros((h, w), dtype=bool)
            mh, mw = min(region.shape[0], h - oy), min(region.shape[1], w - ox)
            mask[oy:oy + mh, ox:ox + mw] = region[:mh, :mw]
            box = get_bbox_from_mask(mask)
            if box is None: continue
            objects.append(ObjectState(score=1.0, anchor_box=box, binary_mask=mask,
                                       initial_mask=mask, class_name=class_name))
    return objects


def _match_size(layers: list[Image.Image], size) -> list[Image.Image]:
    """Layers at the size of the image that was sent (the model keeps it; resize if it ever doesn't)."""
    return [layer if layer.size == tuple(size) else layer.resize(size, Image.NEAREST) for layer in layers]


def search(image: Image.Image, searches, crop_box=None) -> list[ObjectState]:
    """Text-prompt segmentation with Nano Banana 3. `searches`: [(prompt text, class name), ...]."""
    image = image.convert("RGB")
    full_size = image.size
    offset = (0, 0)
    if crop_box:
        x1, y1 = max(0, crop_box[0]), max(0, crop_box[1])
        x2, y2 = min(full_size[0], crop_box[2]), min(full_size[1], crop_box[3])
        if x2 > x1 and y2 > y1:
            image = image.crop((x1, y1, x2, y2))
            offset = (x1, y1)

    candidates = []
    for text, class_name in searches:
        if not text: continue
        prompt = PROMPT.format(text.strip())
        layers = _match_size(_generate_layers(image, prompt), image.size)
        found = layers_to_objects(layers, class_name, full_size, offset)
        print(f"   - {NAME} '{text.strip()}' -> {len(layers)} layers, {len(found)} x '{class_name}'")
        candidates.extend(found)
    return candidates
