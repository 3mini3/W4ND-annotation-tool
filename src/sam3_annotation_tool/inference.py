import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from threading import RLock
from collections import OrderedDict

import torch
import numpy as np
from PIL import Image
import warnings
import logging
from transformers import (
    Sam3Model, Sam3Processor, # type: ignore
    Sam3TrackerModel, Sam3TrackerProcessor, # type: ignore
    logging as transformers_logging
)
from .schemas import ObjectState, PointClick, SelectorInput
from typing import Optional, Any

# Suppress specific warnings
warnings.filterwarnings("ignore", message=".*The OrderedVocab you are attempting to save contains holes.*")
warnings.filterwarnings("ignore", message=".*You are using a model of type sam3_video to instantiate a model of type sam3_tracker.*")
transformers_logging.set_verbosity_error()

device = "cuda" if torch.cuda.is_available() else "cpu"
# The tracker (refinement, point prompts) moves to the CPU when the GPU is full (beside Molmo3)
trk_device = device
# GPU memory kept free for Molmo3 when deciding where the tracker goes
MOLMO_RESERVE_GB = 1.5
# Text-prompt model, fixed at startup: "sam3" or a Molmo3 choice (molmo.MODEL_CHOICES)
TEXT_MODEL = "sam3"

# Global Models (loaded once)
_IMG_MODEL: Optional[Any] = None
_IMG_PROCESSOR: Optional[Any] = None
_TRK_MODEL: Optional[Any] = None
_TRK_PROCESSOR: Optional[Any] = None

# Image embeddings of recent refine crops: (image key, crop box) -> (embeddings, original sizes).
# Clicks on the same mask usually keep its crop, so only the first click runs the image encoder.
_EMBED_CACHE: "OrderedDict[tuple, tuple]" = OrderedDict()
EMBED_CACHE_SIZE = 6



# Only this process owns these global models. Hold the same lock for both
# ordinary forwards and the opt-in transaction, including all tiles.
_MODEL_LOCK = RLock()
_MODE = ContextVar("sam3_inference_mode", default=(False, False))


def _release_selector():
    global _IMG_MODEL, _IMG_PROCESSOR
    _IMG_MODEL = _IMG_PROCESSOR = None


def _release_tracker():
    global _TRK_MODEL, _TRK_PROCESSOR
    _EMBED_CACHE.clear()
    _TRK_MODEL = _TRK_PROCESSOR = None


def _release_unused_cuda():
    if device == "cuda":
        torch.cuda.empty_cache()


@contextmanager
def inference_mode(*, low_memory=False, tiled=False):
    """Opt-in options for one synchronous UI action (not saved in projects)."""
    with _MODEL_LOCK:
        if (low_memory or tiled) and TEXT_MODEL != "sam3":
            raise ValueError("Low memory and tiled inference require the SAM3 text backend.")
        token = _MODE.set((bool(low_memory), bool(tiled)))
        try:
            yield
        finally:
            _MODE.reset(token)


def _model_stage(stage):
    def decorate(fn):
        @wraps(fn)
        def wrapped(*args, **kwargs):
            with _MODEL_LOCK:
                low_memory, tiled = _MODE.get()
                if stage == "tracker" and tiled:
                    raise ValueError("Tiled inference only works with SAM3 text prompts or presets.")
                if not low_memory:
                    if (TEXT_MODEL == "sam3" and _IMG_MODEL is None) or _TRK_MODEL is None:
                        load_models()
                    if stage == "selector" and tiled:
                        from .tiled_inference import search_tiled
                        return search_tiled(args[0] if args else kwargs["selector_input"], fn)
                    return fn(*args, **kwargs)
                try:
                    if stage == "selector":
                        _release_tracker()
                        _release_unused_cuda()
                        if _IMG_MODEL is None or _IMG_PROCESSOR is None:
                            _load_selector(True)
                        if tiled:
                            from .tiled_inference import search_tiled
                            return search_tiled(args[0] if args else kwargs["selector_input"], fn)
                    else:
                        _release_selector()
                        if _TRK_MODEL is None or trk_device != "cpu":
                            _release_tracker()
                            _release_unused_cuda()
                            _load_tracker(True, force_cpu=True)
                    return fn(*args, **kwargs)
                finally:
                    _release_selector()
                    _release_tracker()
                    _release_unused_cuda()
        return wrapped
    return decorate


def _load_selector(local_only):
    global _IMG_MODEL, _IMG_PROCESSOR
    processor = Sam3Processor.from_pretrained("facebook/sam3", local_files_only=local_only)
    model = Sam3Model.from_pretrained("facebook/sam3", local_files_only=local_only).to(device)
    _IMG_PROCESSOR, _IMG_MODEL = processor, model


def _image_key(image: Image.Image) -> str:
    """A key that stays with this image object (ids can be reused after it's freed)."""
    key = getattr(image, "_sam3_key", None)
    if key is None:
        key = uuid.uuid4().hex
        image._sam3_key = key
    return key


def _crop_embeddings(key: tuple, crop: Image.Image):
    """Embeddings of a crop for the tracker, from the cache if it was encoded recently."""
    cached = _EMBED_CACHE.get(key)
    if cached is not None:
        _EMBED_CACHE.move_to_end(key)
        return cached
    image_inputs = _TRK_PROCESSOR(images=crop, return_tensors="pt").to(trk_device)
    cached = (_TRK_MODEL.get_image_embeddings(image_inputs["pixel_values"]), image_inputs["original_sizes"])
    _EMBED_CACHE[key] = cached
    while len(_EMBED_CACHE) > EMBED_CACHE_SIZE:
        _EMBED_CACHE.popitem(last=False)
    return cached

# facebook/sam3 stores the tracker under "tracker_model." (plus its own neck and the detector's
# backbone). transformers 5.0 renamed these on load; 5.5 no longer does, and then silently leaves
# the mask decoder and prompt encoder at random init (masks come out ~2x too big). So name them here.
TRACKER_KEY_MAPPING = {
    r"^tracker_model\.(.+)": r"\1",
    r"^detector_model\.vision_encoder\.backbone\.": "vision_encoder.backbone.",
    r"^tracker_neck\.": "vision_encoder.neck.",
}

def _load_tracker(local_only: bool, reserve_gb: float = 0.0, *, force_cpu=False):
    """The SAM3 tracker on the GPU, or on the CPU when it doesn't fit there
    (with `reserve_gb` left over for another model's activations)."""
    global _TRK_MODEL, _TRK_PROCESSOR, trk_device
    _TRK_PROCESSOR = Sam3TrackerProcessor.from_pretrained("facebook/sam3", local_files_only=local_only)
    model, info = Sam3TrackerModel.from_pretrained(
        "facebook/sam3", local_files_only=local_only, key_mapping=TRACKER_KEY_MAPPING, output_loading_info=True
    )
    if info["missing_keys"]:
        raise RuntimeError(f"SAM3 tracker weights missing after load: {sorted(info['missing_keys'])[:5]} ...")
    trk_device = "cpu" if force_cpu else device
    if trk_device == "cuda":
        # Windows doesn't fail when the GPU is full: it spills into shared memory and everything
        # crawls. So check the room first, keeping some for the other model's activations.
        free, _ = torch.cuda.mem_get_info()
        need = sum(p.numel() * p.element_size() for p in model.parameters()) + reserve_gb * 2**30
        if free < need:
            print(f"⚠️  {free / 2**30:.1f} GB GPU memory left, the SAM3 tracker needs {need / 2**30:.1f} GB: "
                  "it runs on the CPU (clicks are slower)")
            trk_device = "cpu"
    try:
        _TRK_MODEL = model.to(trk_device)
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        print("⚠️  No GPU memory left for the SAM3 tracker: it runs on the CPU (clicks are slower)")
        _TRK_MODEL = model.to("cpu")
        trk_device = "cpu"


def load_models(text_model: Optional[str] = None):
    """Load the models once. `text_model`: "sam3" (default) or a Molmo3 choice; with Molmo3,
    SAM3's text model isn't loaded, only its tracker (loaded after Molmo3, so Molmo3 gets the GPU)."""
    with _MODEL_LOCK:
        _load_models(text_model)


def _load_models(text_model):
    global TEXT_MODEL
    from . import molmo
    if text_model:
        if text_model not in molmo.MODEL_CHOICES:
            raise ValueError(f"Unknown model '{text_model}'. Choose one of: {', '.join(molmo.MODEL_CHOICES)}")
        TEXT_MODEL = text_model
    if _TRK_MODEL is not None and (_IMG_MODEL is not None or molmo.is_molmo(TEXT_MODEL)): return

    print(f"🖥️  Using compute device: {device}")
    if molmo.is_molmo(TEXT_MODEL):
        molmo.load(TEXT_MODEL)
        print("⏳ Loading the SAM3 tracker (refinement)...")
        # Molmo3 needs room for its activations (images are split into up to 8 crops)
        try:
            _load_tracker(True, reserve_gb=MOLMO_RESERVE_GB)
        except OSError:
            _load_tracker(False, reserve_gb=MOLMO_RESERVE_GB)
        print(f"✅ All models loaded! Text prompts: {TEXT_MODEL}, tracker on {trk_device}")
        return
    print("⏳ Loading SAM3 Models...")
    
    # Use local_files_only=True to skip network checks (faster, more consistent)
    local_only = True
    
    try:
        # 1. Selector (Sam3Model)
        if _IMG_MODEL is None or _IMG_PROCESSOR is None:
            _load_selector(local_only)
        
        # 2. Refiner (Sam3TrackerModel)
        if _TRK_MODEL is None:
            _load_tracker(local_only)
        
    except OSError:
        # Models not cached, need to download first
        print(f"⚠️  Models not in cache, downloading... (this only happens once)")
        if _IMG_MODEL is None or _IMG_PROCESSOR is None:
            _load_selector(False)
        if _TRK_MODEL is None:
            _load_tracker(False)
    
    print(f"✅ All models loaded!")

def get_bbox_from_mask(mask_arr):
    if mask_arr is None: return None
    if mask_arr.max() == 0: return None
    
    y_indices, x_indices = np.where(mask_arr > 0)
    if len(y_indices) == 0: return None
    
    x1, x2 = np.min(x_indices), np.max(x_indices)
    y1, y2 = np.min(y_indices), np.max(y_indices)
    # Cast to int for schema compatibility
    return [int(x1), int(y1), int(x2), int(y2)]

@_model_stage("selector")
def search_objects(selector_input: SelectorInput) -> list[ObjectState]:
    """
    Stage A: The Selector
    """
    from . import molmo
    if molmo.is_molmo(TEXT_MODEL):
        # Molmo3 takes text only; boxes are SAM3 examples (the UI warns about them)
        if selector_input.prompts:
            searches = [(item.prompt, item.label) for item in selector_input.prompts]
        else:
            searches = [(selector_input.text, selector_input.class_name_override or selector_input.text or "Object")]
        return molmo.search(TEXT_MODEL, selector_input.image, searches, selector_input.crop_box)

    if _IMG_MODEL is None: load_models()
    assert _IMG_MODEL is not None
    assert _IMG_PROCESSOR is not None
    
    image = selector_input.image.convert("RGB")
    original_w, original_h = image.size
    
    # Handle Cropping
    crop_offset_x, crop_offset_y = 0, 0
    if selector_input.crop_box:
        cx1, cy1, cx2, cy2 = selector_input.crop_box
        
        # Ensure valid crop within image bounds
        cx1 = max(0, cx1)
        cy1 = max(0, cy1)
        cx2 = min(original_w, cx2)
        cy2 = min(original_h, cy2)
        
        if cx2 > cx1 and cy2 > cy1:
            image = image.crop((cx1, cy1, cx2, cy2))
            crop_offset_x, crop_offset_y = cx1, cy1
            print(f"✂️  Cropped image to: {image.size} (Offset: {crop_offset_x}, {crop_offset_y})")
    
    # Prepare inputs
    input_boxes = None
    input_labels = None
    
    if selector_input.input_boxes:
        # Adjust boxes to crop coordinates
        adjusted_boxes = []
        for box in selector_input.input_boxes:
            bx1, by1, bx2, by2 = box
            # Subtract offset
            bx1 -= crop_offset_x
            by1 -= crop_offset_y
            bx2 -= crop_offset_x
            by2 -= crop_offset_y
            # Clip to crop bounds (0 to crop_w/h)
            crop_w, crop_h = image.size
            bx1 = max(0, min(crop_w, bx1))
            by1 = max(0, min(crop_h, by1))
            bx2 = max(0, min(crop_w, bx2))
            by2 = max(0, min(crop_h, by2))
            
            adjusted_boxes.append([float(bx1), float(by1), float(bx2), float(by2)])
            
        # SAM3 expects [[ [x1, y1, x2, y2], ... ]] for batch size 1
        input_boxes = [adjusted_boxes]
        
        if selector_input.input_labels:
             # Shape: (Batch, N_boxes) -> [[1, 0, ...]]
             input_labels = [selector_input.input_labels]
    
    print(f"🔍 Search Inputs:")
    print(f"   - Text: {[p.prompt for p in selector_input.prompts] or selector_input.text}")
    print(f"   - Boxes: {input_boxes}")
    print(f"   - Box Labels: {input_labels if 'input_labels' in locals() else 'None'}")
    print(f"   - Image Size: {image.size}")
        
    # Note: Sam3Processor might not support input_labels directly in the same way as input_boxes for prompt encoding
    # If the model supports it, we should pass it. If not, we might need to filter boxes manually or check documentation.
    # Assuming standard SAM-like behavior where boxes don't usually have labels in this specific API call unless it's point prompts.
    # However, for "Include/Exclude" areas, if the model treats all boxes as "Include", we have a problem.
    # Let's check if we can pass it.
    
    # SAM3 requires input_ids even if only using boxes. 
    # If no text is provided, we pass a dummy empty string to generate padding tokens.
    # text_input = [selector_input.text] if (selector_input.text and selector_input.text.strip()) else [""]
    
    # User instruction: Pass [None] if text is empty, do not pass "" or None
    # text_input = [selector_input.text] if (selector_input.text and selector_input.text.strip()) else [None]

    # Each entry is (text or None, class name). A preset has several, a normal search has one.
    if selector_input.prompts:
        searches = [(item.prompt, item.label) for item in selector_input.prompts]
    else:
        text = selector_input.text if (selector_input.text and selector_input.text.strip()) else None
        searches = [(text, selector_input.class_name_override or selector_input.text or "Object")]

    candidates = []
    with torch.no_grad():
        # The vision encoder is the slow part and doesn't depend on the prompt: run it once.
        image_inputs = _IMG_PROCESSOR(images=image, return_tensors="pt").to(device)
        vision_embeds = _IMG_MODEL.get_vision_features(pixel_values=image_inputs["pixel_values"])

        for text, class_name in searches:
            # Construct arguments dynamically to omit missing inputs
            processor_kwargs = {
                "original_sizes": image_inputs["original_sizes"],
                "return_tensors": "pt"
            }
            if text is not None:
                processor_kwargs["text"] = [text]
            if input_boxes is not None:
                processor_kwargs["input_boxes"] = input_boxes
            if input_labels is not None:
                processor_kwargs["input_boxes_labels"] = input_labels

            inputs = _IMG_PROCESSOR(**processor_kwargs).to(device)
            original_sizes = inputs.pop("original_sizes")
            outputs = _IMG_MODEL(vision_embeds=vision_embeds, **inputs)

            results = _IMG_PROCESSOR.post_process_instance_segmentation(
                outputs,
                threshold=0.4, # Configurable?
                target_sizes=original_sizes.tolist()
            )[0]

            found = _results_to_objects(
                results, class_name, selector_input.crop_box,
                (original_w, original_h), (crop_offset_x, crop_offset_y)
            )
            print(f"   - '{text}' -> {len(found)} x '{class_name}'")
            candidates.extend(found)

    return candidates

def _results_to_objects(results, class_name, crop_box, image_size, crop_offset) -> list[ObjectState]:
    """Convert post-processed results to full-image objects of one class."""
    original_w, original_h = image_size
    crop_offset_x, crop_offset_y = crop_offset

    candidates = []
    # The processor returns integer masks, the rest of the app uses boolean ones
    raw_masks = results['masks'].cpu().numpy().astype(bool) # [N, H, W] or [N, 1, H, W]
    raw_scores = results['scores'].cpu().numpy()
    
    if raw_masks.ndim == 4: raw_masks = raw_masks.squeeze(1)
    
    for idx, mask in enumerate(raw_masks):
        # mask is boolean/binary for the CROPPED image
        
        # Restore to full size if cropped
        if crop_box:
            full_mask = np.zeros((original_h, original_w), dtype=bool)
            # Paste cropped mask back
            # mask shape is (crop_h, crop_w)
            mh, mw = mask.shape
            full_mask[crop_offset_y:crop_offset_y+mh, crop_offset_x:crop_offset_x+mw] = mask
            mask = full_mask
            
        anchor_box = get_bbox_from_mask(mask)
        if anchor_box is None: continue
        
        candidates.append(ObjectState(
            score=float(raw_scores[idx]),
            anchor_box=anchor_box,
            binary_mask=mask,
            initial_mask=mask, # Save copy for undo
            class_name=class_name
        ))
        
    return candidates

def group_points(points: list[PointClick]) -> list[list[PointClick]]:
    """One group per include point. Each exclude point joins its nearest include point."""
    groups = [[p] for p in points if p.label == 1]
    for p in points:
        if p.label == 1 or not groups: continue
        nearest = min(groups, key=lambda g: (g[0].x - p.x) ** 2 + (g[0].y - p.y) ** 2)
        nearest.append(p)
    return groups

@_model_stage("tracker")
def segment_points(image: Image.Image, points: list[PointClick], crop_box: Optional[list[int]] = None) -> list[ObjectState]:
    """Segment one object per include point, without text or box prompts."""
    if _TRK_MODEL is None: load_models()
    assert _TRK_MODEL is not None
    assert _TRK_PROCESSOR is not None

    image = image.convert("RGB")
    original_w, original_h = image.size

    ox, oy = 0, 0
    if crop_box:
        cx1, cy1 = max(0, crop_box[0]), max(0, crop_box[1])
        cx2, cy2 = min(original_w, crop_box[2]), min(original_h, crop_box[3])
        if cx2 > cx1 and cy2 > cy1:
            image = image.crop((cx1, cy1, cx2, cy2))
            ox, oy = cx1, cy1
    crop_w, crop_h = image.size

    # Points outside the crop can't be segmented
    points = [p for p in points if ox <= p.x < ox + crop_w and oy <= p.y < oy + crop_h]
    groups = group_points(points)
    if not groups: return []

    print(f"📍 Segmenting {len(groups)} point object(s) on {image.size}")

    candidates = []
    with torch.no_grad():
        image_inputs = _TRK_PROCESSOR(images=image, return_tensors="pt").to(trk_device)
        sizes = image_inputs["original_sizes"]
        embeddings = _TRK_MODEL.get_image_embeddings(image_inputs["pixel_values"])

        for group in groups:
            inputs = _TRK_PROCESSOR(
                original_sizes=sizes,
                input_points=[[[[float(p.x - ox), float(p.y - oy)] for p in group]]],
                input_labels=[[[p.label for p in group]]],
                return_tensors="pt"
            ).to(trk_device)
            inputs.pop("original_sizes")
            outputs = _TRK_MODEL(image_embeddings=embeddings, multimask_output=False, **inputs)
            crop_mask = _TRK_PROCESSOR.post_process_masks(
                outputs.pred_masks.cpu(), sizes.cpu(), binarize=True
            )[0][0, 0].numpy()

            mask = np.zeros((original_h, original_w), dtype=bool)
            mask[oy:oy+crop_h, ox:ox+crop_w] = crop_mask
            anchor_box = get_bbox_from_mask(mask)
            if anchor_box is None: continue

            candidates.append(ObjectState(
                score=float(outputs.iou_scores[0, 0, 0]),
                anchor_box=anchor_box,
                binary_mask=mask,
                initial_mask=mask,
                class_name=group[0].class_name or "Object"
            ))

    return candidates

@_model_stage("tracker")
def refine_object(image: Image.Image, obj_state: ObjectState) -> np.ndarray:
    """
    Stage B: The Refiner
    """
    print(f"🔧 Refine Inputs:")
    print(f"   - Anchor Box: {obj_state.anchor_box}")
    print(f"   - Points: {obj_state.input_points}")
    print(f"   - Point Labels: {obj_state.input_labels}")

    if _TRK_MODEL is None: load_models()
    assert _TRK_MODEL is not None
    assert _TRK_PROCESSOR is not None
    
    original_w, original_h = image.size
    image_key = _image_key(image)
    image = image.convert("RGB")
    
    # --- Dynamic Cropping Logic ---
    # 1. Determine bounding box of interest (Anchor Box + All Input Points)
    # This is the "Refinement Box" that encompasses the object and new points
    rx1, ry1, rx2, ry2 = obj_state.anchor_box
    
    if obj_state.input_points:
        for pt in obj_state.input_points:
            px, py = pt
            rx1 = min(rx1, px)
            ry1 = min(ry1, py)
            rx2 = max(rx2, px)
            ry2 = max(ry2, py)
            
    # 2. Add Padding (25%) to create the Crop Box
    width = rx2 - rx1
    height = ry2 - ry1
    padding = int(max(width, height) * 0.25)
    
    cx1 = max(0, int(rx1 - padding))
    cy1 = max(0, int(ry1 - padding))
    cx2 = min(original_w, int(rx2 + padding))
    cy2 = min(original_h, int(ry2 + padding))
    
    crop_offset_x, crop_offset_y = cx1, cy1
    
    # 3. Crop Image
    if cx2 > cx1 and cy2 > cy1:
        image = image.crop((cx1, cy1, cx2, cy2))
    else:
        crop_offset_x, crop_offset_y = 0, 0
        
    # --- Coordinate Adjustment ---
    
    # Use the Refinement Box (tight) as the prompt, adjusted to crop coordinates
    box_float = [
        float(rx1 - crop_offset_x), 
        float(ry1 - crop_offset_y), 
        float(rx2 - crop_offset_x), 
        float(ry2 - crop_offset_y)
    ]
    
    # Adjust Points
    points_float = []
    for p in obj_state.input_points:
        points_float.append([float(p[0] - crop_offset_x), float(p[1] - crop_offset_y)])
    
    # Prepare inputs
    input_boxes = [[box_float]]
    
    # Nesting for Sam3TrackerProcessor:
    # input_points: 4 levels [Image, Object, Point, Coords]
    # input_labels: 3 levels [Image, Object, Label]
    
    # obj_state.input_points is List[List[float]] (Points for 1 object) -> Level 3 & 4
    # So we need to wrap it in [ [ ... ] ] for Image and Object levels
    input_points = [[points_float]] 
    
    # obj_state.input_labels is List[int] (Labels for 1 object) -> Level 3
    # So we need to wrap it in [ [ ... ] ] for Image and Object levels
    input_labels = [[obj_state.input_labels]]
    
    with torch.no_grad():
        # The image encoder runs once per crop; later clicks reuse its embeddings
        embeddings, sizes = _crop_embeddings((image_key, cx1, cy1, cx2, cy2), image)
        inputs = _TRK_PROCESSOR(
            original_sizes=sizes,
            input_boxes=input_boxes,
            input_points=input_points,
            input_labels=input_labels,
            return_tensors="pt"
        ).to(trk_device)
        inputs.pop("original_sizes")
        outputs = _TRK_MODEL(image_embeddings=embeddings, multimask_output=False, **inputs)

    masks = _TRK_PROCESSOR.post_process_masks(
        outputs.pred_masks.cpu(),
        sizes.cpu(),
        binarize=True
    )[0]
    
    final_mask_crop = masks[0].numpy()
    if final_mask_crop.ndim == 3: final_mask_crop = final_mask_crop[0]
    
    # --- Restore Mask to Full Size ---
    final_mask = np.zeros((original_h, original_w), dtype=bool)
    
    mh, mw = final_mask_crop.shape
    final_mask[crop_offset_y:crop_offset_y+mh, crop_offset_x:crop_offset_x+mw] = final_mask_crop
    
    return final_mask
