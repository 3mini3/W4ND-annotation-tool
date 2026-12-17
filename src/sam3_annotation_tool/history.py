"""Undo per operation: what the masks of an image looked like before each button press.

A step keeps the state from before the operation, so undoing Refine Masks or a bulk delete is one
step, however many masks it changed, and needs no model. Masks are never edited in place, only
replaced, so copying the state while the operation runs costs nothing; a step that is kept
stores its masks packed (one bit per pixel, only inside their box).

Steps belong to an image (GlobalStore) and are not saved with the project.
"""
from dataclasses import dataclass
from typing import Any, List, Optional

import numpy as np

from .utils import mask_bbox

# Older steps are dropped
MAX_STEPS = 50


@dataclass
class Step:
    label: str
    selected: Optional[List[str]]  # The selection before the step; None = every mask
    state: Optional[dict] = None   # The masks before the step; None = it only changed the selection
    saved: bool = False            # The step was auto-saved, so undoing it is too


@dataclass
class PackedMask:
    shape: tuple
    box: Optional[tuple] = None
    bits: Any = None


def _pack(mask):
    box = mask_bbox(mask)
    if box is None: return PackedMask(mask.shape)
    y0, y1, x0, x1 = box
    return PackedMask(mask.shape, box, np.packbits(mask[y0:y1, x0:x1].astype(bool), axis=1))


def _unpack(packed):
    mask = np.zeros(packed.shape, dtype=bool)
    if packed.box:
        y0, y1, x0, x1 = packed.box
        mask[y0:y1, x0:x1] = np.unpackbits(packed.bits, axis=1, count=x1 - x0).astype(bool)
    return mask


def copy_state(store) -> dict:
    """The masks, clicks and merges of an image. Shares the mask arrays."""
    return {
        "objects": {i: o.model_copy() for i, o in store.objects.items()},
        "deleted": {i: o.model_copy() for i, o in store.deleted.items()},
        "clicks": [c.model_copy() for c in store.clicks],
        "merges": list(store.merges),
        "refined": store.refined,
    }


def changed(store, state) -> bool:
    """Whether the image differs from a state made by copy_state (before it was packed)."""
    def same(a, b):
        return a.keys() == b.keys() and all(
            a[i].binary_mask is b[i].binary_mask and a[i].initial_mask is b[i].initial_mask
            and a[i].class_name == b[i].class_name and a[i].number == b[i].number for i in a)
    return not (same(store.objects, state["objects"]) and same(store.deleted, state["deleted"])
                and store.clicks == state["clicks"] and store.refined == state["refined"]
                and len(store.merges) == len(state["merges"]))


def _convert_masks(state, convert):
    """Replace every mask in the state. A mask used twice is converted once and stays shared."""
    done = {}
    for obj in [*state["objects"].values(), *state["deleted"].values()]:
        for field in ("binary_mask", "initial_mask"):
            mask = getattr(obj, field)
            if mask is None: continue
            if id(mask) not in done: done[id(mask)] = (convert(mask), mask)  # keeps `mask` alive: its id stays unique
            setattr(obj, field, done[id(mask)][0])


def pack(state):
    _convert_masks(state, _pack)
    return state


def unpack(state):
    _convert_masks(state, _unpack)
    return state


def restore(store, state):
    """Put an unpacked state back. The state must not be used again."""
    for key, value in state.items():
        setattr(store, key, value)
