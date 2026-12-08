"""Molmo3 as the text-prompt model. The model is faked: no download, no GPU."""
import os
import sys

import numpy as np
import pytest
from PIL import Image

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.sam3_annotation_tool import inference, molmo
from src.sam3_annotation_tool.inference import search_objects
from src.sam3_annotation_tool.schemas import PromptItem, SelectorInput


class FakeProcessor:
    """Masks are passed through as boolean arrays instead of RLE."""
    @staticmethod
    def rle_to_mask(rle):
        return rle


def square(size, box):
    w, h = size
    m = np.zeros((h, w), dtype=bool)
    x1, y1, x2, y2 = box
    m[y1:y2, x1:x2] = True
    return m


@pytest.fixture
def asked(monkeypatch):
    """Fake Molmo3: answers every prompt with two squares in the image it was shown."""
    calls = []

    def fake_ask(model, processor, image, prompt):
        calls.append((prompt, image.size))
        return {"multi_modal": [
            {"type": "segmentation", "label": "x", "confidence": 0.8,
             "masks": [square(image.size, (0, 0, 10, 10)), square(image.size, (20, 20, 30, 40))]},
            {"type": "points", "label": "x", "coordinates": [{"x": 1, "y": 1}]},  # no masks: skipped
        ]}

    monkeypatch.setattr(molmo, "load", lambda name: (None, FakeProcessor()))
    monkeypatch.setattr(inference, "TEXT_MODEL", "molmo3-8b-4bit")
    monkeypatch.setattr(molmo, "_ask", fake_ask)
    return calls


def test_molmo_masks_become_objects(asked):
    image = Image.new("RGB", (100, 80))
    found = search_objects(SelectorInput(image=image, text="strawberry"))
    assert asked == [("Segment every strawberry.", (100, 80))]
    assert [o.anchor_box for o in found] == [[0, 0, 9, 9], [20, 20, 29, 39]]
    assert all(o.class_name == "strawberry" and o.score == pytest.approx(0.8) for o in found)
    assert found[0].binary_mask.shape == (80, 100)


def test_molmo_crop_is_pasted_back_and_presets_run_each_prompt(asked):
    image = Image.new("RGB", (100, 80))
    found = search_objects(SelectorInput(
        image=image, crop_box=[50, 40, 100, 80],
        prompts=[PromptItem(prompt="ripe strawberry", class_name="ripe"), PromptItem(prompt="leaf")]))
    assert asked == [("Segment every ripe strawberry.", (50, 40)), ("Segment every leaf.", (50, 40))]
    assert [o.class_name for o in found] == ["ripe", "ripe", "leaf", "leaf"]
    # The crop starts at (50, 40) in the full image
    assert found[0].anchor_box == [50, 40, 59, 49]
    assert found[0].binary_mask.shape == (80, 100)


def test_sam3_stays_the_default():
    assert inference.TEXT_MODEL == molmo.SAM3 == molmo.MODEL_CHOICES[0]
    assert not molmo.is_molmo("sam3") and molmo.is_molmo("molmo3-8b-4bit")
    with pytest.raises(ValueError):
        inference.load_models("molmo9")
