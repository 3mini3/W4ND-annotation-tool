"""Nano Banana 3 as the text-prompt model. The API is faked: no network, no key, no cost."""
import os
import sys

import numpy as np
import pytest
from PIL import Image

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.sam3_annotation_tool import inference, nanobanana
from src.sam3_annotation_tool.inference import search_objects
from src.sam3_annotation_tool.schemas import PromptItem, SelectorInput


def rgba_layer(size, boxes):
    """A transparent layer with opaque squares at `boxes` (x1, y1, x2, y2)."""
    w, h = size
    alpha = np.zeros((h, w), dtype=np.uint8)
    for x1, y1, x2, y2 in boxes:
        alpha[y1:y2, x1:x2] = 255
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[..., 3] = alpha
    return Image.fromarray(rgba, "RGBA")


@pytest.fixture
def asked(monkeypatch):
    """Fake API: a background, one layer holding two separate squares, one layer with one square."""
    calls = []

    def fake_generate(image, prompt):
        calls.append((prompt, image.size))
        w, h = image.size
        return [Image.new("RGB", image.size),
                rgba_layer(image.size, [(0, 0, 10, 10), (20, 20, 30, 40)]),
                rgba_layer(image.size, [(w - 10, h - 10, w, h)])]

    monkeypatch.setattr(nanobanana, "_generate_layers", fake_generate)
    monkeypatch.setattr(inference, "TEXT_MODEL", nanobanana.NAME)
    return calls


def test_layers_become_objects_split_by_region(asked):
    found = search_objects(SelectorInput(image=Image.new("RGB", (100, 80)), text="sheep"))
    assert asked == [(nanobanana.PROMPT.format("sheep"), (100, 80))]
    assert [o.anchor_box for o in found] == [[0, 0, 9, 9], [20, 20, 29, 39], [90, 70, 99, 79]]
    assert all(o.class_name == "sheep" and o.binary_mask.shape == (80, 100) for o in found)


def test_descriptive_prompt_goes_into_the_instruction(asked):
    search_objects(SelectorInput(image=Image.new("RGB", (100, 80)), text=" the sheep facing left ",
                                 class_name_override="sheep"))
    assert "extract: the sheep facing left." in asked[0][0]


def test_crop_is_pasted_back_and_presets_run_each_prompt(asked):
    found = search_objects(SelectorInput(
        image=Image.new("RGB", (100, 80)), crop_box=[50, 40, 100, 80],
        prompts=[PromptItem(prompt="ripe strawberry", class_name="ripe"), PromptItem(prompt="leaf")]))
    assert [size for _, size in asked] == [(50, 40), (50, 40)]
    assert [o.class_name for o in found] == ["ripe"] * 3 + ["leaf"] * 3
    assert found[0].anchor_box == [50, 40, 59, 49]  # the crop starts at (50, 40)


def test_background_and_specks_are_skipped():
    size = (200, 200)
    layers = [rgba_layer(size, [(0, 0, 200, 190)]),          # covers >90%: background
              Image.new("RGB", size),                          # no alpha: background
              rgba_layer(size, [(50, 50, 52, 52), (100, 100, 140, 140)])]  # a speck and an object
    found = nanobanana.layers_to_objects(layers, "x", size)
    assert [o.anchor_box for o in found] == [[100, 100, 139, 139]]


def test_layers_of_another_size_are_resized():
    layer = rgba_layer((50, 40), [(0, 0, 25, 20)])
    (resized,) = nanobanana._match_size([layer], (100, 80))
    assert resized.size == (100, 80)
    found = nanobanana.layers_to_objects([resized], "x", (100, 80))
    assert found[0].anchor_box == [0, 0, 49, 39]


@pytest.fixture
def key_file(monkeypatch, tmp_path):
    """The key file in a temporary folder, without any key in the environment."""
    path = tmp_path / "cfg" / "gemini_api_key"
    monkeypatch.setattr(nanobanana, "KEY_FILE", str(path))
    monkeypatch.setattr(nanobanana, "_CLIENT", None)
    monkeypatch.delenv(nanobanana.API_KEY_ENV, raising=False)
    return path


def test_missing_key_is_a_clear_error(key_file):
    assert nanobanana.api_key() == "" and "No API key" in nanobanana.key_status()
    with pytest.raises(RuntimeError, match=nanobanana.API_KEY_ENV):
        nanobanana._client()


def test_saved_key_persists_wins_over_env_and_never_shows_in_status(key_file, monkeypatch):
    monkeypatch.setenv(nanobanana.API_KEY_ENV, "env-key")
    assert nanobanana.api_key() == "env-key"
    status = nanobanana.save_api_key("  ui-secret-key \n")
    assert key_file.read_text(encoding="utf-8") == "ui-secret-key"
    assert nanobanana.api_key() == "ui-secret-key"  # the key entered in the UI wins
    assert "ui-secret-key" not in status and "ui-secret-key" not in nanobanana.key_status()
    nanobanana.delete_api_key()
    assert not key_file.exists() and nanobanana.api_key() == "env-key"
    nanobanana.delete_api_key()  # Nothing saved: no error


def test_bad_keys_are_rejected_and_the_cached_client_is_dropped(key_file, monkeypatch):
    for bad in ("", "   ", "two words"):
        with pytest.raises(ValueError):
            nanobanana.save_api_key(bad)
    assert not key_file.exists()
    monkeypatch.setattr(nanobanana, "_CLIENT", object())
    nanobanana.save_api_key("k")
    assert nanobanana._CLIENT is None


def test_model_is_a_valid_startup_choice():
    assert nanobanana.is_nanobanana("nanobanana3") and not nanobanana.is_nanobanana("sam3")
    with pytest.raises(ValueError, match="nanobanana3"):
        inference.load_models("nanobanana9")
