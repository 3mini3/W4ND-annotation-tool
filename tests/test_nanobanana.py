"""Nano Banana 3 for re-cutting masks. The API is faked: no network, no key, no cost."""
import json
import os
import sys

import numpy as np
import pytest
from PIL import Image

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.sam3_annotation_tool import inference, nanobanana


SIZE = (1000, 800)


def square(x1, y1, x2, y2, size=SIZE):
    mask = np.zeros(size[::-1], dtype=bool)
    mask[y1:y2, x1:x2] = True
    return mask


@pytest.fixture
def api(monkeypatch):
    """Fake API: paints `api.boxes` ((x1, y1, x2, y2), color), given in pixels of the square that
    was sent, at twice its size. `api.calls` keeps the requests."""
    class Api:
        pass
    api = Api()
    api.boxes, api.calls = [], []

    def fake_paint(image, prompt):
        api.calls.append((prompt, image.size))
        out = Image.new("RGB", (image.width * 2, image.height * 2), (6, 3, 9))  # not quite black
        for (x1, y1, x2, y2), color in api.boxes:
            out.paste(color, (2 * x1, 2 * y1, 2 * x2, 2 * y2))
        return out

    monkeypatch.setattr(nanobanana, "_paint", fake_paint)
    return api


def annotations(prompt):
    return json.loads(next(line for line in prompt.splitlines() if line.startswith("[{")))


def test_recut_sends_a_square_and_decodes_its_color(api):
    # 100x100 mask: 40% on each side + 16 px = 196x196, from (452, 352). Colors a bit off
    api.boxes = [((40, 40, 150, 150), (240, 20, 12)), ((0, 0, 4, 4), (255, 0, 0))]  # the object and a speck
    new = nanobanana.recut(Image.new("RGB", SIZE), square(500, 400, 600, 500), "berry")
    (prompt, sent), = api.calls
    assert sent == (196, 196) and "the first one is: berry" in prompt
    assert annotations(prompt) == [
        {"box_2d": [245, 245, 755, 755], "mask_hex_color": "#FF0000"},
        {"label": "segmentation background", "mask_hex_color": "#000000"}]
    assert np.array_equal(new, square(492, 392, 602, 502))


def test_touching_neighbors_get_their_own_color(api):
    # The neighbor touches the object on the right; a duplicate and an all-covering mask are not neighbors
    others = [square(600, 400, 700, 500), square(502, 400, 600, 500), square(0, 0, 1000, 800), square(0, 0, 50, 50)]
    api.boxes = [((48, 48, 148, 148), (255, 0, 0)), ((148, 48, 196, 148), (0, 255, 0))]
    new = nanobanana.recut(Image.new("RGB", SIZE), square(500, 400, 600, 500), "berry", others)
    boxes = annotations(api.calls[0][0])
    assert [b["mask_hex_color"] for b in boxes] == ["#FF0000", "#00FF00", "#000000"]
    assert boxes[1]["box_2d"] == [245, 755, 755, 1000]
    assert np.array_equal(new, square(500, 400, 600, 500))


def test_recut_at_the_border_of_the_photo(api):
    api.boxes = [((48, 48, 148, 148), (255, 0, 0))]
    new = nanobanana.recut(Image.new("RGB", SIZE), square(0, 0, 100, 100), "berry")
    assert api.calls[0][1] == (196, 196)  # still a square
    assert np.array_equal(new, square(0, 0, 100, 100))


def test_recut_returns_nothing_when_the_result_does_not_match(api):
    for boxes in ([], [((0, 0, 40, 40), (255, 0, 0))]):
        api.boxes = boxes
        assert nanobanana.recut(Image.new("RGB", SIZE), square(500, 400, 600, 500), "berry") is None


def test_a_stretched_result_is_an_error():
    with pytest.raises(RuntimeError, match="square"):
        nanobanana._decode(Image.new("RGB", (200, 100)), nanobanana.COLORS[:1], 100)


def test_split_gives_one_mask_per_color(api, monkeypatch):
    # The selection: 200x100 at (400, 300). 10% + 16 px around it: 256x256 from (372, 222)
    api.boxes = [((28, 78, 128, 178), (250, 40, 30)), ((128, 78, 228, 178), (30, 60, 250)),  # touching
                 ((10, 10, 40, 40), (250, 40, 30)),                                          # same color, apart
                 ((200, 10, 201, 11), (255, 255, 255))]                                      # a speck
    found = nanobanana.split(Image.new("RGB", SIZE), square(400, 300, 600, 400), "berry")
    (prompt, sent), = api.calls
    assert sent == (256, 256) and "each individual berry" in prompt
    expected = [square(400, 300, 500, 400), square(500, 300, 600, 400), square(382, 232, 412, 262)]
    assert len(found) == 3
    assert all(max(nanobanana.mask_iou(f, e) for f in found) > 0.97 for e in expected)
    assert not (found[0] & found[1]).any()


def test_split_survives_blurred_edges_and_texture():
    rng = np.random.default_rng(0)
    pixels = np.zeros((400, 400, 3), dtype=np.float32)
    pixels[100:300, 50:200], pixels[100:300, 200:350] = (230, 60, 40), (60, 200, 90)
    pixels = nanobanana.cv2.GaussianBlur(pixels, (5, 5), 0) + rng.integers(0, 8, pixels.shape)
    found = nanobanana._decode_instances(Image.fromarray(pixels.clip(0, 255).astype(np.uint8)), 400)
    assert len(found) == 2 and all(abs(m.sum() - 200 * 150) < 1500 for m in found)
    assert nanobanana._decode_instances(Image.new("RGB", (100, 100)), 100) == []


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


def test_it_is_not_a_startup_model():
    with pytest.raises(ValueError, match="nanobanana3"):
        inference.load_models("nanobanana3")
