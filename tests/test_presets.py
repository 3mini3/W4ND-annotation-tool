"""Preset tests. These don't load the SAM3 models."""
import os
import sys

import pytest
from PIL import Image

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.sam3_annotation_tool import controller as controller_module
from src.sam3_annotation_tool import presets
from src.sam3_annotation_tool.schemas import PromptItem


@pytest.fixture
def path(tmp_path):
    return str(tmp_path / "presets.json")


def test_defaults_are_available_without_a_file(path):
    items = presets.get_preset("Strawberry (berry + stems)", path)
    assert [i.label for i in items] == ["berry", "top leaves and stems"]
    assert not os.path.exists(path)


def test_save_keeps_other_presets_and_handles_japanese(path):
    name = presets.save_preset(" いちご ", [PromptItem(prompt="berry", class_name="実")], path)
    assert name == "いちご"
    assert set(presets.load_presets(path)) == {"Strawberry (berry + stems)", "いちご"}
    assert presets.get_preset("いちご", path)[0].class_name == "実"


def test_delete(path):
    presets.delete_preset("Strawberry (berry + stems)", path)
    assert presets.load_presets(path) == {}
    with pytest.raises(ValueError):
        presets.delete_preset("Strawberry (berry + stems)", path)


@pytest.mark.parametrize("name, items", [
    ("", [PromptItem(prompt="berry")]),
    ("  ", [PromptItem(prompt="berry")]),
    ("empty", []),
])
def test_invalid_presets_are_rejected(path, name, items):
    with pytest.raises(ValueError):
        presets.save_preset(name, items, path)
    assert not os.path.exists(path)


def test_broken_file_is_not_overwritten(path):
    with open(path, "w", encoding="utf-8") as f:
        f.write("{broken")
    with pytest.raises(ValueError):
        presets.save_preset("new", [PromptItem(prompt="berry")], path)
    with open(path, encoding="utf-8") as f:
        assert f.read() == "{broken"


def test_rows_round_trip_and_skip_blanks():
    rows = [[" berry ", ""], ["", "ignored"], [None, None], ["stem", "stems"]]
    items = presets.rows_to_items(rows)
    assert [(i.prompt, i.class_name, i.label) for i in items] == [
        ("berry", "", "berry"),
        ("stem", "stems", "stems"),
    ]
    assert presets.rows_to_items(presets.items_to_rows(items)) == items
    # A full table still gets a blank row to add another prompt
    assert presets.items_to_rows([PromptItem(prompt="a")] * 5)[-1] == ["", ""]


def test_search_preset_sends_all_prompts_in_one_call(monkeypatch):
    calls = []
    monkeypatch.setattr(controller_module, "search_objects", lambda s: calls.append(s) or [])
    ctrl = controller_module.AppController()
    ctrl.current_image = Image.new("RGB", (10, 10))
    items = [PromptItem(prompt="berry"), PromptItem(prompt="stem", class_name="stems")]

    ctrl.search_preset(items, [1, 2, 3, 4])

    assert len(calls) == 1
    assert calls[0].prompts == items
    assert calls[0].crop_box == [1, 2, 3, 4]
    assert ctrl.project.prompt_history == ["berry", "stem"]
    assert ctrl.project.class_name_history == ["stems"]
