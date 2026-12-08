"""Point prompts, all-objects editing and export labels. These don't load the SAM3 models."""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from PIL import Image

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.sam3_annotation_tool import controller as controller_module
from src.sam3_annotation_tool.controller import AppController
from src.sam3_annotation_tool.inference import _results_to_objects, group_points
from src.sam3_annotation_tool.schemas import ObjectState, PointClick
from src.sam3_annotation_tool.view_helpers import (
    draw_all_objects, draw_candidates, on_input_image_select, stack_masks, undo_last_click
)


def make_object(object_id, class_name, box, size=(100, 100)):
    mask = np.zeros(size, dtype=bool)
    x1, y1, x2, y2 = box
    mask[y1:y2, x1:x2] = True
    return ObjectState(object_id=object_id, score=1.0, class_name=class_name, anchor_box=box,
                       binary_mask=mask, initial_mask=mask)


@pytest.fixture
def ctrl(tmp_path):
    path = tmp_path / "img.png"
    Image.new("RGB", (100, 100)).save(path)
    ctrl = AppController()
    ctrl.load_playlist([str(path)])
    for obj in [
        make_object("big", "Top leaves", [0, 0, 60, 60]),
        make_object("small", "top leaves", [10, 10, 20, 20]),
        make_object("far", 'berry: "red"', [80, 80, 90, 90]),
    ]:
        ctrl.store.objects[obj.object_id] = obj
    return ctrl


# --- Points ---

def test_each_include_point_is_one_object_and_excludes_join_the_nearest():
    a, b = PointClick(x=0, y=0), PointClick(x=100, y=0)
    near_b = PointClick(x=90, y=0, label=0)
    assert group_points([a, near_b, b]) == [[a], [b, near_b]]
    assert group_points([near_b]) == []


def test_point_click_needs_one_click_and_undo_removes_it():
    img = Image.new("RGB", (100, 100))
    evt = SimpleNamespace(index=[30, 40])
    out = on_input_image_select(evt, None, [], [], "Include Point", img, None, [], " stems ")
    assert out[1] is None  # no pending corner
    assert out[-1] == [[30, 40, 1, "stems"]]
    assert np.any(np.array(out[0])[40, 30] != 0)

    out = on_input_image_select(evt, None, [], [], "Exclude Point", img, None, out[-1], "")
    assert out[-1][1] == [30, 40, 0, ""]

    out = undo_last_click(None, [[1, 2, 3, 4]], [1], img, None, out[-1], "Include Point")
    assert len(out[-1]) == 1 and out[2] == [[1, 2, 3, 4]]


def test_boxes_still_need_two_clicks_and_keep_points():
    img = Image.new("RGB", (100, 100))
    points = [[1, 1, 1, ""]]
    out = on_input_image_select(SimpleNamespace(index=[10, 10]), None, [], [], "Include Area", img, None, points, "")
    assert out[1] == (10, 10) and out[-1] == points
    out = on_input_image_select(SimpleNamespace(index=[5, 30]), out[1], [], [], "Include Area", img, None, points, "")
    assert out[2] == [[5, 10, 10, 30]] and out[-1] == points
    out = undo_last_click(None, out[2], out[3], img, None, points, "Include Area")
    assert out[2] == [] and out[-1] == points


# --- All objects ---

@pytest.mark.parametrize("point, expected", [
    ([50, 50], "big"),
    ([15, 15], "small"),   # covered by both, smallest wins
    ([75, 85], "far"),     # outside all masks, closest wins
])
def test_find_nearest_object(ctrl, point, expected):
    assert ctrl.find_nearest_object(point) == expected


def test_find_nearest_without_masks(ctrl):
    ctrl.store.objects.clear()
    assert ctrl.find_nearest_object([1, 1]) is None


def test_undo_follows_click_order_across_objects(ctrl, monkeypatch):
    monkeypatch.setattr(controller_module, "refine_object", lambda img, obj: np.ones((100, 100), dtype=bool))
    ctrl.refine_object("big", [1, 1], 1)
    ctrl.refine_object("far", [85, 85], 0)

    ctrl.undo_last_refinement()
    assert ctrl.store.objects["far"].input_points == []
    assert len(ctrl.store.objects["big"].input_points) == 1

    ctrl.undo_last_refinement()
    assert ctrl.store.objects["big"].input_points == []
    assert np.array_equal(ctrl.store.objects["big"].binary_mask, ctrl.store.objects["big"].initial_mask)
    assert ctrl.undo_last_refinement() is None


def test_undo_skips_deleted_objects(ctrl, monkeypatch):
    monkeypatch.setattr(controller_module, "refine_object", lambda img, obj: obj.binary_mask)
    ctrl.refine_object("big", [1, 1], 1)
    ctrl.refine_object("far", [85, 85], 1)
    ctrl.remove_object("far")
    ctrl.undo_last_refinement()
    assert ctrl.store.objects["big"].input_points == []


def test_touching_objects_are_colored_differently():
    size = (400, 400)
    # Side by side: neighbors never share a color (five-color map coloring)
    objs = [make_object("a", "x", [20, 20, 150, 150], size), make_object("b", "x", [150, 20, 350, 150], size)]
    objs[0].number, objs[1].number = 1, 2
    out = np.array(draw_all_objects(Image.new("RGB", size), objs))
    # corners of the masks, away from the labels
    assert out[25, 25].any() and out[25, 345].any()
    assert tuple(out[25, 25]) != tuple(out[25, 345])
    assert not out[390, 5].any()  # background untouched


def test_model_masks_become_boolean():
    # SAM3 returns int64 masks, which numpy would treat as indices
    masks = torch.zeros((1, 100, 100), dtype=torch.int64)
    masks[0, 10:20, 10:20] = 1
    results = {"masks": masks, "scores": torch.tensor([0.9])}
    for crop in (None, [0, 0, 100, 100]):
        objs = _results_to_objects(results, "berry", crop, (100, 100), (0, 0))
        assert objs[0].binary_mask.dtype == bool
        draw_all_objects(Image.new("RGB", (100, 100)), objs)


def test_big_mask_does_not_hide_smaller_ones():
    small = make_object("s", "berry", [10, 10, 30, 30])
    group = make_object("g", "berry", [0, 0, 100, 100])
    masks = [small.binary_mask, group.binary_mask]  # group comes last, as in the model output
    owner = stack_masks(masks, (100, 100))
    assert owner[20, 20] == 0 and owner[80, 80] == 1
    # unless it is the one selected
    assert stack_masks(masks, (100, 100), on_top={1})[20, 20] == 1


def test_every_candidate_keeps_its_number():
    size = (400, 400)
    objs = [make_object("a", "x", [20, 20, 120, 120], size),
            make_object("b", "x", [220, 220, 320, 320], size),
            make_object("all", "x", [0, 0, 400, 400], size)]
    out = np.array(draw_candidates(Image.new("RGB", size), objs))
    # white digits on black boxes, inside each small mask
    for y, x in ((70, 70), (270, 270)):
        assert (out[y-20:y+20, x-20:x+20] == 255).all(axis=2).any()


# --- Export labels ---

def merge_leaves(ctrl):
    rows = ctrl.get_label_rows()
    assert [r[0] for r in rows] == ["Top leaves", 'berry: "red"', "top leaves"]
    for row in rows:
        if row[0].lower() == "top leaves":
            row[2] = " stems "
    ctrl.set_label_rows(rows)


def test_several_classes_export_as_one_label(ctrl, tmp_path):
    merge_leaves(ctrl)
    out = tmp_path / "out"
    ctrl.export_data(str(out))

    data = yaml.safe_load((out / "data.yaml").read_text(encoding="utf-8"))
    # names with quotes and colons stay readable
    assert data["names"] == {0: 'berry: "red"', 1: "stems"}
    ids = [line.split()[0] for line in (out / "labels/train/img.txt").read_text().splitlines()]
    assert sorted(ids) == ["0", "1", "1"]
    # annotations themselves keep their original class
    assert ctrl.store.objects["big"].class_name == "Top leaves"


def test_labels_are_saved_with_the_project(ctrl, tmp_path):
    merge_leaves(ctrl)
    project = str(tmp_path / "p.json")
    assert ctrl.save_project(project)[0]
    other = AppController()
    assert other.load_project(project)[0]
    assert other.project.label_map == {"Top leaves": "stems", "top leaves": "stems"}


def test_empty_label_restores_the_class_name(ctrl):
    merge_leaves(ctrl)
    ctrl.set_label_rows([["Top leaves", 1, ""]])
    assert ctrl.get_export_label("Top leaves") == "Top leaves"
    assert ctrl.get_export_label("top leaves") == "stems"


def test_nearest_object_matches_a_brute_force_search():
    """The box-pruned search picks what checking every pixel of every mask would."""
    from src.sam3_annotation_tool.schemas import ObjectState as OS
    rng = np.random.default_rng(1)
    h, w = 120, 160
    controller = AppController()
    for k in range(12):
        m = np.zeros((h, w), dtype=bool)
        y, x = rng.integers(0, h - 20), rng.integers(0, w - 20)
        m[y:y + rng.integers(3, 20), x:x + rng.integers(3, 20)] = True
        controller.store.objects[f"o{k}"] = OS(object_id=f"o{k}", score=1, class_name="c", anchor_box=[0, 0, 1, 1],
                                               binary_mask=m, initial_mask=m)

    def brute(point, among):
        best = None
        for obj_id in among:
            ys, xs = np.nonzero(controller.store.objects[obj_id].binary_mask)
            key = (int(((xs - point[0]) ** 2 + (ys - point[1]) ** 2).min()), len(xs), obj_id)
            best = min(best, key) if best else key
        return best[:2]

    ids = list(controller.store.objects)
    for _ in range(200):
        point = [int(rng.integers(0, w)), int(rng.integers(0, h))]
        among = list(rng.choice(ids, size=int(rng.integers(1, len(ids) + 1)), replace=False))
        found = controller.find_nearest_object(point, among)
        ys, xs = np.nonzero(controller.store.objects[found].binary_mask)
        assert (int(((xs - point[0]) ** 2 + (ys - point[1]) ** 2).min()), len(xs)) == brute(point, among)


# --- BBox export ---

def test_bbox_export_writes_one_box_per_object(ctrl, tmp_path):
    out = tmp_path / "out"
    _, msg = ctrl.export_data(str(out), formats=["bbox"])
    assert "bboxes (3 boxes)" in msg
    lines = sorted((out / "labels/train/img.txt").read_text().splitlines())
    names = yaml.safe_load((out / "data.yaml").read_text(encoding="utf-8"))["names"]
    by_class = {names[int(l.split()[0])]: [float(v) for v in l.split()[1:]] for l in lines}
    # "far" covers pixels 80..89 of a 100 px image: center 0.85, size 0.1
    assert by_class['berry: "red"'] == pytest.approx([0.85, 0.85, 0.1, 0.1])
    assert all(len(l.split()) == 5 for l in lines)


def test_mask_and_bbox_export_go_to_separate_datasets(ctrl, tmp_path):
    out = tmp_path / "out"
    ctrl.export_data(str(out), formats=["bbox", "mask"])
    for fmt, n_values in [("mask", None), ("bbox", 5)]:
        assert (out / fmt / "data.yaml").exists()
        assert (out / fmt / "images/train/img.png").exists()
        lines = (out / fmt / "labels/train/img.txt").read_text().splitlines()
        assert len(lines) == 3
        if n_values:
            assert all(len(l.split()) == n_values for l in lines)
        else:
            assert all(len(l.split()) > 5 for l in lines)


def test_export_needs_a_format(ctrl, tmp_path):
    assert "at least one" in ctrl.export_data(str(tmp_path / "out"), formats=[])[1]
