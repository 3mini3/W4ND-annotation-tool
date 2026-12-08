"""Labels screen: fixing class names with the label buttons, number keys and right click."""
import os
import re
import sys

import gradio as gr
import numpy as np
import pytest
from PIL import Image

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.sam3_annotation_tool import labeler
from src.sam3_annotation_tool.controller import controller
from src.sam3_annotation_tool.schemas import ObjectState

SIZE = (200, 200)


def square(x1, y1, x2, y2, class_name="berry"):
    mask = np.zeros(SIZE, dtype=bool)
    mask[y1:y2, x1:x2] = True
    return ObjectState(score=0.9, class_name=class_name, anchor_box=[x1, y1, x2, y2],
                       binary_mask=mask, initial_mask=mask)


@pytest.fixture(autouse=True)
def project(tmp_path):
    paths = []
    for name in ("a.png", "b.png"):
        Image.new("RGB", SIZE).save(tmp_path / name)
        paths.append(str(tmp_path / name))
    controller.reset_project()
    controller.load_playlist(paths)
    results = [square(10, 10, 50, 50), square(100, 100, 140, 140), square(0, 0, 200, 200, "all")]
    controller.add_candidates_to_store(results, range(len(results)))
    labeler._last_label = None
    yield
    controller.reset_project()


def ids(*numbers):
    by_number = {o.number: o.object_id for o in controller.sorted_objects()}
    return [by_number[n] for n in numbers]


def labels_of():
    return [o.class_name for o in controller.sorted_objects()]


def selected(out):
    return out[4]["value"]


def focus_box(out):
    found = re.search(r'data-focus="([^"]*)"', out[1]).group(1)
    return [float(v) for v in found.split(",")[:4]] if found else None


def test_view_lengths_match_the_app():
    assert len(labeler.view([])) == labeler.VIEW_LEN
    assert len(labeler.no_change()) == labeler.VIEW_LEN


def test_label_buttons_are_numbered_and_colored():
    out = labeler.view([])
    assert "<kbd>1</kbd>all" in out[2] and "<kbd>2</kbd>berry" in out[2]
    assert "lp-dot" in out[2]
    assert 'data-index="1"' in out[3]  # class row for "berry"
    assert out[6]["choices"] == ["all", "berry"]


def test_selecting_masks():
    assert selected(labeler.on_select("2,only,1", ids(1))) == ids(2)
    assert selected(labeler.on_select("2,toggle,1", ids(1))) == ids(1, 2)
    assert selected(labeler.on_select("1,toggle,1", ids(1, 2))) == ids(2)
    assert selected(labeler.on_select("0,none,1", ids(1))) == []
    # Arrow keys step and zoom
    out = labeler.on_select("0,next,1", [])
    assert selected(out) == ids(1) and focus_box(out) == [10, 10, 50, 50]
    assert selected(labeler.on_select("0,prev,1", ids(1))) == ids(3)


def test_number_key_relabels_and_moves_on():
    out = labeler.on_label_key("1,1", ids(1))  # key 2 = "berry"
    out = labeler.on_label_key("0,1", ids(2))  # key 1 = "all"
    assert labels_of() == ["berry", "all", "all"]
    assert selected(out) == ids(3) and focus_box(out) is not None
    # The last mask stays selected instead of wrapping
    assert selected(labeler.on_label_key("1,1", ids(3))) == ids(3)
    assert labels_of() == ["berry", "all", "berry"]


def test_several_selected_are_relabeled_together():
    out = labeler.set_label("stem", ids(1, 2))
    assert labels_of() == ["stem", "stem", "all"]
    assert selected(out) == ids(1, 2)
    assert 'lp-chip current" data-index="2"' in out[2]  # all, berry, stem


def test_labels_keep_their_numbers():
    labeler.set_label("all", ids(1, 2))
    # "berry" has no masks left but keeps key 2, so the keys don't shift mid-review
    assert controller.known_labels() == ["all", "berry"]


def test_right_click_paints_the_last_label():
    with pytest.raises(gr.Error):
        labeler.on_paint("1,1", [])
    labeler.set_label("stem", ids(1))
    out = labeler.on_paint("3,1", ids(2))
    assert labels_of() == ["stem", "berry", "stem"]
    assert selected(out) == ids(2)
    assert "paints <b>stem</b>" in out[2]


def test_class_row_selects_all_of_that_class():
    assert selected(labeler.on_select_class("1,1")) == ids(1, 2)


def test_needs_a_selection_and_a_name():
    with pytest.raises(gr.Error):
        labeler.set_label("stem", [])
    with pytest.raises(gr.Error):
        labeler.set_label("  ", ids(1))
    # A number key past the last label does nothing
    assert all(u == gr.skip() for u in labeler.on_label_key("8,1", ids(1)))


def test_relabel_is_saved_with_the_project(tmp_path):
    labeler.set_label("stem", ids(1))
    path = str(tmp_path / "project.json")
    controller.save_project(path)
    controller.reset_project()
    controller.load_project(path)
    assert "stem" in [o.class_name for o in controller.sorted_objects()]


def test_moving_between_images():
    labeler.set_label("stem", ids(1))
    out = labeler.on_navigate(1)
    assert controller.project.current_index == 1 and selected(out) == []
    assert "No masks" in out[3]
    labeler.on_navigate(-1)
    assert labels_of()[0] == "stem"


def test_merge_selected_masks_into_one_instance():
    controller.store.objects[ids(2)[0]].score = 0.95
    out = labeler.on_merge(ids(2, 1))
    # The lowest number keeps its label and takes all the pixels; the other goes to Deleted
    kept = controller.store.objects[ids(1)[0]]
    assert [o.number for o in controller.sorted_objects()] == [1, 3]
    assert [o.number for o in controller.sorted_objects(deleted=True)] == [2]
    assert kept.binary_mask.sum() == 2 * 40 * 40 and kept.score == 0.95
    assert kept.anchor_box == [10, 10, 140, 140]
    assert selected(out) == ids(1)
    with pytest.raises(gr.Error):
        labeler.on_merge(ids(1))


def test_shift_click_merges_into_the_selection():
    # Nothing selected: Shift+click just selects
    assert selected(labeler.on_merge_click("2,1", [])) == ids(2)
    out = labeler.on_merge_click("1,1", ids(2))
    assert selected(out) == ids(1)
    assert len(controller.sorted_objects()) == 2


def test_merged_mask_exports_as_one_instance(tmp_path):
    labeler.on_merge(ids(1, 2))
    controller.export_data(str(tmp_path / "out"))
    label_files = list((tmp_path / "out").rglob("labels/**/*.txt"))
    lines = [l for f in label_files for l in f.read_text().splitlines() if l]
    assert len(lines) == 2  # merged #1 and #3, not three lines


def test_join_contours_walks_every_region():
    import cv2
    from src.sam3_annotation_tool.utils import join_contours
    mask = np.zeros(SIZE, dtype=np.uint8)
    mask[10:50, 10:50] = 1
    mask[100:140, 100:140] = 1
    mask[10:30, 150:190] = 1
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygon = join_contours(contours)
    # Every corner of every region is on the joined polygon, and filling it covers them all
    for c in contours:
        for p in c.reshape(-1, 2):
            assert (polygon == p).all(axis=1).any()
    filled = np.zeros_like(mask)
    cv2.fillPoly(filled, [polygon.astype(np.int32)], 1)
    assert (filled[mask == 1] == 1).mean() > 0.95
    # One region stays as it is
    assert len(join_contours(contours[:1])) == len(contours[0])


def test_merge_history_and_undo():
    controller.store.clicks.append(__import__("src.sam3_annotation_tool.schemas", fromlist=["ClickRecord"])
                                   .ClickRecord(obj_id=ids(2)[0], point=[120, 120], label=1))
    before = controller.store.objects[ids(1)[0]].binary_mask.copy()
    out = labeler.on_merge(ids(1, 2))
    assert "#1 ← #2" in out[7] and 'data-action="undo"' in out[7]
    assert not controller.store.clicks
    out = labeler.on_undo_merge([])
    # #1 has its old shape, #2 is back with its click, the history is empty
    assert [o.number for o in controller.sorted_objects()] == [1, 2, 3]
    assert (controller.store.objects[ids(1)[0]].binary_mask == before).all()
    assert len(controller.store.clicks) == 1
    assert "No merges yet" in out[7] and selected(out) == ids(1, 2)
    # Nothing left: undo does nothing
    assert [o.number for o in controller.sorted_objects()] == [1, 2, 3]
    labeler.on_undo_merge([])


def test_undo_merge_needs_the_kept_mask():
    labeler.on_merge(ids(1, 2))
    controller.delete_objects(ids(1))
    with pytest.raises(gr.Error):
        labeler.on_undo_merge([])


def test_delete_from_the_labels_page():
    assert labeler.on_delete(ids(1), "no") == labeler.no_change()
    out = labeler.on_delete(ids(1, 3))
    assert [o.number for o in controller.sorted_objects()] == [2]
    assert [o.number for o in controller.sorted_objects(deleted=True)] == [1, 3]
    assert selected(out) == []
    with pytest.raises(gr.Error):
        labeler.on_delete([])
