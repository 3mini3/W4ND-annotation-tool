"""Editor flow (inference results -> pick -> refine -> delete/restore -> renumber).

The SAM3 models are replaced by fakes, so this runs without a GPU or model download.
"""
import os
import sys
from types import SimpleNamespace

import gradio as gr
import numpy as np
import pytest
from PIL import Image

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.sam3_annotation_tool import controller as controller_module
from src.sam3_annotation_tool import editor
from src.sam3_annotation_tool.controller import controller
from src.sam3_annotation_tool.schemas import ObjectState

SIZE = (200, 200)


def square(x1, y1, x2, y2, class_name="berry"):
    mask = np.zeros(SIZE, dtype=bool)
    mask[y1:y2, x1:x2] = True
    return ObjectState(score=0.9, class_name=class_name, anchor_box=[x1, y1, x2, y2],
                       binary_mask=mask, initial_mask=mask)


def grow(image, obj):
    """Fake refiner: each include point adds a 10x10 block."""
    mask = obj.initial_mask.copy()
    for (x, y), label in zip(obj.input_points, obj.input_labels):
        mask[y-5:y+5, x-5:x+5] = bool(label)
    return mask


@pytest.fixture(autouse=True)
def project(tmp_path, monkeypatch):
    path = tmp_path / "img.png"
    Image.new("RGB", SIZE).save(path)
    controller.reset_project()
    controller.load_playlist([str(path)])
    monkeypatch.setattr(controller_module, "refine_object", grow)
    # Inference results, added as the app does after "Run Inference"
    results = [square(10, 10, 50, 50), square(100, 100, 140, 140), square(0, 0, 200, 200, "all")]
    controller.add_candidates_to_store(results, range(len(results)))
    yield
    controller.reset_project()


def ids(*numbers):
    by_number = {o.number: o.object_id for o in controller.sorted_objects()}
    return [by_number[n] for n in numbers]


def choices(update):
    return [label for label, _ in update["choices"]]


def click(selected, x, y, mode="Include (Green)"):
    return editor.on_click(SimpleNamespace(index=[x, y]), selected, mode)


def test_results_are_numbered_and_all_selected():
    image, hover, history, stats, masks, deleted, accordion, counter, *_ = editor.view(None)
    assert choices(masks) == ["#1 berry (0.90)", "#2 berry (0.90)", "#3 all (0.90)"]
    assert masks["value"] == ids(1, 2, 3)
    assert deleted["choices"] == [] and accordion["label"] == "Deleted (0)"
    assert counter == "Image 1/1 · `img.png`"
    assert Image.open(image).size == SIZE


def test_click_goes_to_the_nearest_selected_mask():
    # All selected: the point is inside #2 and #3, the smaller #2 wins
    click(ids(1, 2, 3), 120, 120)
    assert [len(o.input_points) for o in controller.sorted_objects()] == [0, 1, 0]
    # Only #1 selected: it gets the click even though #2 is under it
    click(ids(1), 120, 120)
    assert [len(o.input_points) for o in controller.sorted_objects()] == [1, 1, 0]
    assert controller.sorted_objects()[0].binary_mask[120, 120]


def test_click_needs_a_selection():
    with pytest.raises(gr.Error):
        click([], 20, 20)


def test_undo_and_revert():
    click(ids(1, 2, 3), 20, 20)
    click(ids(1, 2, 3), 120, 120)
    editor.on_undo(ids(1))  # undo is by click order, not selection
    assert [len(o.input_points) for o in controller.sorted_objects()] == [1, 0, 0]
    editor.on_revert(ids(1))
    assert controller.sorted_objects()[0].input_points == []


def test_delete_restore_and_renumber():
    _, _, _, _, masks, deleted, accordion, *_ = editor.on_delete(ids(2))
    assert choices(masks) == ["#1 berry (0.90)", "#3 all (0.90)"]  # numbers stay
    assert masks["value"] == ids(1, 3)  # remaining masks are selected again
    assert choices(deleted) == ["#2 berry (0.90)"] and accordion["label"] == "Deleted (1)"
    deleted_id = deleted["choices"][0][1]

    _, _, _, _, masks, deleted, *_ = editor.on_restore([deleted_id], ids(1))
    assert masks["value"] == ids(1, 2)  # restored masks join the selection
    assert deleted["choices"] == []

    editor.on_delete(ids(1))
    # New results keep counting after the deleted number
    controller.add_candidates_to_store([square(60, 60, 80, 80)], [0])
    assert [o.number for o in controller.sorted_objects()] == [2, 3, 4]

    _, _, _, _, masks, deleted, accordion, *_ = editor.on_renumber(ids(3))
    assert choices(masks) == ["#1 berry (0.90)", "#2 all (0.90)", "#3 berry (0.90)"]
    assert masks["value"] == ids(2)  # selection follows the masks
    assert deleted["choices"] == [] and accordion["label"] == "Deleted (0)"


def test_deleted_masks_are_not_exported_but_survive_save(tmp_path):
    editor.on_delete(ids(3))
    project = str(tmp_path / "p.json")
    assert controller.save_project(project)[0]
    out = tmp_path / "out"
    controller.export_data(str(out))
    assert len((out / "labels/train/img.txt").read_text().splitlines()) == 2

    controller.reset_project()
    assert controller.load_project(project)[0]
    assert [o.number for o in controller.sorted_objects()] == [1, 2]
    assert [o.number for o in controller.sorted_objects(deleted=True)] == [3]


def test_select_by_classes_adds_and_removes():
    classes = editor.view([])[8]
    assert classes["choices"] == [("all (1)", "all"), ("berry (2)", "berry")] and classes["value"] == []
    # #3 alone is all of "all", so that one shows ticked; ticking berry adds #1 and #2
    assert editor.view(ids(3))[8]["value"] == ["all"]
    out = editor.on_select_classes(["all", "berry"], ids(3))
    assert out[4]["value"] == ids(1, 2, 3) and out[8]["value"] == ["all", "berry"]
    # Unticking removes only berry's masks
    assert editor.on_select_classes(["all"], ids(1, 2, 3))[4]["value"] == ids(3)


def test_hover_map_matches_the_drawing():
    import base64, html, io, json, re
    hover = editor.render(ids(1, 2, 3))[1]
    url = re.search(r'data-map="data:image/png;base64,([^"]+)"', hover).group(1)
    labels = json.loads(html.unescape(re.search(r'data-labels="([^"]+)"', hover).group(1)))
    owner = np.array(Image.open(io.BytesIO(base64.b64decode(url))).convert("RGB")).astype(int)
    owner = owner[..., 0] + 256 * owner[..., 1]
    assert labels == ["#1 berry", "#2 berry", "#3 all"]
    # inside #2 the smaller mask is on top, outside both it's the big one, 0 = no mask
    assert labels[owner[120, 120] - 1] == "#2 berry"
    assert labels[owner[180, 180] - 1] == "#3 all"
    # unselected masks go under the selected ones
    hover = editor.render(ids(3))[1]
    url = re.search(r'data-map="data:image/png;base64,([^"]+)"', hover).group(1)
    owner = np.array(Image.open(io.BytesIO(base64.b64decode(url))).convert("RGB"))[..., 0]
    assert owner[120, 120] == 3


def test_selecting_sends_colors_instead_of_a_new_image():
    import html, json, re
    def drawing(hover):
        return json.loads(html.unescape(re.search(r'data-masks="([^"]+)"', hover).group(1)))
    photo, hover = editor.render(ids(1, 2, 3))[:2]
    assert not np.array(Image.open(photo)).any()  # the plain (black) photo, without masks
    everything = drawing(hover)
    assert [m[3] for m in everything] == [1, 1, 1]
    # Another selection: same file and mask colors, only the selection differs
    photo2, hover = editor.render(ids(2))[:2]
    assert photo2 == photo
    assert [m[:3] for m in drawing(hover)] == [m[:3] for m in everything]
    assert [m[3] for m in drawing(hover)] == [0, 1, 0]
    # The "small bits" preview has the masks in the image, so the page must not draw them again
    assert "data-masks" not in editor.render(ids(2), small_area=10)[1]


def test_opening_after_inference_selects_everything():
    # The tab-open event may come before or after the inference update, with the old selection
    editor.after_inference()
    assert editor.on_open(ids(1))[4]["value"] == ids(1, 2, 3)
    # A normal tab switch keeps the selection
    assert editor.on_open(ids(1))[4]["value"] == ids(1)
    assert editor.on_open([])[4]["value"] == ids(1, 2, 3)


def test_right_click_uses_the_other_mode():
    editor.on_right_click("120,120,1700000000", ids(2), "Include (Green)")
    editor.on_right_click("125,125,1700000001", ids(2), "Exclude (Red)")
    assert controller.sorted_objects()[1].input_labels == [0, 1]
    # nothing sent yet
    assert editor.on_right_click("", ids(2), "Include (Green)")[0] == gr.update()


def test_view_and_render_lengths_match_the_app():
    assert len(editor.view(None)) == editor.VIEW_LEN
    assert len(editor.render([])) == editor.RENDER_LEN
    assert len(editor.no_change()) == editor.VIEW_LEN


def test_history_records_target_and_selection():
    click(ids(1, 2, 3), 120, 120)
    click(ids(1), 20, 20, "Exclude (Red)")
    first, second = controller.store.clicks
    assert (first.obj_id, first.label, first.selected) == (ids(2)[0], 1, ids(1, 2, 3))
    assert (second.obj_id, second.label, second.selected) == (ids(1)[0], 0, ids(1))
    history = editor.render(ids(1))[2]
    assert history.count('class="ch-row') == 2
    assert "sel: all" in history and "sel: #1" in history


def test_only_points_of_the_current_selection_are_listed():
    click(ids(1, 2, 3), 120, 120)
    click(ids(1), 20, 20)
    assert [c.obj_id for _, c in controller.clicks_for_selection(ids(1, 2, 3))] == ids(2)
    assert [c.obj_id for _, c in controller.clicks_for_selection(ids(1))] == ids(1)
    assert controller.clicks_for_selection(ids(2)) == []
    # after deleting #3 the "all" clicks match the remaining selection
    controller.delete_objects(ids(3))
    assert [c.obj_id for _, c in controller.clicks_for_selection(ids(1, 2))] == ids(2)
    # and the rows not matching the selection are dimmed
    history = editor.render(ids(1))[2]
    assert history.count("ch-row include other") == 1


def test_history_actions_edit_clicks():
    click(ids(1, 2, 3), 120, 120)
    click(ids(2), 125, 125)
    obj2 = controller.sorted_objects()[1]
    editor.on_history_action("flip,0,1", ids(2))
    assert obj2.input_labels == [0, 1]
    editor.on_history_action("delete,1,2", ids(2))
    assert obj2.input_points == [[120, 120]] and obj2.input_labels == [0]
    # restoring the selection of a click
    masks = editor.on_history_action("select,0,3", ids(2))[4]
    assert masks["value"] == ids(1, 2, 3)
    # cancelled / empty values change nothing
    assert all(u == gr.skip() for u in editor.on_history_action("", ids(2)))


def test_cancelled_confirmations_change_nothing():
    assert editor.on_delete(ids(1), "no") == editor.no_change()
    assert editor.on_renumber(ids(1), "no") == editor.no_change()
    assert len(controller.store.objects) == 3


def test_history_survives_save_and_load(tmp_path):
    click(ids(1, 2, 3), 120, 120)
    click(ids(1), 20, 20, "Exclude (Red)")
    project = str(tmp_path / "p.json")
    assert controller.save_project(project)[0]
    controller.reset_project()
    assert controller.load_project(project)[0]
    assert [(c.label, len(c.selected)) for c in controller.store.clicks] == [(1, 3), (0, 1)]


def test_stats():
    stats = editor.render(ids(1))[3]
    # 2 berries, 1 "all"; the biggest mask ranks first
    assert "<td>berry</td><td>2</td>" in stats
    assert "<td>1</td><td>#3</td>" in stats  # the 200x200 "all" mask is the biggest


def test_clicking_a_mask_number_selects_it():
    import html, json, re
    hover = editor.render(ids(1, 2, 3))[1]
    badges = json.loads(html.unescape(re.search(r'data-badges="([^"]*)"', hover).group(1)))
    # one number box per mask, inside the image, pointing at mask 1..3
    assert sorted(b[4] for b in badges) == [1, 2, 3]
    assert all(0 <= b[0] < b[2] <= SIZE[0] and 0 <= b[1] < b[3] <= SIZE[1] for b in badges)

    assert editor.on_number_click("2,only,1", ids(1, 2, 3))[4]["value"] == ids(2)
    assert editor.on_number_click("3,toggle,2", ids(2))[4]["value"] == ids(2, 3)
    assert editor.on_number_click("2,toggle,3", ids(2, 3))[4]["value"] == ids(3)
    assert editor.on_number_click("", ids(2)) == editor.no_change()


def test_select_by_score():
    for number, score in zip((1, 2, 3), (0.3, 0.6, 0.9)):
        controller.store.objects[ids(number)[0]].score = score
    # At or below the threshold: the doubtful masks
    assert editor.on_select_score(0.6)[4]["value"] == ids(1, 2)
    assert editor.on_select_score(0.1)[4]["value"] == []
    assert editor.on_select_score(1)[4]["value"] == ids(1, 2, 3)


def test_select_duplicates_picks_the_lower_score():
    # #4 nearly matches #1 (IoU 0.81) with a higher score, #5 is a smaller copy of #2 (IoU 0.64)
    controller.add_candidates_to_store([square(10, 10, 46, 46), square(100, 100, 132, 132)], range(2))
    controller.store.objects[ids(4)[0]].score = 0.95
    controller.store.objects[ids(5)[0]].score = 0.5
    assert controller.find_duplicates(0.8) == [(ids(1)[0], ids(4)[0], pytest.approx(0.81))]
    assert editor.on_select_duplicates(0.6, [])[4]["value"] == ids(1, 5)
    # Nothing over the threshold: the selection stays
    assert editor.on_select_duplicates(0.99, ids(2))[4]["value"] == ids(2)


def focus_box(update):
    import re
    found = re.search(r'data-focus="([^"]*)"', update)
    return [float(v) for v in found.group(1).split(",")[:4]] if found.group(1) else None


def test_arrow_keys_step_through_masks_and_zoom():
    # Not exactly one selected: right starts at #1, left at the last
    out = editor.on_number_click("0,next,1", ids(1, 2))
    assert out[4]["value"] == ids(1)
    assert focus_box(out[1]) == [10, 10, 50, 50]
    assert editor.on_number_click("0,prev,1", [])[4]["value"] == ids(3)
    # One selected: step from it, wrapping around
    assert editor.on_number_click("0,next,1", ids(1))[4]["value"] == ids(2)
    assert editor.on_number_click("0,next,1", ids(3))[4]["value"] == ids(1)
    assert editor.on_number_click("0,prev,1", ids(1))[4]["value"] == ids(3)
    # Other updates don't zoom
    assert focus_box(editor.view(ids(1))[1]) is None


def test_fill_holes_closes_enclosed_holes():
    from src.sam3_annotation_tool.utils import fill_holes
    ring = np.zeros(SIZE, dtype=bool)
    ring[20:120, 20:120] = True
    ring[50:90, 50:90] = False          # enclosed hole
    out = fill_holes(ring)
    assert out[50:90, 50:90].all()
    assert not out[:15].any() and not out[:, :15].any()  # nothing added outside
    assert fill_holes(np.zeros(SIZE, dtype=bool)).sum() == 0


def test_refine_masks_adds_center_points_and_is_repeatable(tmp_path):
    assert not controller.store.refined
    assert 'data-refined="0"' in editor.view(None)[1]
    stats = controller.refine_masks()
    assert stats["masks"] == 3 and stats["sam"] == 3
    autos = [c for c in controller.store.clicks if c.auto]
    assert len(autos) == 3 and all(c.label == 1 for c in autos)
    # #1's point is at the middle of its square
    first = next(c for c in autos if c.obj_id == ids(1)[0])
    assert abs(first.point[0] - 30) <= 1 and abs(first.point[1] - 30) <= 1
    assert controller.store.refined
    out = editor.view(None)
    assert 'data-refined="1"' in out[1] and "auto" in out[2]
    # Again: the points are there already, no new clicks
    assert controller.refine_masks()["sam"] == 0
    assert len(controller.store.clicks) == 3
    # Saved with the project
    project = str(tmp_path / "p.json")
    assert controller.save_project(project)[0]
    controller.reset_project()
    assert controller.load_project(project)[0]
    assert controller.store.refined
    # Any change to a mask makes it due again
    click(ids(1), 30, 30)
    assert not controller.store.refined


def test_refine_masks_skips_sam_for_merged_masks():
    obj = controller.store.objects[ids(1)[0]]
    obj.binary_mask = obj.binary_mask | controller.store.objects[ids(2)[0]].binary_mask
    controller.refine_masks()
    assert not [c for c in controller.store.clicks if c.obj_id == obj.object_id]
    assert obj.binary_mask[100:140, 100:140].all()   # both regions kept


def test_five_coloring_gives_neighbors_different_colors():
    from src.sam3_annotation_tool.view_helpers import five_coloring, mask_neighbors
    # A 3x3 grid: the center touches all 8 others (needs 4 colors)
    masks = []
    for gy in range(3):
        for gx in range(3):
            m = np.zeros(SIZE, dtype=bool)
            m[gy * 60:gy * 60 + 59, gx * 60:gx * 60 + 59] = True  # 1 px apart, corners too
            masks.append(m)
    adj = mask_neighbors(masks, gap=3)
    assert adj[4] == {0, 1, 2, 3, 5, 6, 7, 8} and {1, 3} <= adj[0]
    colors = five_coloring(masks, gap=3)
    assert set(colors) <= set(range(5))
    assert all(colors[i] != colors[j] for i in range(9) for j in adj[i])


def test_prune_image_removes_it_from_the_project(tmp_path):
    paths = []
    for name in ("a.png", "b.png", "c.png"):
        paths.append(str(tmp_path / name))
        Image.new("RGB", SIZE).save(paths[-1])
    controller.load_playlist(paths)
    controller.next_image()                          # on b
    controller.add_candidates_to_store([square(10, 10, 50, 50)], range(1))
    assert controller.prune_current_image() is not None
    assert controller.project.playlist == [paths[0], paths[2]]
    assert controller.current_image_path == paths[2] and not controller.store.objects
    assert paths[1] not in controller.project.annotations
    assert os.path.exists(paths[1])                  # the file stays
    controller.prune_current_image()                 # last one: back to the previous
    assert controller.current_image_path == paths[0]
    assert controller.prune_current_image() is None and controller.project.playlist == []


# --- Remove small bits ---

def add_specks():
    """#1 gets two specks (2x2 and 3x3 px) beside its 40x40 square; #4 is only one 2x2 speck."""
    mask = controller.store.objects[ids(1)[0]].binary_mask
    mask[60:62, 60:62] = True
    mask[70:73, 10:13] = True
    speck = square(180, 10, 182, 12, "dust")
    controller.add_candidates_to_store([speck], [0])


def test_small_bits_preview_shows_a_sample_and_the_bits():
    add_specks()
    plain = np.array(Image.open(editor.render(ids(1, 2, 3, 4))[0]))
    preview, count = editor.draw_small_preview(controller.current_image, controller.sorted_objects(),
                                               set(ids(1, 2, 3, 4)), 10)
    assert count == 3  # the 2x2 and 3x3 specks of #1 and the speck that is all of #4
    image = np.array(editor.render(ids(1, 2, 3, 4), small_area=10)[0])
    assert image.shape == plain.shape and not np.array_equal(image, plain)
    # The sample square (yellow) sits in the bottom-left corner
    r, g, b = image[SIZE[0] - 10, 9].astype(int)
    assert r > 150 and g > 150 and b < 120


def test_remove_small_bits_keeps_big_regions_and_deletes_speck_masks():
    add_specks()
    first, speck = ids(1, 4)
    out = editor.on_remove_small(10, [first, speck, *ids(2, 3)])
    mask = controller.store.objects[first].binary_mask
    assert mask.sum() == 40 * 40 and mask[10:50, 10:50].all()
    assert speck in controller.store.deleted
    assert out[5]["choices"] and len(out[5]["choices"]) == 1  # Deleted list
    # The big masks are untouched
    assert controller.store.objects[ids(2)[0]].binary_mask.sum() == 40 * 40


def test_remove_small_bits_only_touches_selected_masks():
    add_specks()
    first = ids(1)[0]
    editor.on_remove_small(10, ids(2))
    assert controller.store.objects[first].binary_mask.sum() == 40 * 40 + 4 + 9
    with pytest.raises(gr.Error):
        editor.on_remove_small(10, [])


# --- Find Similar (SAM3 exemplars) ---

def test_find_similar_uses_selected_as_examples_and_adds_only_new(monkeypatch):
    seen = {}

    def fake_search(selector):
        seen["boxes"], seen["labels"] = selector.input_boxes, selector.input_labels
        seen["class"] = selector.class_name_override
        found = [square(12, 12, 50, 50), square(150, 10, 190, 50), square(150, 150, 190, 190)]
        for o in found:
            o.class_name = selector.class_name_override
        return found  # the first one is #1 again

    monkeypatch.setattr(controller_module, "search_objects", fake_search)
    controller.delete_objects(ids(3))  # "all" becomes a negative example
    out = editor.on_find_similar(ids(1, 2), True)
    # #1 and #2 are positives (their mask boxes), the deleted #3 is a negative
    assert seen["boxes"] == [[10, 10, 50, 50], [100, 100, 140, 140], [0, 0, 200, 200]]
    assert seen["labels"] == [1, 1, 0] and seen["class"] == "berry"
    new = [o for o in controller.sorted_objects() if o.number > 3]
    assert [o.anchor_box[:2] for o in new] == [[150, 10], [150, 150]]
    assert all(o.class_name == "berry" for o in new)
    assert out[4]["value"] == [o.object_id for o in new]  # the new masks are selected


def test_find_similar_without_negatives_and_without_selection(monkeypatch):
    seen = {}
    monkeypatch.setattr(controller_module, "search_objects",
                        lambda s: seen.setdefault("labels", s.input_labels) and [])
    controller.delete_objects(ids(3))
    editor.on_find_similar(ids(1), False)
    assert seen["labels"] == [1]
    with pytest.raises(gr.Error):
        editor.on_find_similar([], True)
