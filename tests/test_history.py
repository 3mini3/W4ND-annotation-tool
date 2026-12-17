"""Undo per operation (history.py), through the editor and labels handlers. No models."""
import gradio as gr
import numpy as np
import pytest

from tests.test_ui_callbacks import click, controller, controller_module, editor, ids, project  # noqa: F401
from src.sam3_annotation_tool import history, labeler, nanobanana


def masks():
    return {o.number: (o.class_name, o.binary_mask.copy()) for o in controller.sorted_objects()}


def same(a, b):
    return a.keys() == b.keys() and all(a[n][0] == b[n][0] and np.array_equal(a[n][1], b[n][1]) for n in a)


def labels():
    return [s.label for s in controller.steps()]


def test_packing_keeps_masks_and_sharing():
    mask = np.zeros((50, 70), dtype=bool)
    mask[3:20, 5:18] = True
    for m in (mask, np.zeros((4, 4), dtype=bool)):
        assert np.array_equal(history._unpack(history._pack(m)), m)
    state = history.unpack(history.pack(history.copy_state(controller.store)))
    obj = next(iter(state["objects"].values()))
    assert obj.binary_mask is obj.initial_mask  # one array, as before


def test_refine_masks_is_one_step():
    click(ids(1), 60, 30)
    before, clicks = masks(), list(controller.store.clicks)
    editor.on_refine_masks(ids(1, 2))
    assert len(controller.store.clicks) > len(clicks) and controller.store.refined
    out = editor.on_undo([])
    assert same(masks(), before) and controller.store.clicks == clicks and not controller.store.refined
    assert out[4]["value"] == ids(1, 2)  # the selection of that moment


def test_cutoff_select_and_delete_undo_one_by_one():
    controller.store.objects[ids(2)[0]].score = 0.2
    before = masks()
    chosen = editor.on_select_score(0.5, ids(1, 2, 3))[4]["value"]
    assert chosen == ids(2)
    editor.on_select_score(0.4, chosen)  # the same result again: no extra step
    editor.on_delete(chosen)
    assert labels() == ["Select low confs", "Delete 1 mask(s)"]
    assert editor.on_undo([])[4]["value"] == ids(2) and same(masks(), before)
    assert editor.on_undo(ids(2))[4]["value"] == ids(1, 2, 3)
    assert labels() == []


def test_history_row_goes_back_several_steps():
    before = masks()
    editor.on_delete(ids(1))
    editor.on_select_all([])
    editor.on_renumber(ids(2))
    hover_and_history = editor.render([])
    assert hover_and_history[2].count('data-action="undo"') == 3
    editor.on_history_action("undo,0,123", [])
    assert same(masks(), before) and labels() == []


def test_failed_or_empty_operations_leave_no_step(monkeypatch):
    before = masks()
    calls = []

    def fail_on_second(image, obj):
        calls.append(1)
        if len(calls) == 2: raise RuntimeError("out of memory")
        return np.zeros_like(obj.initial_mask)

    monkeypatch.setattr(controller_module, "refine_object", fail_on_second)
    with pytest.raises(RuntimeError):
        editor.on_refine_masks(ids(1))
    assert same(masks(), before) and controller.store.clicks == []  # the first mask was taken back too
    editor.on_remove_small(2, ids(1))  # nothing that small
    assert labels() == []


def test_labels_page_undo_skips_editor_selections():
    labeler.set_label("ripe", ids(1, 2))
    editor.on_select_all([])
    out = labeler.on_undo([])
    assert [o.class_name for o in controller.sorted_objects()] == ["berry", "berry", "all"]
    assert out[4]["value"] == ids(1, 2) and labels() == []


def test_old_steps_are_dropped():
    for i in range(history.MAX_STEPS + 5):
        labeler.set_label(f"class {i}", ids(1, 2))
    assert len(controller.steps()) == history.MAX_STEPS


# --- Re-cut with Nano Banana 3 ---

@pytest.fixture
def recut(monkeypatch):
    """Fake: shifts the mask 5 px right. `recut["fail_at"]`: raise on that call."""
    state = {"calls": 0, "fail_at": None}

    def fake(image, mask, class_name, others):
        state["calls"] += 1
        if state["calls"] == state["fail_at"]: raise RuntimeError("quota")
        return np.roll(mask, 5, axis=1)

    monkeypatch.setattr(nanobanana, "recut", fake)
    monkeypatch.setattr(nanobanana, "api_key", lambda: "k")
    return state


def test_recut_replaces_only_the_selected_masks_and_survives_refine_masks(recut):
    click(ids(1), 60, 30)
    before = masks()
    editor.on_recut(ids(1), "yes")
    assert recut["calls"] == 1
    after = masks()
    assert np.array_equal(after[1][1], np.roll(before[1][1], 5, axis=1)) and np.array_equal(after[2][1], before[2][1])
    assert controller.store.clicks == []
    editor.on_refine_masks(ids(1))
    assert np.array_equal(masks()[1][1], after[1][1])
    assert [c.obj_id for c in controller.store.clicks] == ids(2, 3)
    editor.on_undo([])
    editor.on_undo([])
    assert same(masks(), before) and len(controller.store.clicks) == 1


def test_recut_needs_the_popup_a_selection_and_a_key(recut, monkeypatch):
    assert editor.on_recut(ids(1), "no") == editor.no_change()
    with pytest.raises(gr.Error):
        editor.on_recut([], "yes")
    monkeypatch.setattr(nanobanana, "api_key", lambda: "")
    with pytest.raises(gr.Error, match="key"):
        editor.on_recut(ids(1), "yes")
    assert recut["calls"] == 0


def test_recut_keeps_paid_results_when_a_later_call_fails(recut):
    before = masks()
    recut["fail_at"] = 2
    editor.on_recut(ids(1, 2, 3), "yes")
    assert recut["calls"] == 2 and not np.array_equal(masks()[1][1], before[1][1])
    assert np.array_equal(masks()[2][1], before[2][1])


def test_recut_flag_is_saved(recut, tmp_path):
    editor.on_recut(ids(1), "yes")
    path = str(tmp_path / "p.json")
    assert controller.save_project(path)[0] and controller.load_project(path)[0]
    assert [o.recut for o in controller.sorted_objects()] == [True, False, False]


def test_split_replaces_the_selection_in_one_step(recut, monkeypatch):
    before = masks()
    def part(x1, x2):
        m = np.zeros((200, 200), dtype=bool)
        m[10:50, x1:x2] = True
        return m
    monkeypatch.setattr(nanobanana, "split", lambda image, mask, name: [part(10, 30), part(30, 50), before[2][1]])
    out = editor.on_split(ids(1), "yes")
    # Two new masks instead of #1; the third result is #2, which is there already
    assert [(o.number, o.class_name, o.recut) for o in controller.sorted_objects()] == [
        (2, "berry", False), (3, "all", False), (4, "berry", True), (5, "berry", True)]
    assert out[4]["value"] == ids(4, 5) and [o.number for o in controller.sorted_objects(deleted=True)] == [1]
    editor.on_undo([])
    assert same(masks(), before) and not controller.store.deleted
    with pytest.raises(gr.Error, match="one class"):
        editor.on_split(ids(1, 3), "yes")
    # Nothing found: no change, no step
    monkeypatch.setattr(nanobanana, "split", lambda *a: [])
    editor.on_split(ids(1), "yes")
    assert same(masks(), before) and labels() == []
