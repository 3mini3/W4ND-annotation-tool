"""Labels screen: fix the class names of the masks, with as few actions as possible.

- Masks are colored by label, so a wrong one stands out; the label buttons use the same colors.
- Click a mask (or its number) to select it, Ctrl+click to add or remove it, or step with the arrow keys.
- A label button or number key 1-9 relabels the selection; with one mask selected it then moves on
  to the next one, so a review is: arrow key past correct masks, number key on wrong ones.
- Right click paints the last used label onto a mask, one click per mask.
- Clicking a class in the summary selects all of its masks (to merge it into another label).
- A mask split into pieces becomes one instance again: Shift+click the pieces into the selected
  one, or select them and press M. The lowest number keeps its label; the rest go to Deleted.
  The merge history lists them and can undo the newest one.
- Ctrl+Z undoes the last operation, whatever it was (see history.py).
- Delete (key or button) moves the selected masks to Deleted; the list is on the editor page.

Every update returns the values listed in `view`.
"""
import gradio as gr

from .controller import controller
from .editor import esc, hover_data, image_counter, mask_label
from .view_helpers import draw_masks, load_font, object_color, stack_masks

# Labels reachable with the number keys 1-9
KEYED_LABELS = 9
# Number of updates returned by `view` (keep in sync with app.py)
VIEW_LEN = 8

# The label used last: right click paints it
_last_label = None


def label_color(name, labels):
    """Each label keeps one color, shared by its masks and its button."""
    return object_color(labels.index(name) + 1) if name in labels else (128, 128, 128)


def css_color(rgb) -> str:
    return "rgb({}, {}, {})".format(*rgb)


def draw(objects, selected, labels, label_boxes, owner):
    image = controller.current_image
    w = image.size[0]
    return draw_masks(
        image,
        [o.binary_mask for o in objects],
        [label_color(o.class_name, labels) for o in objects],
        [0.7 if o.object_id in selected else 0.4 for o in objects],
        [f"{o.display_id.removeprefix(chr(35))} {o.class_name}" for o in objects],
        [(255, 235, 59) if o.object_id in selected else (255, 255, 255) for o in objects],
        load_font(max(14, w // 100)),
        label_boxes=label_boxes,
        owner=owner,
    )


def palette_html(objects, selected, labels) -> str:
    """Label buttons, numbered for the keys; the label every selected mask has is marked."""
    if not labels:
        return '<div class="label-palette empty">No labels yet</div>'
    current = {o.class_name for o in objects if o.object_id in selected}
    chips = []
    for i, name in enumerate(labels):
        key = f'<kbd>{i + 1}</kbd>' if i < KEYED_LABELS else ''
        cls = "lp-chip current" if current == {name} else "lp-chip"
        chips.append(
            f'<button class="{cls}" data-index="{i}" title="Set the selected masks to {esc(name)}">'
            f'<span class="lp-dot" style="background:{css_color(label_color(name, labels))}"></span>'
            f'{key}{esc(name)}</button>')
    paint = (f'Right click paints <b>{esc(_last_label)}</b>' if _last_label in labels
             else 'Right click paints the last used label')
    return f'<div class="label-palette">{"".join(chips)}</div><div class="lp-hint">{paint}</div>'


def classes_html(objects, labels) -> str:
    """Masks per label on this image; clicking a row selects all of them."""
    if not objects:
        return '<div class="label-classes empty">No masks on this image</div>'
    counts = {}
    for o in objects:
        counts[o.class_name] = counts.get(o.class_name, 0) + 1
    rows = "".join(
        f'<tr data-index="{labels.index(name) if name in labels else -1}" title="Select all {esc(name)}">'
        f'<td><span class="lp-dot" style="background:{css_color(label_color(name, labels))}"></span>'
        f'{esc(name)}</td><td>{count}</td></tr>'
        for name, count in sorted(counts.items())
    )
    return f'<table class="label-classes"><tr><th>Label</th><th>Masks</th></tr>{rows}</table>'


def merge_history_html(objects) -> str:
    """Merges on this image, oldest first; hovering a row highlights the merged mask."""
    records = controller.store.merges
    if not records:
        return '<div class="click-history empty">No merges yet</div>'
    index = {o.object_id: i for i, o in enumerate(objects)}
    names = {o.object_id: o.class_name for o in objects}
    rows = []
    for step, r in enumerate(records, start=1):
        kept, *others = r["numbers"]
        last = step == len(records)
        rows.append(
            f'<div class="ch-row mh-row" data-owner="{index.get(r["target"], -1) + 1}">'
            f'<span class="ch-step">{step}</span>'
            f'<span class="ch-mask">#{kept} ← {", ".join(f"#{n}" for n in others)} '
            f'{esc(names.get(r["target"], ""))}</span>'
            + ('<span class="ch-actions"><button data-action="undo" title="Undo this merge">↶</button></span>'
               if last else '') +
            '</div>')
    return f'<div class="click-history">{"".join(rows)}</div>'


def view(selected_ids=None, focus=None):
    """Updates for [image, hover data, label buttons, classes, mask list, image counter, label name choices,
    merge history].

    `focus`: a mask ID the page zooms to.
    """
    objects = controller.sorted_objects()
    labels = controller.known_labels()
    wanted = set(selected_ids or [])
    selected = [o.object_id for o in objects if o.object_id in wanted]
    if controller.current_image is None:
        image, hover = None, hover_data([], set())
    else:
        label_boxes = []
        # One stacking for the drawing and the hover map; selected masks on top
        owner = stack_masks([o.binary_mask for o in objects], controller.current_image.size[::-1],
                            {i for i, o in enumerate(objects) if o.object_id in selected})
        image = draw(objects, set(selected), labels, label_boxes, owner)
        hover = hover_data(objects, set(selected), label_boxes, focus, owner)
    return (
        image,
        hover,
        palette_html(objects, set(selected), labels),
        classes_html(objects, labels),
        gr.update(choices=[(mask_label(o), o.object_id) for o in objects], value=selected),
        image_counter(markdown=True),
        gr.update(choices=labels, value=None),
        merge_history_html(objects),
    )


def no_change():
    return tuple(gr.skip() for _ in range(VIEW_LEN))


def on_open(selected_ids):
    return view(selected_ids)


def on_select(data, selected_ids):
    """Selection from the page script, sent as "index,mode,timestamp" (1-based index into the sorted masks).

    "only": just that mask. "toggle": add or remove it. "none": nothing.
    "next" / "prev" (arrow keys): the mask after / before the one selected, or #1 / the last
    when not exactly one is selected, zoomed to.
    """
    if not data: return no_change()
    index, mode = data.split(",")[:2]
    objects = controller.sorted_objects()
    ids = [o.object_id for o in objects]
    if mode == "none": return view([])
    if mode in ("next", "prev"):
        if not ids: return no_change()
        current = [s for s in (selected_ids or []) if s in ids]
        step = 1 if mode == "next" else -1
        if len(current) == 1:
            target = ids[(ids.index(current[0]) + step) % len(ids)]
        else:
            target = ids[0] if step == 1 else ids[-1]
        return view([target], focus=target)
    index = int(index) - 1
    if not 0 <= index < len(ids): return view(selected_ids)
    obj_id = ids[index]
    if mode == "toggle":
        selected = list(selected_ids or [])
        selected = [s for s in selected if s != obj_id] if obj_id in selected else selected + [obj_id]
        return view(selected)
    return view([obj_id])


def set_label(name, selected_ids):
    """Give the selected masks this label. With one mask selected, move on to the next one."""
    global _last_label
    name = (name or "").strip()
    if not name: raise gr.Error("Pick or type a label.")
    ids = [o.object_id for o in controller.sorted_objects()]
    selected = [s for s in (selected_ids or []) if s in ids]
    if not selected: raise gr.Error("Select the masks to relabel.")
    _last_label = name
    with controller.step(f"Label {len(selected)} mask(s): {name}", selected, save=True):
        controller.relabel(selected, name)
    if len(selected) == 1:
        # Stay on the last mask rather than wrapping around
        target = ids[min(ids.index(selected[0]) + 1, len(ids) - 1)]
        return view([target], focus=target)
    return view(selected)


def on_label_key(data, selected_ids):
    """A label button or number key, sent by the page script as "index,timestamp"."""
    if not data: return no_change()
    index = int(data.split(",")[0])
    labels = controller.known_labels()
    if not 0 <= index < len(labels): return no_change()
    return set_label(labels[index], selected_ids)


def on_paint(data, selected_ids):
    """Right click on a mask, sent as "index,timestamp": give it the last used label."""
    if not data: return no_change()
    if not _last_label: raise gr.Error("Use a label button or number key first; right click repeats it.")
    index = int(data.split(",")[0]) - 1
    objects = controller.sorted_objects()
    if not 0 <= index < len(objects): return no_change()
    with controller.step(f"Label 1 mask(s): {_last_label}", selected_ids or [], save=True):
        controller.relabel([objects[index].object_id], _last_label)
    return view(selected_ids)


def merge(obj_ids):
    """Merge masks into one instance (see controller.merge_objects) and select it."""
    numbers = [o.number for o in controller.sorted_objects() if o.object_id in set(obj_ids)]
    with controller.step(f"Merge {len(numbers)} masks", obj_ids, save=True):
        target = controller.merge_objects(obj_ids)
    if target is None: raise gr.Error("Select two or more masks to merge.")
    kept = min(numbers)
    gr.Info(f"Merged {', '.join(f'#{n}' for n in sorted(numbers) if n != kept)} into #{kept}.")
    return view([target])


def on_merge(selected_ids):
    """M key or the Merge button: merge the selected masks."""
    return merge(selected_ids or [])


def on_merge_click(data, selected_ids):
    """Shift+click on a mask, sent as "index,timestamp": merge it into the selection.
    With nothing selected it just selects the mask, so click, Shift+click, Shift+click... works."""
    if not data: return no_change()
    index = int(data.split(",")[0]) - 1
    objects = controller.sorted_objects()
    if not 0 <= index < len(objects): return no_change()
    obj_id = objects[index].object_id
    ids = {o.object_id for o in objects}
    selected = [s for s in (selected_ids or []) if s in ids]
    if not selected or selected == [obj_id]: return view([obj_id])
    return merge([*selected, obj_id])


def on_undo(selected_ids):
    """Ctrl+Z or the Undo button: the newest operation that changed masks, on this page or in the
    editor. Selections made in the editor are skipped, they can't be seen here."""
    step = controller.undo(changes_only=True)
    if step is None:
        gr.Info("Nothing to undo.")
        return view(selected_ids)
    gr.Info(f"Undid: {step.label}")
    return view(step.selected if step.selected is not None else list(controller.store.objects))


def on_undo_merge(selected_ids):
    """The merge history's undo button: take the newest merge back, keeping what was done since."""
    try:
        with controller.step("Undo merge", selected_ids or [], save=True):
            record = controller.undo_merge()
    except ValueError as e:
        raise gr.Error(str(e))
    if record is None:
        gr.Info("No merge to undo.")
        return view(selected_ids)
    kept, *others = record["numbers"]
    gr.Info(f"Undid the merge of {', '.join(f'#{n}' for n in others)} into #{kept}.")
    return view([record["target"], *record["others"]])


def on_delete(selected_ids, confirmed="yes"):
    """Delete key or button (after the popup): move the selected masks to Deleted."""
    if confirmed != "yes": return no_change()
    ids = {o.object_id for o in controller.sorted_objects()}
    selected = [s for s in (selected_ids or []) if s in ids]
    if not selected: raise gr.Error("Select the masks to delete.")
    with controller.step(f"Delete {len(selected)} mask(s)", selected, save=True):
        controller.delete_objects(selected)
    gr.Info(f"Deleted {len(selected)} mask(s). They are in the Deleted list on the Editor page, "
            f"where they can be restored.")
    return view([])


def on_select_class(data):
    """A row of the class summary, sent as "label index,timestamp": select all masks with that label."""
    if not data: return no_change()
    index = int(data.split(",")[0])
    labels = controller.known_labels()
    if not 0 <= index < len(labels): return no_change()
    return view([o.object_id for o in controller.sorted_objects() if o.class_name == labels[index]])


def on_refine_masks(selected_ids, progress=gr.Progress()):
    """Refine Masks (see controller.refine_masks); best once the labels are sorted out."""
    if not controller.store.objects: raise gr.Error("No masks on this image.")
    with controller.step("Refine Masks", selected_ids or [], save=True):
        stats = controller.refine_masks(progress)
    gr.Info(f"Refined {stats['masks']} mask(s): {stats['sam']} with a center point, "
            f"{stats['filled_px']:,} px of holes filled.")
    return view(selected_ids)


def on_navigate(step):
    """Previous / next image, keeping what was done on this one."""
    controller.auto_save()
    image = controller.next_image() if step > 0 else controller.prev_image()
    if image is None: gr.Info("No more images that way.")
    return view([])
