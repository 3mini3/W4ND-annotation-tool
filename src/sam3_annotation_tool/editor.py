"""Editor screen: pick masks from the inference results and refine them.

Clicks refine the nearest *selected* mask; select one mask to target it explicitly.
Every full refresh returns the updates listed in `view`, partial ones those in `render`.

The image component holds the plain photo. The masks, numbers and click points are drawn over it
by the page script (setupHover in app.py), from the data in `hover_data`: selecting masks
recolors them in the browser, without drawing and sending the whole image again.
"""
import base64
import html
import io
import json
import os
import time

import gradio as gr
import numpy as np
from gradio.processing_utils import save_pil_to_cache
from gradio.utils import get_upload_folder
from PIL import Image

from . import nanobanana
from .controller import controller
from PIL import ImageDraw

from .utils import small_regions
from .view_helpers import (draw_all_objects, label_font_size, load_font, object_palette, place_labels,
                           stack_masks)

# Longest side of the mask map sent to the browser, for drawing the masks and hover highlighting
HOVER_MAP_SIZE = 2048

# Number of updates returned by `render` and `view` (keep in sync with them and app.py)
RENDER_LEN = 4
VIEW_LEN = RENDER_LEN + 5


def mask_label(obj) -> str:
    if obj.parent_id is not None:
        prefix = "　" if obj.part_index else ""
        warning = " ⚠" if obj.review_flags else ""
        return f"{prefix}{obj.display_id} {obj.class_name}{warning}"
    return f"{obj.display_id} {obj.class_name} ({obj.score:.2f})"


def image_counter(markdown: bool = False) -> str:
    """'Image 3/10 · name.jpg'. markdown: the name goes in a code span, so _ and * show as they are."""
    if not controller.project.playlist: return "Image 0/0"
    text = f"Image {controller.project.current_index + 1}/{len(controller.project.playlist)}"
    if controller.current_image_path:
        name = os.path.basename(controller.current_image_path)
        text += f" · `{name}`" if markdown else f" · {name}"
    return text


def esc(text) -> str:
    return html.escape(str(text), quote=True)


def mask_box(obj):
    """[x0, y0, x1, y1] around the mask, or None if it's empty."""
    ys, xs = np.nonzero(obj.binary_mask)
    if len(xs) == 0: return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


_photo = None  # (image, file) of the last call to photo_file


def photo_file(image) -> str:
    """The photo as a JPEG in Gradio's cache. The same image gives the same file, so the browser
    doesn't load it again."""
    global _photo
    if _photo is None or _photo[0] is not image or not os.path.exists(_photo[1]):
        _photo = (image, save_pil_to_cache(image.convert("RGB"), get_upload_folder(), format="jpeg"))
    return _photo[1]


def drawing_attrs(image, objects, selected, points) -> str:
    """What the page script needs to draw the masks over the photo: the color and selection of each
    mask, the click points, and the image width and font size that the positions refer to."""
    w = image.size[0]
    masks = [[*color, int(o.object_id in selected)] for o, color in zip(objects, object_palette(w, objects))]
    dots = [[int(x), int(y), int(label), number] for (x, y), label, number in points]
    # The timestamp makes every update count, also one that undoes what the page drew in advance
    return (f'data-masks="{esc(json.dumps(masks))}" data-points="{esc(json.dumps(dots))}" '
            f'data-width="{w}" data-font="{label_font_size(w)}" data-stamp="{time.time()}"')


def hover_data(objects, selected, label_boxes=(), focus=None, owner=None, drawing="") -> str:
    """HTML carrying which mask is shown at each pixel, for the hover script in app.py.

    It also carries where the mask numbers are drawn ([x0, y0, x1, y1, 1-based index], image pixels),
    so clicking a number selects its mask.
    `focus`: a mask ID the page should zoom to (sent as "x0,y0,x1,y1,timestamp").
    `owner`: the stacking map from the drawing (stack_masks), to avoid computing it twice.
    `drawing`: drawing_attrs, when the page draws the masks (else they are already in the image).

    The map is a PNG where red + 256 * green is the 1-based index into the labels (0 = none).
    It matches the drawing: selected masks on top, smaller masks above bigger ones.
    """
    image = controller.current_image
    if image is None or not objects:
        return '<div class="hover-data" data-map="" data-labels="[]" data-badges="[]"></div>'

    if owner is None:
        on_top = {i for i, o in enumerate(objects) if o.object_id in selected}
        owner = stack_masks([o.binary_mask for o in objects], image.size[::-1], on_top)
    # Shrink first (nearest neighbor, like the PNG thumbnail did), then encode the small map
    h, w = owner.shape
    scale = min(1.0, HOVER_MAP_SIZE / max(h, w))
    small = owner[(np.arange(int(h * scale)) / scale).astype(int)][:, (np.arange(int(w * scale)) / scale).astype(int)] + 1
    if len(objects) < 256:
        # One byte per pixel, with a palette that turns it into the colors above: 3x less to compress
        encoded = Image.fromarray(small.astype(np.uint8)).convert("P")
        encoded.putpalette([v for i in range(256) for v in (i, 0, 0)])
    else:
        encoded = Image.fromarray(np.dstack([small % 256, small // 256, np.zeros_like(small)]).astype(np.uint8))
    buffer = io.BytesIO()
    # Fast compression: the map is mostly flat areas
    encoded.save(buffer, format="PNG", compress_level=1)
    data_url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
    labels = json.dumps([f"{o.display_id} {o.class_name}" for o in objects], ensure_ascii=False)
    badges = json.dumps([[x0, y0, x1, y1, i + 1] for x0, y0, x1, y1, i in label_boxes])
    box = next((mask_box(o) for o in objects if o.object_id == focus), None)
    # The timestamp makes the page zoom again even to the same box
    focus_attr = ",".join(map(str, [*box, time.time()])) if box else ""
    # data-refined: whether Refine Masks is up to date (Finish asks first when it isn't)
    return (f'<div class="hover-data" data-map="{data_url}" data-labels="{esc(labels)}" '
            f'data-badges="{esc(badges)}" data-focus="{focus_attr}" '
            f'data-refined="{1 if controller.store.refined else 0}" {drawing}></div>')


def selection_summary(ids, numbers) -> str:
    nums = sorted(numbers[i] for i in ids if i in numbers)
    if len(nums) == len(numbers): return "all"
    if len(nums) <= 3: return ", ".join(f"#{n}" for n in nums) or "none"
    return f"{len(nums)} masks"


def history_html(objects, selected) -> str:
    """Click history, oldest first. Rows are read by the page script for hover and actions.

    Clicks made under the current selection are the ones drawn on the image; others are dimmed.
    """
    clicks = controller.visible_clicks()
    if not clicks:
        return '<div class="click-history empty">No clicks yet</div>' + steps_html()
    index = {o.object_id: i for i, o in enumerate(objects)}
    numbers = {o.object_id: o.number for o in objects}
    by_id = {o.object_id: o for o in objects}
    shown = {i for i, _ in controller.clicks_for_selection(selected)}
    rows = []
    for step, (i, c) in enumerate(clicks, start=1):
        obj = by_id[c.obj_id]
        sel = sorted((s for s in c.selected if s in numbers), key=numbers.get)
        sign, kind = ("+", "include") if c.label == 1 else ("−", "exclude")
        if c.auto: kind += " auto"
        rows.append(
            f'<div class="ch-row {kind}{"" if i in shown else " other"}" data-index="{i}" '
            f'data-owner="{index[c.obj_id] + 1}" data-x="{c.point[0]}" data-y="{c.point[1]}" '
            f'title="Selection: {esc(", ".join(f"#{numbers[s]}" for s in sel) or "none")}">'
            f'<span class="ch-step">{step}</span><span class="ch-sign">{sign}</span>'
            f'<span class="ch-mask">{esc(obj.display_id)} {esc(obj.class_name)}{" · auto" if c.auto else ""}</span>'
            f'<span class="ch-sel">sel: {esc(selection_summary(sel, numbers))}</span>'
            f'<span class="ch-actions">'
            f'<button data-action="select" title="Restore this selection">◎</button>'
            f'<button data-action="flip" title="Switch include / exclude">⇄</button>'
            f'<button data-action="delete" title="Delete this click">✕</button>'
            f'</span></div>'
        )
    return f'<div class="click-history">{"".join(rows)}</div>' + steps_html()


def steps_html() -> str:
    """The undo steps, oldest first. The page script sends a click on ↶ as "undo,index"."""
    rows = [f'<div class="op-row" data-index="{i}"><span class="ch-step">{i + 1}</span>'
            f'<span class="ch-mask">{esc(s.label)}</span>'
            f'<button data-action="undo" title="Go back to before this step (undoes the later ones too)">↶</button></div>'
            for i, s in enumerate(controller.steps())]
    body = "".join(rows) or "Nothing to undo"
    return (f'<div class="op-title">Operations (Ctrl+Z: undo the last one)</div>'
            f'<div class="op-history{"" if rows else " empty"}">{body}</div>')


def stats_html(objects) -> str:
    """Class counts and the masks ranked by area."""
    image = controller.current_image
    if image is None or not objects:
        return '<div class="mask-stats empty"></div>'
    total = image.size[0] * image.size[1]
    areas = {o.object_id: int(np.count_nonzero(o.binary_mask)) for o in objects}

    classes = {}
    for o in objects:
        count, area = classes.get(o.class_name, (0, 0))
        classes[o.class_name] = (count + 1, area + areas[o.object_id])
    class_rows = "".join(
        f"<tr><td>{esc(name)}</td><td>{count}</td><td>{area / total:.2%}</td></tr>"
        for name, (count, area) in sorted(classes.items(), key=lambda kv: (-kv[1][0], kv[0]))
    )
    ranked = sorted(objects, key=lambda o: -areas[o.object_id])
    area_rows = "".join(
        f"<tr><td>{rank}</td><td>{esc(o.display_id)}</td><td>{esc(o.class_name)}</td>"
        f"<td>{areas[o.object_id]:,}</td><td>{areas[o.object_id] / total:.2%}</td></tr>"
        for rank, o in enumerate(ranked, start=1)
    )
    return (
        '<div class="mask-stats">'
        f'<div><div class="ms-title">Masks per class ({len(objects)})</div>'
        f'<div class="ms-scroll"><table><tr><th>Class</th><th>Masks</th><th>Area</th></tr>{class_rows}</table></div></div>'
        '<div><div class="ms-title">Area ranking</div><div class="ms-scroll">'
        f'<table><tr><th></th><th>Mask</th><th>Class</th><th>px</th><th>Image</th></tr>{area_rows}</table>'
        '</div></div></div>'
    )


def draw_small_preview(image, objects, selected, min_area: int):
    """Preview of "Remove small bits": the bits of the selected masks smaller than `min_area` px
    in red (each ringed, so even single pixels show), and a yellow sample square of that area
    in the bottom-left corner. Returns (image, number of bits)."""
    out = image.convert("RGBA")
    w, h = out.size
    layer = Image.new("RGBA", out.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    red = np.zeros((h, w), dtype=bool)
    boxes = []
    for o in objects:
        if o.object_id not in selected: continue
        bits, b = small_regions(o.binary_mask, min_area)
        red |= bits
        boxes += b
    if boxes:
        fill = np.zeros((h, w, 4), dtype=np.uint8)
        fill[red] = (255, 0, 0, 220)
        layer = Image.alpha_composite(layer, Image.fromarray(fill))
        draw = ImageDraw.Draw(layer)
        ring = max(3, w // 200)
        for x0, y0, x1, y1 in boxes:
            draw.rectangle([x0 - ring, y0 - ring, x1 + ring, y1 + ring], outline=(255, 40, 40, 255),
                           width=max(1, w // 800))

    # Sample: a square with the slider's area, in image pixels (so it zooms with the image)
    side = max(1.0, float(np.sqrt(min_area)))
    margin = max(8, w // 60)
    # Bottom-left: the image's caption covers the top-left corner
    x0, y0 = margin, max(0, h - margin - side)
    draw.rectangle([x0, y0, x0 + side, y0 + side], fill=(255, 235, 59, 140), outline=(255, 235, 59, 255),
                   width=max(1, min(3, int(side) // 8)))
    font = load_font(max(12, w // 70))
    text = f"{min_area:,} px  (≈{side:.0f}×{side:.0f})  ·  {len(boxes)} bit(s) to remove"
    tx = x0 + side + margin // 2
    ty = y0 + side - (draw.textbbox((0, 0), text, font=font)[3])  # bottom-aligned with the square
    tb = draw.textbbox((tx, ty), text, font=font)
    draw.rectangle([tb[0] - 4, tb[1] - 3, tb[2] + 4, tb[3] + 3], fill=(0, 0, 0, 170))
    draw.text((tx, ty), text, fill=(255, 255, 255, 255), font=font)
    return Image.alpha_composite(out, layer).convert("RGB"), len(boxes)


def render(selected_ids, focus=None, small_area=None):
    """Updates for [image, hover data, click history, stats]. `focus`: a mask ID to zoom to.
    `small_area`: show the "Remove small bits" preview for this size (px)."""
    if controller.current_image is None:
        return None, hover_data([], set()), history_html([], set()), stats_html([])
    objects = controller.sorted_objects()
    selected = set(selected_ids or [])
    # Only the points clicked under the current selection are drawn
    steps = {i: step for step, (i, _) in enumerate(controller.visible_clicks(), start=1)}
    points = [(c.point, c.label, steps[i]) for i, c in controller.clicks_for_selection(selected)]
    label_boxes = []
    owner = stack_masks([o.binary_mask for o in objects], controller.current_image.size[::-1],
                        {i for i, o in enumerate(objects) if o.object_id in selected})
    if small_area:
        # The preview covers the masks, so here they are drawn into the image
        image = draw_all_objects(controller.current_image, objects, selected, points=points,
                                 label_boxes=label_boxes, owner=owner)
        image, _ = draw_small_preview(image, objects, selected, int(small_area))
        drawing = ""
    else:
        image = photo_file(controller.current_image)
        label_boxes = [[*map(int, box), i] for _, box, i in place_labels(
            [o.binary_mask for o in objects], owner, [o.display_id.removeprefix("#") for o in objects],
            load_font(label_font_size(controller.current_image.size[0])))]
        drawing = drawing_attrs(controller.current_image, objects, selected, points)
    return (
        image,
        hover_data(objects, selected, label_boxes, focus, owner, drawing),
        history_html(objects, selected),
        stats_html(objects),
    )


def fully_selected_classes(objects, selected) -> list[str]:
    """Classes whose masks are all selected: the ones ticked under "Select by classes"."""
    labels = sorted({o.class_name for o in objects})
    return [l for l in labels if all(o.object_id in selected for o in objects if o.class_name == l)]


def class_choices(objects, selected):
    """Update for "Select by classes": every class with its mask count."""
    counts = {}
    for o in objects:
        counts[o.class_name] = counts.get(o.class_name, 0) + 1
    return gr.update(choices=[(f"{l} ({counts[l]})", l) for l in sorted(counts)],
                     value=fully_selected_classes(objects, selected))


def view(selected_ids=None, focus=None):
    """Updates for [*render, mask list, deleted list, deleted accordion, image counter, class selection].

    `selected_ids=None` selects every mask. `focus`: a mask ID to zoom to.
    """
    objects = controller.sorted_objects()
    deleted = controller.sorted_objects(deleted=True)
    if selected_ids is None:
        selected = [o.object_id for o in objects]
    else:
        # Keep the list order and drop masks that no longer exist
        wanted = set(selected_ids)
        selected = [o.object_id for o in objects if o.object_id in wanted]
    return (
        *render(selected, focus),
        gr.update(choices=[(mask_label(o), o.object_id) for o in objects], value=selected),
        gr.update(choices=[(mask_label(o), o.object_id) for o in deleted], value=[]),
        gr.update(label=f"Deleted ({len(deleted)})"),
        image_counter(markdown=True),
        class_choices(objects, set(selected)),
    )


def no_change():
    return tuple(gr.skip() for _ in range(VIEW_LEN))


# Set when inference opens the editor: its new masks should all be selected
_select_all_on_open = False


def after_inference():
    """Updates for the editor right after inference: everything selected."""
    global _select_all_on_open
    _select_all_on_open = True
    return view(None)


def on_open(selected_ids):
    """The editor tab was opened, by the user or by inference (the two can't be told apart)."""
    global _select_all_on_open
    # Native brushes accept only one mask. Preserve an empty selection when returning
    # to an imported project instead of racing import's update and selecting everything.
    if controller.store.import_review and not _select_all_on_open:
        return view(selected_ids or [])
    if _select_all_on_open or not selected_ids:
        _select_all_on_open = False
        return view(None)
    return view(selected_ids)


def select(label, before, after):
    """A button that selects masks: show the new selection, undoable as one step."""
    controller.record_selection(label, before, after)
    return view(after)


def on_select_all(selected_ids):
    return select("Select All", selected_ids, list(controller.store.objects))


def on_deselect_all(selected_ids):
    return select("Deselect All", selected_ids, [])


def on_select_classes(chosen, selected_ids):
    """"Select by classes" was ticked or unticked: add or remove those classes' masks,
    keeping the rest of the selection. Several classes can be on at once."""
    objects = controller.sorted_objects()
    selected = set(selected_ids or [])
    before = set(fully_selected_classes(objects, selected))
    chosen = set(chosen or [])
    added, removed = chosen - before, before - chosen
    selected |= {o.object_id for o in objects if o.class_name in added}
    selected -= {o.object_id for o in objects if o.class_name in removed}
    return select("Select by class", selected_ids, list(selected))


def on_select_score(max_score, selected_ids=None):
    """Select exactly the masks scoring at most `max_score` (to review or delete them)."""
    selected = controller.objects_with_score(float(max_score))
    gr.Info(f"{len(selected)} mask(s) with score ≤ {float(max_score):.2f}")
    return select("Select low confs", selected_ids, selected)


def on_select_duplicates(min_iou, selected_ids):
    """Select the masks that duplicate a better-scoring one, ready for Delete Selected."""
    duplicates = controller.find_duplicates(float(min_iou))
    if not duplicates:
        gr.Info(f"No masks overlap by IoU ≥ {float(min_iou):.2f}.")
        return view(selected_ids)
    numbers = {o.object_id: o.number for o in controller.sorted_objects()}
    pairs = ", ".join(f"#{numbers[d]}≈#{numbers[k]} ({iou:.2f})"
                      for d, k, iou in sorted(duplicates, key=lambda t: numbers[t[0]]))
    gr.Info(f"Selected {len(duplicates)} duplicate(s), lower score of each pair: {pairs}. "
            "Press Delete Selected to remove them.")
    return select("Select dupes", selected_ids, [d for d, _, _ in duplicates])


def refine_at(point, selected_ids, include: bool, radius=0):
    """Refine the selected mask nearest to the point."""
    if not controller.store.objects: raise gr.Error("No masks on this image. Run inference first.")
    if not selected_ids: raise gr.Error("Select the masks to refine (or Select All).")
    target_id = controller.find_nearest_object(point, among=selected_ids)
    if target_id is None: raise gr.Error("None of the selected masks exists anymore. Refresh the editor.")
    display=controller.store.objects[target_id].display_id
    if radius and len(set(selected_ids))!=1:
        raise gr.Error("Select exactly one mask for the pixel brush.")
    if controller.offline_edit and not radius:
        raise gr.Error("Select Brush + or Brush −; neural refinement is disabled.")
    with controller.step(f"{'Brush' if radius else 'Click'} {'+' if include else '−'} on {display}", selected_ids):
        if radius:
            controller.paint_mask(target_id,point,include,radius)
        else:
            controller.refine_object(target_id,point,1 if include else 0,selected_ids)
    return render(selected_ids)


def on_number_click(data, selected_ids):
    """Selection from the page script, sent as "index,mode,timestamp" (1-based index into the sorted masks).

    "only" selects just that mask, "toggle" adds or removes it (mask numbers, Ctrl+click on a mask).
    "next" / "prev" (arrow keys, index unused) select the mask after / before the one selected,
    from #1 / the last when not exactly one is selected, and zoom to it.
    """
    if not data: return no_change()
    index, mode = data.split(",")[:2]
    objects = controller.sorted_objects()
    if mode in ("next", "prev"):
        if not objects: return no_change()
        ids = [o.object_id for o in objects]
        current = [s for s in (selected_ids or []) if s in ids]
        step = 1 if mode == "next" else -1
        if len(current) == 1:
            target = ids[(ids.index(current[0]) + step) % len(ids)]
        else:
            target = ids[0] if step == 1 else ids[-1]
        return view([target], focus=target)
    index = int(index) - 1
    if not 0 <= index < len(objects): return view(selected_ids)
    obj_id = objects[index].object_id
    if mode == "toggle":
        selected = list(selected_ids or [])
        selected = [s for s in selected if s != obj_id] if obj_id in selected else selected + [obj_id]
        return view(selected)
    return view([obj_id], focus=obj_id if mode == "focus" else None)


def on_click(evt: gr.SelectData, selected_ids, mode):
    """Left click: refine with the chosen click mode."""
    return refine_at([int(evt.index[0]), int(evt.index[1])], selected_ids, "Include" in mode, 5 if "Brush" in mode else 0)


def on_right_click(data, selected_ids, mode):
    """Right click, sent by the page script as "x,y,timestamp": the opposite of the click mode."""
    if not data: return tuple(gr.skip() for _ in range(RENDER_LEN))
    x, y = (int(float(v)) for v in data.split(",")[:2])
    return refine_at([x, y], selected_ids, "Include" not in mode, 5 if "Brush" in mode else 0)


def on_history_action(data, selected_ids):
    """A button in the click history, sent by the page script as "action,index,timestamp"."""
    if not data: return no_change()
    action, index = data.split(",")[:2]
    index = int(index)
    if action == "undo": return on_undo(selected_ids, index)
    if not 0 <= index < len(controller.store.clicks): return view(selected_ids)
    if action == "select":
        return view(controller.store.clicks[index].selected)
    with controller.step("Flip click" if action == "flip" else "Delete click", selected_ids):
        controller.edit_click(index, action)
    return view(selected_ids)


def on_refine_masks(selected_ids, progress=gr.Progress()):
    """Refine Masks: center include point + SAM, then hole filling, for every mask."""
    if not controller.store.objects: raise gr.Error("No masks on this image.")
    with controller.step("Refine Masks", selected_ids, save=True):
        stats = controller.refine_masks(progress)
    gr.Info(f"Refined {stats['masks']} mask(s): {stats['sam']} with a center point, "
            f"{stats['filled_px']:,} px of holes filled.")
    return view(selected_ids)


def on_find_similar(selected_ids, use_deleted):
    """Find Similar: the selected masks are SAM3 exemplars; new look-alikes are added and selected."""
    from . import inference
    if inference.TEXT_MODEL != "sam3":
        raise gr.Error(f"Find Similar uses SAM3's exemplars; the app was started with --model {inference.TEXT_MODEL}.")
    if controller.offline_edit:
        raise gr.Error("Find Similar needs a SAM3 model. Offline editor did not load one.")
    if not selected_ids: raise gr.Error("Select one or more masks to use as examples.")
    n_neg = len(controller.store.deleted) if use_deleted else 0
    with controller.step("Find Similar", selected_ids, save=True):
        result = controller.find_similar(selected_ids, use_deleted=bool(use_deleted))
    added = result["added"]
    examples = f"{len(selected_ids)} example(s)" + (f", {n_neg} deleted as negatives" if n_neg else "")
    if not added:
        gr.Info(f"Nothing new found: {result['found']} result(s), all matching masks already here "
                f"or in Deleted ({examples}).")
        return view(selected_ids)
    gr.Info(f"Added {len(added)} new mask(s) ({result['found']} found; {examples}). They are selected for review.")
    return view(added)


def require_api_key():
    if not nanobanana.api_key():
        raise gr.Error("No Gemini API key yet: enter one under \"Nano Banana 3 key\".")


def on_split(selected_ids, confirmed="yes"):
    """Split into objects: one paid call to Nano Banana 3 replaces the selected masks by the single
    objects it finds in their area."""
    if confirmed != "yes": return no_change()
    objects = [o for o in controller.sorted_objects() if o.object_id in set(selected_ids or [])]
    if not objects: raise gr.Error("Select the masks that hold several objects, or miss some.")
    classes = sorted({o.class_name for o in objects})
    if len(classes) > 1: raise gr.Error(f"Select masks of one class only (now: {', '.join(classes)}).")
    if controller.offline_edit:
        raise gr.Error("Paid model actions are disabled in the offline editor.")
    if any(o.parent_id is not None for o in objects):
        raise gr.Error("Re-cut and split are disabled for hierarchical masks; use the pixel brush.")
    require_api_key()
    old = [o.object_id for o in objects]
    try:
        masks = nanobanana.split(controller.current_image,
                                 np.logical_or.reduce([o.binary_mask for o in objects]), classes[0])
    except Exception as e:
        raise gr.Error(f"Nano Banana 3: {e}")
    with controller.step(f"Split {len(old)} mask(s)", selected_ids, save=True):
        new = controller.replace_with(old, masks, classes[0])
    if not new:
        gr.Warning("Nano Banana 3 found no new objects there: left as before.")
        return view(selected_ids)
    gr.Info(f"Replaced {len(old)} mask(s) by {len(new)}. The old ones are in Deleted; Undo brings them back.")
    return view(new)


def on_recut(selected_ids, confirmed="yes", progress=gr.Progress()):
    """Re-cut: ask Nano Banana 3 for a new outline of each selected mask, one paid call per mask."""
    # The confirmation popup's answer: it says what is sent and that it costs money
    if confirmed != "yes": return no_change()
    objects = [o for o in controller.sorted_objects() if o.object_id in set(selected_ids or [])]
    if not objects: raise gr.Error("Select the masks that are cut out badly.")
    if controller.offline_edit:
        raise gr.Error("Paid model actions are disabled in the offline editor.")
    if any(o.parent_id is not None for o in objects):
        raise gr.Error("Re-cut and split are disabled for hierarchical masks; use the pixel brush.")
    require_api_key()
    done, missed, error = [], [], None
    with controller.step(f"Re-cut {len(objects)} mask(s)", selected_ids, save=True):
        for i, obj in enumerate(objects):
            progress((i, len(objects)), desc=f"Nano Banana 3: #{obj.number}")
            try:
                mask = nanobanana.recut(controller.current_image, obj.binary_mask, obj.class_name,
                                        [o.binary_mask for o in controller.sorted_objects() if o is not obj])
            except Exception as e:
                # Keep the masks that were already paid for
                error = f"Nano Banana 3 stopped at #{obj.number}: {e}"
                print(f"❌ {error}")
                break
            if mask is None:
                missed.append(obj.number)
                continue
            controller.replace_mask(obj.object_id, mask)
            done.append(obj.number)
    if error and not done: raise gr.Error(error)
    if error: gr.Warning(error)
    if missed: gr.Warning(f"No matching object returned for {', '.join(f'#{n}' for n in missed)}: left as before.")
    if done: gr.Info(f"Re-cut {', '.join(f'#{n}' for n in done)}. Check the outlines; Undo brings the old ones back.")
    return view(selected_ids)


def on_small_preview(min_area, selected_ids):
    """The "small bits" slider moved: show what would go and how big that size is."""
    return render(selected_ids, small_area=int(min_area or 0) or None)


def on_remove_small(min_area, selected_ids):
    """Remove Small Bits: drop the selected masks' separate bits smaller than the slider's size."""
    min_area = int(min_area or 0)
    if not selected_ids: raise gr.Error("Select the masks to clean (or Select All).")
    if min_area <= 0: raise gr.Error("Set the size slider above 0.")
    with controller.step(f"Remove small bits < {min_area:,} px", selected_ids, save=True):
        stats = controller.remove_small_regions(selected_ids, min_area)
    if not stats["regions"]:
        gr.Info(f"No bits smaller than {min_area:,} px in the selected masks.")
        return view(selected_ids)
    msg = f"Removed {stats['regions']} bit(s), {stats['px']:,} px, from {stats['masks']} mask(s)."
    if stats["deleted"]:
        msg += f" {len(stats['deleted'])} mask(s) were only small bits and moved to Deleted."
    gr.Info(msg)
    return view(selected_ids)


def on_undo(selected_ids, index=None):
    """Undo button, Ctrl+Z, or ↶ on a row of the operations (`index`: back to before that one)."""
    step = controller.undo(index)
    if step: return view(step.selected)
    # A loaded project has no steps, but its clicks can still be undone one by one
    if index is None and controller.visible_clicks():
        controller.undo_last_refinement()
    else:
        gr.Info("Nothing to undo.")
    return view(selected_ids or [])


def on_revert(selected_ids):
    if not selected_ids: raise gr.Error("Select the masks to revert.")
    with controller.step(f"Revert {len(selected_ids)} mask(s)", selected_ids):
        for obj_id in selected_ids:
            controller.revert_object(obj_id)
    return render(selected_ids)


def on_delete(selected_ids, confirmed="yes"):
    # The confirmation popup's answer
    if confirmed != "yes": return no_change()
    if not selected_ids: raise gr.Error("Select the masks to delete.")
    with controller.step(f"Delete {len(selected_ids)} mask(s)", selected_ids, save=True):
        controller.delete_objects(selected_ids)
    gr.Info(f"Moved {len(selected_ids)} mask(s) to Deleted.")
    return view(None)


def on_restore(deleted_ids, selected_ids):
    if not deleted_ids: raise gr.Error("Check the deleted masks to restore.")
    with controller.step(f"Restore {len(deleted_ids)} mask(s)", selected_ids or [], save=True):
        controller.restore_objects(deleted_ids)
    return view(list(selected_ids or []) + list(deleted_ids))


def on_renumber(selected_ids, confirmed="yes"):
    # The confirmation popup's answer
    if confirmed != "yes": return no_change()
    with controller.step("Renumber", selected_ids or [], save=True):
        controller.renumber()
    return view(selected_ids)
