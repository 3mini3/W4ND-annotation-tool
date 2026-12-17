import cv2
import gradio as gr
import numpy as np
import colorsys
from PIL import Image, ImageDraw, ImageFont

from .utils import mask_bbox

POINT_EFFECTS = {"Include Point": 1, "Exclude Point": 0}

def load_font(size):
    for name in ("arial.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()

def object_color(idx):
    """Distinct color per index, using the Golden Ratio."""
    hue = (idx * 0.618033988749895) % 1
    return tuple(int(c * 255) for c in colorsys.hsv_to_rgb(hue, 1.0, 1.0))

# Editor colors: neighboring masks never share one (five-color theorem)
FIVE_COLORS = [(255, 220, 0), (0, 210, 255), (255, 0, 200), (40, 255, 90), (80, 110, 255)]

def mask_neighbors(masks, gap=3):
    """Pairs of masks that overlap or come within `gap` px of each other, as a set per mask."""
    n = len(masks)
    adj = [set() for _ in range(n)]
    boxes = [mask_bbox(m) if m is not None else None for m in masks]
    if not n: return adj
    h, w = masks[0].shape[:2]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * gap + 1, 2 * gap + 1))
    for i in range(n):
        if boxes[i] is None: continue
        y0, y1, x0, x1 = boxes[i]
        y0, x0, y1, x1 = max(0, y0 - gap), max(0, x0 - gap), min(h, y1 + gap), min(w, x1 + gap)
        grown = cv2.dilate(masks[i][y0:y1, x0:x1].astype(np.uint8), kernel).astype(bool)
        for j in range(i + 1, n):
            if boxes[j] is None: continue
            b0, b1, a0, a1 = boxes[j]
            oy0, oy1, ox0, ox1 = max(y0, b0), min(y1, b1), max(x0, a0), min(x1, a1)
            if oy0 >= oy1 or ox0 >= ox1: continue
            if np.any(grown[oy0 - y0:oy1 - y0, ox0 - x0:ox1 - x0] & masks[j][oy0:oy1, ox0:ox1].astype(bool)):
                adj[i].add(j)
                adj[j].add(i)
    return adj

def five_coloring(masks, gap=3, colors=5):
    """A color index (0..colors-1) per mask, different for neighboring masks (DSatur).
    Planar layouts always fit in five; otherwise the least clashing color is used."""
    adj = mask_neighbors(masks, gap)
    out = [-1] * len(masks)
    for _ in range(len(masks)):
        # Next: the uncolored mask with the most distinct neighbor colors, then the most neighbors
        i = max((k for k in range(len(masks)) if out[k] < 0),
                key=lambda k: (len({out[j] for j in adj[k] if out[j] >= 0}), len(adj[k]), -k))
        used = [sum(out[j] == col for j in adj[i]) for col in range(colors)]
        out[i] = used.index(min(used))
    return out

_last_coloring = None  # (masks, gap, result) of the last call to cached_coloring

def cached_coloring(masks, gap):
    """five_coloring, kept until a mask changes: selecting masks must not recompute it.
    Masks are never edited in place, so the same array means the same mask."""
    global _last_coloring
    if _last_coloring:
        old, old_gap, result = _last_coloring
        if old_gap == gap and len(old) == len(masks) and all(a is b for a, b in zip(old, masks)):
            return result
    result = five_coloring(masks, gap)
    _last_coloring = (list(masks), gap, result)
    return result

def object_palette(image_width, objects):
    """The editor color of each object."""
    return [FIVE_COLORS[k] for k in cached_coloring([o.binary_mask for o in objects], max(3, image_width // 300))]

def label_font_size(image_width):
    return max(11, image_width // 140) # Small numbers: they cover less of the masks

def stack_masks(masks, shape, on_top=None):
    """Return a map of which mask is visible at each pixel (-1 = none).

    Smaller masks go on top so a mask covering others can't hide them.
    Masks whose index is in `on_top` are above all others.
    """
    owner = np.full(shape, -1, dtype=np.int32)
    boxes = [mask_bbox(m) if m is not None else None for m in masks]
    areas = [int(np.count_nonzero(m[b[0]:b[1], b[2]:b[3]])) if b else 0 for m, b in zip(masks, boxes)]
    order = sorted(range(len(masks)), key=lambda i: (on_top is not None and i in on_top, -areas[i]))
    for i in order:
        if not areas[i]: continue
        y0, y1, x0, x1 = boxes[i]
        # Only inside the mask's box: much faster than indexing the whole image
        owner[y0:y1, x0:x1][masks[i][y0:y1, x0:x1].astype(bool)] = i
    return owner

def inner_point(region, offset=(0, 0)):
    """Point of the region that is farthest from its edges, or None if it's empty.
    `offset` (x, y) is added, for a region cut out of a bigger image."""
    box = mask_bbox(region)
    if box is None: return None
    y0, y1, x0, x1 = box
    crop = region[y0:y1, x0:x1].astype(np.uint8)
    distance = cv2.distanceTransform(np.pad(crop, 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
    y, x = np.unravel_index(distance.argmax(), distance.shape)
    return int(x + x0 + offset[0]), int(y + y0 + offset[1])

def place_labels(masks, owner, labels, font):
    """Where each mask's label goes, on its visible part: [(center point, [x0, y0, x1, y1], mask index)]."""
    draw = ImageDraw.Draw(Image.new("L", (1, 1))) # Only measures text
    placed = []
    for i, mask in enumerate(masks):
        bounds = mask_bbox(mask) if mask is not None else None
        if bounds is None: continue
        y0, y1, x0, x1 = bounds
        # A mask that is completely covered is labeled where it would be
        point = (inner_point(owner[y0:y1, x0:x1] == i, (x0, y0))
                 or inner_point(mask[y0:y1, x0:x1], (x0, y0)))
        if point is None: continue
        b = draw.textbbox(point, labels[i], font=font, anchor="mm")
        placed.append((point, [b[0]-4, b[1]-4, b[2]+4, b[3]+4], i))
    return placed

def draw_masks(image, masks, colors, alphas, labels, text_colors, font, on_top=None, label_boxes=None, owner=None):
    """Draw masks, then a label on the visible part of each one.

    If `label_boxes` is a list, the label boxes are appended to it as [x0, y0, x1, y1, mask index].
    `owner`: the result of stack_masks for these masks, if the caller has it already.
    """
    base = np.array(image.convert("RGB"))
    if owner is None:
        owner = stack_masks(masks, base.shape[:2], on_top)

    # Blend each mask inside its box only, where it is the one shown
    boxes = [mask_bbox(m) if m is not None else None for m in masks]
    for i, box in enumerate(boxes):
        if box is None or not alphas[i]: continue
        y0, y1, x0, x1 = box
        crop = base[y0:y1, x0:x1]
        solid = np.empty_like(crop)
        solid[:] = colors[i]
        blended = cv2.addWeighted(crop, 1 - alphas[i], solid, alphas[i], 0)
        np.copyto(crop, blended, where=(owner[y0:y1, x0:x1] == i)[..., None])
    out_img = Image.fromarray(base)

    draw = ImageDraw.Draw(out_img)
    for point, box, i in place_labels(masks, owner, labels, font):
        draw.rectangle(box, fill=(0, 0, 0), outline=colors[i], width=2)
        if label_boxes is not None:
            label_boxes.append([*(int(v) for v in box), i])
        draw.text(point, labels[i], font=font, fill=text_colors[i], anchor="mm")
    return out_img

def draw_all_objects(image, objects, selected_ids=None, opacity=0.5, points=None, label_boxes=None, owner=None):
    """Draw every object with its number, and the given points as (point, label, number).
    `label_boxes`, `owner`: see draw_masks.

    Selected objects (all if `selected_ids` is None) are colored and drawn on top,
    the others are dimmed.
    """
    selected = [selected_ids is None or obj.object_id in selected_ids for obj in objects]
    w = image.size[0]
    palette = object_palette(w, objects)
    out_img = draw_masks(
        image,
        [obj.binary_mask for obj in objects],
        [color if sel else (128, 128, 128) for color, sel in zip(palette, selected)],
        [opacity if sel else 0.15 for sel in selected],
        [obj.display_id.removeprefix("#") for obj in objects],
        [(255, 255, 255) if sel else (150, 150, 150) for sel in selected],
        load_font(label_font_size(w)),
        on_top={i for i, sel in enumerate(selected) if sel},
        label_boxes=label_boxes,
        owner=owner
    )

    draw = ImageDraw.Draw(out_img)
    r = max(5, w // 300)
    font = load_font(label_font_size(w))
    for (x, y), label, number in points or []:
        color = "#00FF00" if label == 1 else "#FF0000"
        draw.ellipse((x-r, y-r, x+r, y+r), fill=color, outline="white")
        draw.text((x + r + 1, y - r - 1), str(number), fill="white", font=font, anchor="lb",
                  stroke_width=2, stroke_fill="black")
    return out_img

def draw_boxes_on_image(image, boxes, labels, pending_point=None, crop_box=None, points=None):
    """Helper to draw boxes and pending point on image."""
    if image is None: return None
    out_img = image.copy()
    draw = ImageDraw.Draw(out_img)
    
    w, h = image.size
    
    # Draw existing boxes
    for box, label in zip(boxes, labels):
        color = "#00FF00" if label == 1 else "#FF0000" # Green for Include, Red for Exclude
        draw.rectangle(box, outline=color, width=3)
        
    # Draw crop box if exists
    if crop_box:
        draw.rectangle(crop_box, outline="blue", width=3)
        # Add label
        draw.text((crop_box[0], crop_box[1]-15), "CROP", fill="blue")
        
    # Draw point prompts: [x, y, label, class_name]
    if points:
        r = max(6, w // 200)
        font = load_font(max(16, w // 80))
        for x, y, label, class_name in points:
            color = "#00FF00" if label == 1 else "#FF0000"
            draw.ellipse((x-r, y-r, x+r, y+r), fill=color, outline="white", width=2)
            if class_name and label == 1:
                draw.text((x+r+2, y), class_name, fill="white", font=font, anchor="lm",
                          stroke_width=2, stroke_fill="black")

    # Draw pending point if exists
    if pending_point:
        x, y = pending_point
        r = 5
        draw.ellipse((x-r, y-r, x+r, y+r), fill="yellow", outline="black")
        
        # Draw crosshair guides
        draw.line([(0, y), (w, y)], fill="cyan", width=1)
        draw.line([(x, 0), (x, h)], fill="cyan", width=1)
        
    return out_img

def format_box_list(boxes, labels):
    """Format boxes for display in Dataframe (Editable)."""
    data = []
    for i, box in enumerate(boxes):
        lbl = "Include" if labels[i] == 1 else "Exclude"
        # [Delete?, Type, x1, y1, x2, y2]
        data.append([False, lbl, box[0], box[1], box[2], box[3]])
    return data

def format_crop_box(crop_box):
    """Format crop box for display in Dataframe."""
    if not crop_box:
        return []
    # [Delete?, x1, y1, x2, y2]
    return [[False, crop_box[0], crop_box[1], crop_box[2], crop_box[3]]]
def draw_candidates(image: Image.Image, candidates: list, selected_indices: set | int | None = None):
    """
    Draws all candidates on the image with ID labels.
    - selected_indices: If provided (set, list, or int), highlights these candidates and dims others.
      If None, all are shown as active candidates.
    """
    if image is None: return None
    
    # Normalize selected_indices to a set or None
    if selected_indices is not None:
        if isinstance(selected_indices, int):
            selected_indices = {selected_indices}
        elif isinstance(selected_indices, list):
            selected_indices = set(selected_indices)
        elif not isinstance(selected_indices, set):
            # Fallback
            selected_indices = None
            
    colors, alphas, text_colors = [], [], []
    for idx in range(len(candidates)):
        # If nothing is selected (None), all are "active".
        # If something is selected, only selected ones are active/highlighted.
        if selected_indices is None or idx in selected_indices:
            colors.append(object_color(idx))
            alphas.append(100 / 255 if selected_indices is None else 160 / 255)
            text_colors.append((255, 255, 255))
        else:
            # Dimmed Color (Grayed out)
            colors.append((128, 128, 128))
            alphas.append(30 / 255)
            text_colors.append((150, 150, 150))

    return draw_masks(
        image,
        [obj.binary_mask for obj in candidates],
        colors, alphas,
        [str(idx + 1) for idx in range(len(candidates))],
        text_colors,
        load_font(24),
        on_top=selected_indices
    )

def parse_dataframe(df_data):
    """Parse dataframe back to boxes and labels."""
    boxes = []
    labels = []
    
    # Handle if df_data is None or empty
    if df_data is None:
        return [], []
        
    # Check if it's a pandas DataFrame
    if hasattr(df_data, 'values'):
        if df_data.empty:
            return [], []
        values = df_data.values.tolist()
    else:
        if not df_data:
            return [], []
        values = df_data

    for row in values:
        # row[0] is Delete? (bool)
        # row[1] is Type (str)
        # row[2-5] are coords
        
        lbl = 1 if row[1] == "Include" else 0
        try:
            # Ensure coords are ints
            box = [int(float(row[2])), int(float(row[3])), int(float(row[4])), int(float(row[5]))]
            boxes.append(box)
            labels.append(lbl)
        except (ValueError, TypeError, IndexError):
            continue # Skip invalid rows
            
    return boxes, labels

def parse_crop_dataframe(df_data):
    """Parse dataframe back to crop box."""
    if df_data is None: return None
    
    values = []
    if hasattr(df_data, 'values'):
        if df_data.empty: return None
        values = df_data.values.tolist()
    else:
        values = df_data
        
    if not values: return None
    
    # Take the first valid row
    for row in values:
        # row[0] is Delete?
        if row[0]: return None # Deleted
        
        try:
            # row[1-4] are coords (since no Type column)
            box = [int(float(row[1])), int(float(row[2])), int(float(row[3])), int(float(row[4]))]
            return box
        except:
            continue
            
    return None

def on_dataframe_change(df_data, clean_img, crop_box, points=None):
    """Handle changes in the dataframe (edits)."""
    if clean_img is None: return gr.update(), [], []
    
    boxes, labels = parse_dataframe(df_data)
    vis_img = draw_boxes_on_image(clean_img, boxes, labels, None, crop_box, points)
    
    return vis_img, boxes, labels

def on_crop_dataframe_change(df_data, clean_img, boxes, labels, points=None):
    """Handle changes in the crop dataframe."""
    if clean_img is None: return gr.update(), None
    
    crop_box = parse_crop_dataframe(df_data)
    vis_img = draw_boxes_on_image(clean_img, boxes, labels, None, crop_box, points)
    
    return vis_img, crop_box

def delete_checked_boxes(df_data, clean_img, crop_box, points=None):
    """Delete boxes that are checked."""
    if clean_img is None: return [], [], gr.update(), gr.update()
    
    new_boxes = []
    new_labels = []
    
    values = []
    if df_data is not None:
        if hasattr(df_data, 'values'):
             values = df_data.values.tolist()
        else:
             values = df_data
    
    # Filter
    if values:
        for row in values:
            is_deleted = row[0]
            if not is_deleted:
                lbl = 1 if row[1] == "Include" else 0
                try:
                    box = [int(float(row[2])), int(float(row[3])), int(float(row[4])), int(float(row[5]))]
                    new_boxes.append(box)
                    new_labels.append(lbl)
                except:
                    pass

    vis_img = draw_boxes_on_image(clean_img, new_boxes, new_labels, None, crop_box, points)
    new_df = format_box_list(new_boxes, new_labels)
    
    return new_boxes, new_labels, new_df, vis_img

def on_upload(files):
    """Handle image upload (list of files)."""
    if not files:
        return None, [], [], None
        
    # files is a list of file paths (strings) or file objects depending on Gradio version/config
    # With file_count="multiple", it's usually a list of temp paths.
    
    # If it's a single file (legacy check), wrap it
    if not isinstance(files, list):
        files = [files]
        
    # Extract paths
    paths = []
    for f in files:
        if isinstance(f, str):
            paths.append(f)
        elif hasattr(f, 'name'):
            paths.append(f.name)
            
    # Import controller inside function to avoid circular import
    from .controller import controller
    first_image = controller.load_playlist(paths)
    
    return first_image, [], [], None # clean_img, boxes, labels, pending_pt

def on_input_image_select(evt: gr.SelectData, pending_pt, boxes, labels, click_effect, clean_img, crop_box, points, point_label):
    """Handle click on input image to define points, boxes or crop."""
    if clean_img is None: return gr.update(), pending_pt, boxes, labels, gr.update(), crop_box, gr.update(), points

    x, y = evt.index

    if click_effect in POINT_EFFECTS:
        # A point needs a single click
        new_points = points + [[int(x), int(y), POINT_EFFECTS[click_effect], (point_label or "").strip()]]
        vis_img = draw_boxes_on_image(clean_img, boxes, labels, None, crop_box, new_points)
        return vis_img, None, boxes, labels, gr.update(), crop_box, gr.update(), new_points

    if pending_pt is None:
        # First point
        new_pending = (x, y)
        # Draw point
        vis_img = draw_boxes_on_image(clean_img, boxes, labels, new_pending, crop_box, points)
        return vis_img, new_pending, boxes, labels, gr.update(), crop_box, gr.update(), points
    else:
        # Second point - Finalize box or crop
        x1, y1 = pending_pt
        x2, y2 = x, y

        # Create box [x_min, y_min, x_max, y_max]
        bbox = [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]

        if click_effect == "Crop Initial Image":
            # Update crop box (overwrite)
            new_crop_box = bbox
            vis_img = draw_boxes_on_image(clean_img, boxes, labels, None, new_crop_box, points)
            new_crop_df = format_crop_box(new_crop_box)
            return vis_img, None, boxes, labels, gr.update(), new_crop_box, new_crop_df, points
        else:
            # Add to list (Include/Exclude)
            lbl = 1 if click_effect == "Include Area" else 0
            new_boxes = boxes + [bbox]
            new_labels = labels + [lbl]

            # Draw all
            vis_img = draw_boxes_on_image(clean_img, new_boxes, new_labels, None, crop_box, points)

            # Update dataframe
            new_df = format_box_list(new_boxes, new_labels)

            return vis_img, None, new_boxes, new_labels, new_df, crop_box, gr.update(), points

def undo_last_click(pending_pt, boxes, labels, clean_img, crop_box, points, click_effect):
    """Undo the last click: the pending box corner, or the last point or box."""
    if clean_img is None: return gr.update(), None, boxes, labels, gr.update(), crop_box, gr.update(), points

    # Case 1: Pending point exists (user clicked once) -> Clear it
    if pending_pt is not None:
        vis_img = draw_boxes_on_image(clean_img, boxes, labels, None, crop_box, points)
        return vis_img, None, boxes, labels, gr.update(), crop_box, gr.update(), points

    # Case 2: Remove the last point, if that's the kind of click being made (or the only one)
    if points and (click_effect in POINT_EFFECTS or not boxes):
        new_points = points[:-1]
        vis_img = draw_boxes_on_image(clean_img, boxes, labels, None, crop_box, new_points)
        return vis_img, None, boxes, labels, gr.update(), crop_box, gr.update(), new_points

    # Case 3: Remove last box
    # Note: We don't undo crop box here easily unless we track history.
    if boxes:
        new_boxes, new_labels = boxes[:-1], labels[:-1]
        vis_img = draw_boxes_on_image(clean_img, new_boxes, new_labels, None, crop_box, points)
        new_df = format_box_list(new_boxes, new_labels)
        return vis_img, None, new_boxes, new_labels, new_df, crop_box, gr.update(), points

    # Case 4: Nothing to undo
    return gr.update(), None, boxes, labels, gr.update(), crop_box, gr.update(), points
