import argparse
from pathlib import Path
import base64
import io
import json
import gradio as gr
import numpy as np
import os
import glob
from PIL import Image, ImageDraw, ImageFont
from src.sam3_annotation_tool.theme import CustomBlueTheme
from src.sam3_annotation_tool.controller import controller, last_project
from src.sam3_annotation_tool import presets
from src.sam3_annotation_tool.utils import apply_mask_overlay, get_bbox_from_mask
from src.sam3_annotation_tool.view_helpers import (
    draw_boxes_on_image, format_box_list, parse_dataframe, on_dataframe_change,
    delete_checked_boxes, on_upload, on_input_image_select, undo_last_click,
    on_crop_dataframe_change, format_crop_box, POINT_EFFECTS
)
from src.sam3_annotation_tool import editor, labeler, molmo, nanobanana
from src.sam3_annotation_tool.schemas import PointClick

# Dynamically load example images from the example_img folder
EXAMPLE_IMAGES = sorted(glob.glob("example_img/*.jpg") + glob.glob("example_img/*.png") + glob.glob("example_img/*.jpeg"))

APP_NAME = "W4ND Annotation Tool"
ICON_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "icon.png")

def header_html():
    """App name with the icon, embedded small (the file itself is 512 px)."""
    buf = io.BytesIO()
    with Image.open(ICON_PATH) as icon:
        icon.resize((112, 112), Image.LANCZOS).save(buf, "PNG")
    src = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    return f'<div class="app-header"><img src="{src}" alt=""><h1>{APP_NAME}</h1></div>'

# Text-prompt model, fixed at startup: python app.py --model molmo3-8b-4bit (or SAM3_MODEL=...)
_parser = argparse.ArgumentParser(description=APP_NAME)
_parser.add_argument("--model", default=os.environ.get("SAM3_MODEL", molmo.SAM3), choices=molmo.MODEL_CHOICES,
                     help="Model for text prompts and presets. Molmo3 choices keep only SAM3's tracker "
                          "(clicks, points, Refine Masks). Default: sam3")
_parser.add_argument("--offline-editor",action="store_true",help="Manual local editing only; do not load or call any model")
_parser.add_argument("--port",type=int,default=None,help="Local server port (otherwise Gradio default)")
_parser.add_argument("--open-project",default=None,help="Path of a native saved W4ND project")
ARGS, _ = _parser.parse_known_args()

# Load models immediately on startup
controller.offline_edit=ARGS.offline_editor
if not ARGS.offline_editor:
    from src.sam3_annotation_tool.inference import load_models
    load_models(ARGS.model)
if ARGS.open_project:
    ok,msg=controller.load_project(os.path.abspath(ARGS.open_project))
    if not ok: raise RuntimeError(msg)
SAM3_MODE_CONTROLS = not ARGS.offline_editor and ARGS.model == molmo.SAM3
TEXT_MODEL_LABEL = "SAM3" if ARGS.model == molmo.SAM3 else ARGS.model

app_theme = CustomBlueTheme()

# --- Helper Functions ---
# (Moved to src/view_helpers.py)

def run_inference_step1(clean_image, text_prompt, boxes, labels, class_name_override, crop_box=None, preset_name=None, points=None):
    """Run inference, add every result to the image's masks and open the editor."""
    if ARGS.offline_editor: raise gr.Error("Model inference is disabled in the offline editor.")
    model = ARGS.model
    print(f"🖱️  Run Inference Clicked! Model: {model}, Preset: {preset_name}, Prompt: '{text_prompt}', Override: '{class_name_override}', Boxes: {len(boxes)}, Crop: {crop_box}")
    
    if clean_image is None: 
        raise gr.Error("Please upload an image.")
    if not preset_name and not text_prompt and not boxes and not points: 
        raise gr.Error("Please enter a text prompt, add boxes or points, or select a preset.")
        
    # Re-running the same legacy single image must not discard edited masks.
    # Preserve the previous project if a different legacy image fails inference.
    previous = None
    if not controller.project.playlist:
        current = controller.current_image
        same = current is clean_image or (
            current is not None and current.size == clean_image.size
            and current.mode == clean_image.mode and current.tobytes() == clean_image.tobytes()
        )
        if not same:
            previous = (controller.current_image, controller.current_image_path,
                        controller.store, controller.project)
            controller.set_image(clean_image)
    
    try:
        if points:
            # Points are used on their own: each include point becomes one object
            default_class = (not preset_name and (class_name_override or text_prompt)) or "Object"
            clicks = [PointClick(x=x, y=y, label=lbl, class_name=name or default_class) for x, y, lbl, name in points]
            expected = sum(c.label == 1 for c in clicks)
            if expected == 0:
                raise gr.Error("Add at least one Include Point.")
            candidates = controller.search_points(clicks, crop_box)
            if len(candidates) < expected:
                gr.Warning(f"{expected - len(candidates)} point(s) gave no mask (outside the crop area?).")
            if text_prompt or boxes or preset_name:
                gr.Info("Only the points were used for this run.")
            if model != molmo.SAM3:
                gr.Info("Points are segmented with SAM3.")
        elif preset_name:
            items = presets.get_preset(preset_name)
            candidates = controller.search_preset(items, crop_box)
            found_classes = {cand.class_name for cand in candidates}
            missing = [item.label for item in items if item.label not in found_classes]
            if missing:
                gr.Warning(f"Nothing found for: {', '.join(missing)}")
            if boxes:
                gr.Warning("Added boxes are not used when running a preset.")
        else:
            if model != molmo.SAM3:
                if not text_prompt:
                    raise gr.Error(f"{model} needs a text prompt (boxes only work with SAM3).")
                if boxes:
                    gr.Warning(f"Added boxes are not used by {model}, only the text prompt.")
            candidates = controller.search_and_add(text_prompt, boxes, labels, class_name_override, crop_box)
        print(f"✅ Search returned {len(candidates)} candidates.")
        if candidates:
            with controller.step(f"Run Inference (+{len(candidates)})", save=True):
                controller.add_candidates_to_store(candidates, range(len(candidates)))
        else:
            gr.Warning("No masks found.")
    except gr.Error:
        if previous is not None:
            controller.current_image, controller.current_image_path, controller.store, controller.project = previous
        raise
    except Exception as e:
        if previous is not None:
            controller.current_image, controller.current_image_path, controller.store, controller.project = previous
        print(f"❌ Error during search: {e}")
        raise gr.Error(f"Inference failed: {str(e)}")
        
    return (
        gr.update(selected=3) if candidates else gr.update(), # Open the editor
        gr.update(choices=controller.project.prompt_history),
        gr.update(choices=controller.project.class_name_history)
    )

def run_with_modes(callback, args, low_memory=False, tiled=False):
    """Bind per-session options in this Gradio event's actual inference thread."""
    if ARGS.offline_editor or not (low_memory or tiled):
        return callback(*args)
    from src.sam3_annotation_tool.inference import inference_mode
    try:
        with inference_mode(low_memory=low_memory, tiled=tiled):
            return callback(*args)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc


def refine_editor_with_modes(mask_list, low_memory):
    return run_with_modes(editor.on_refine_masks, (mask_list,), low_memory)


def refine_labels_with_modes(mask_list, low_memory):
    return run_with_modes(labeler.on_refine_masks, (mask_list,), low_memory)


def toggle_click_mode(current_mode):
    """Toggle between Include and Exclude."""
    if "Include" in current_mode:
        return "Exclude (Red)"
    return "Include (Green)"

EXPORT_FORMAT_CHOICES = [("Mask (segmentation)", "mask"), ("BBox (detection)", "bbox")]

def select_all_formats(select_all):
    """Export "Select All" checkbox: tick every format, or go back to masks only."""
    return [value for _, value in EXPORT_FORMAT_CHOICES] if select_all else ["mask"]

def all_formats_selected(formats):
    return set(formats or []) == {value for _, value in EXPORT_FORMAT_CHOICES}

def export_results(output_path, export_type="YOLO", zip_output=False, label_rows=None, formats=("mask",)):
    """Export results to output folder."""
    print(f"📦  Exporting results to {output_path} (Type: {export_type}, Formats: {formats}, Zip: {zip_output})...")

    if "Not supported yet" in export_type:
        raise gr.Error(f"Export type '{export_type}' is not supported yet.")
    if not formats:
        raise gr.Error("Choose at least one thing to export: Mask or BBox.")

    try:
        controller.set_label_rows(label_rows)
        controller.auto_save() # Keep the labels with the project
        res = controller.export_data(output_path, purge=True, zip_output=zip_output, formats=formats)
        if res:
            _, msg = res
            return msg
        else:
            return "Export failed: No data to export."
    except Exception as e:
        return f"Export failed: {e}"

# --- UI Layout ---

custom_css="""
#col-container { margin: 0 auto; max-width: 1400px; }
.app-header { display: flex; align-items: center; gap: 12px; }
.app-header img { width: 56px; height: 56px; }
#main-title h1 { font-size: 2.1em !important; font-weight: 700; margin: 0; }
#input_image { position: relative; overflow: hidden; }
#input_image button, #input_image img, #input_image canvas { cursor: crosshair !important; }
.zoom-image img { transition: transform 0.1s ease-out; }

/* Use max-height to constrain large images without upscaling small ones */
/* This fixes zoom/click coordinate issues for images smaller than container */
#input_image img,
.zoom-image img {
    max-height: 600px !important;
    width: auto !important;
    height: auto !important;
}

/* Dataframe Font Size */
.box-list-df td, .box-list-df th, .box-list-df td span, .box-list-df td input, .box-list-df td div { font-size: 10px !important; line-height: 1.0 !important; padding: 2px !important; }
/* Hide Checkbox in Header for 'Del' column (assuming it's the first column) */
thead th:first-child input[type="checkbox"] { display: none !important; }

/* Column Widths */
.box-list-df th:nth-child(1), .box-list-df td:nth-child(1) { width: 30px !important; min-width: 30px !important; }
.box-list-df th:nth-child(2), .box-list-df td:nth-child(2) { width: 80px !important; }

/* Export Status Font Size */
#export-status textarea { font-size: 0.8em !important; }

/* Horizontal Radio Buttons */
.horizontal-radio .wrap { display: flex !important; flex-direction: row !important; gap: 10px !important; }
.horizontal-radio label { margin-bottom: 0 !important; align-items: center !important; }
.horizontal-radio span { font-size: 0.8em !important; }

/* Scrollable Radio List */
.scrollable-radio { max-height: 200px !important; overflow-y: auto !important; border: 1px solid #e5e7eb; padding: 5px; border-radius: 5px; }

/* Editor hover: the data element only carries the mask map */
#editor-hover-data { display: none !important; }
#refine_image { position: relative; }
.hover-label {
    position: absolute; right: 8px; bottom: 8px; z-index: 10001; pointer-events: none;
    background: rgba(0, 0, 0, 0.75); color: white; padding: 2px 8px; border-radius: 4px;
    font-size: 14px; display: none;
}

/* Hidden carriers for right clicks and click history actions */
#editor-right-click, #editor-history-action, #editor-number-click, #editor-confirmed,
#labels-select, #labels-set, #labels-paint, #labels-class, #labels-merge { display: none !important; }
.lp-hint { font-size: 11px; opacity: 0.7; margin-top: 4px; }
.lp-dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 4px; vertical-align: middle; }
.label-classes { width: 100%; font-size: 12px; border-collapse: collapse; }
.label-classes th, .label-classes td { padding: 2px 6px; text-align: left; }
.label-classes tr[data-index] { cursor: pointer; }
.label-classes tr[data-index]:hover td { background: var(--background-fill-secondary); }
.label-classes.empty { font-size: 12px; opacity: 0.6; }
.label-palette { display: flex; flex-wrap: wrap; gap: 4px; }
.label-palette.empty { font-size: 12px; opacity: 0.6; }
.lp-chip { display: inline-flex; align-items: center; gap: 4px; padding: 2px 8px; font-size: 12px;
           border-radius: 4px; border: 1px solid var(--border-color-primary); background: var(--button-secondary-background-fill);
           color: var(--body-text-color); cursor: pointer; }
.lp-chip:hover { border-color: var(--color-accent); }
.lp-chip.current { border-color: var(--color-accent); background: var(--color-accent-soft); }
.lp-chip kbd { font-size: 10px; padding: 0 4px; border-radius: 3px; background: rgba(0,0,0,0.35); font-family: inherit; }
#label-name-row { align-items: center; }

.panel-title { font-weight: 600; font-size: 0.85em; margin: 0 0 4px 0; }
.panel-title p { margin: 0 !important; }
/* Score / duplicate sliders: one compact line each (no scrollbar on the right) */
.mask-tool-row .block { padding: 2px 8px 6px !important; overflow: hidden !important; }
.mask-tool-row button { border-radius: 8px !important; }
.mask-tool-row .head { margin-bottom: 0 !important; }
.mask-tool-row .reset-button, .mask-tool-row .min_value, .mask-tool-row .max_value { display: none !important; }
.mask-tool-row label span { font-size: 12px !important; padding: 0 !important; }
.mask-tool-row input[type=number] { width: 56px !important; padding: 0 4px !important; }
/* Click history */
.click-history { height: 66px; overflow-y: auto; font-size: 12px; } /* 3 rows */
.click-history.empty { opacity: 0.6; padding: 4px; }
.ch-row { display: flex; align-items: center; gap: 6px; height: 22px; box-sizing: border-box; padding: 0 4px; border-radius: 4px; cursor: default; }
.ch-row:hover { background: rgba(127, 127, 127, 0.25); }
.ch-row.other { opacity: 0.45; }
.ch-step { width: 22px; text-align: right; opacity: 0.7; }
.ch-sign { width: 12px; font-weight: 700; }
.ch-row.include .ch-sign { color: #22c55e; }
.ch-row.exclude .ch-sign { color: #ef4444; }
.ch-mask { flex: 1; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.ch-sel { opacity: 0.7; white-space: nowrap; }
.ch-actions { display: none; gap: 2px; }
.ch-row:hover .ch-actions { display: flex; }
.ch-actions button { padding: 0 4px !important; font-size: 12px; line-height: 16px; border-radius: 3px; background: rgba(127,127,127,0.3); }

/* Undo steps, below the clicks */
.op-title { font-weight: 600; font-size: 12px; margin: 6px 0 2px; }
.op-history { height: 88px; overflow-y: auto; font-size: 12px; } /* 4 rows */
.op-history.empty { height: auto; opacity: 0.6; padding: 4px; }
.op-row { display: flex; align-items: center; gap: 6px; height: 22px; box-sizing: border-box; padding: 0 4px; border-radius: 4px; }
.op-row:hover { background: rgba(127, 127, 127, 0.25); }
.op-row button { padding: 0 6px !important; font-size: 12px; line-height: 16px; border-radius: 3px; background: rgba(127,127,127,0.3); }

/* Stats under the image */
.mask-stats { display: flex; gap: 24px; font-size: 12px; align-items: flex-start; }
.mask-stats table { border-collapse: collapse; }
.mask-stats th, .mask-stats td { padding: 1px 8px 1px 0; text-align: left; }
.mask-stats td:nth-last-child(-n+2) { text-align: right; }
.ms-title { font-weight: 600; margin-bottom: 4px; }
/* Header + 5 rows, the rest scrolls */
.ms-scroll { max-height: 116px; overflow-y: auto; overflow-x: hidden; padding-right: 12px; }
.mask-stats tr { height: 19px; }
.mask-stats th { position: sticky; top: 0; background: var(--block-background-fill); }

/* Hide Footer */
footer { display: none !important; }

/* Ensure the tab bar is a flex container and takes full width */
.main-tabs > div:first-of-type {
    display: flex !important;
    width: 100% !important;
}

/* Navigation Row Compactness */
.nav-row {
    align-items: center !important;
    gap: 5px !important;
    margin-bottom: 5px !important;
}
.nav-status textarea {
    font-size: 0.8em !important;
    text-align: center !important;
    height: 30px !important;
    min-height: 30px !important;
    padding: 5px !important;
}
"""

# JS for Crosshair and Zoom
custom_js = """
function setupInteractions() {
    // Crosshair Logic
    const setupCrosshair = () => {
        const c = document.querySelector('#input_image');
        if (c && !c.dataset.crosshairSetup) {
            c.dataset.crosshairSetup = "true";
            c.style.position = 'relative';

            const createLine = (id, isH) => {
                let l = document.createElement('div');
                l.style.cssText = `position:absolute;background:cyan;pointer-events:none;z-index:10000;display:none;box-shadow:0 0 2px rgba(0,0,0,0.5);${isH ? 'height:1px;width:100%;' : 'width:1px;height:100%;top:0;'}`;
                c.appendChild(l);
                return l;
            };
            const h = createLine('h', true), v = createLine('v', false);

            c.addEventListener('mousemove', (e) => {
                const r = c.getBoundingClientRect();
                const x = e.clientX - r.left, y = e.clientY - r.top;
                if (x >= 0 && x <= r.width && y >= 0 && y <= r.height) {
                    h.style.display = v.style.display = 'block';
                    h.style.top = (y - 2) + 'px';
                    v.style.left = (x - 2) + 'px';
                } else { h.style.display = v.style.display = 'none'; }
            });
            c.addEventListener('mouseleave', () => { h.style.display = v.style.display = 'none'; });
        }
    };

    // Zoom Logic
    const setupZoom = () => {
        document.querySelectorAll('.zoom-image').forEach(container => {
            if (container.dataset.zoomSetup) return;
            container.dataset.zoomSetup = "true";
            container.style.overflow = 'hidden';
            
            let scale = 1, pointX = 0, pointY = 0, startX = 0, startY = 0, isDragging = false;
            // The transform as drawn now (it can lag behind scale/pointX/Y while animating)
            const drawn = (img) => {
                const t = getComputedStyle(img).transform;
                return new DOMMatrixReadOnly(t === 'none' ? undefined : t);
            };
            // A new image element starts unzoomed: continue from what it shows
            let lastImg = null;
            const follow = (img) => {
                if (img === lastImg) return;
                lastImg = img;
                const m = drawn(img);
                scale = m.a; pointX = m.e; pointY = m.f;
            };

            container._fitImage = () => {
                const img = container.querySelector('img');
                if (!img) return;
                lastImg = img;
                scale = 1; pointX = pointY = 0;
                img.style.transform = 'none';
                container._unhighlight?.();
            };
            // Zoom so that the box (image pixels) sits in the middle at a comfortable size
            container._zoomTo = (box) => {
                const img = container.querySelector('img');
                if (!img || !img.naturalWidth || !img.offsetWidth) return;
                const k = img.offsetWidth / img.naturalWidth; // image pixels -> unzoomed layout pixels
                const cr = container.getBoundingClientRect(), r = img.getBoundingClientRect();
                // Unzoomed position: take off the translation as drawn right now
                const now = drawn(img);
                const left = r.left - cr.left - now.e, top = r.top - cr.top - now.f;
                lastImg = img;
                const bw = Math.max(1, (box[2] - box[0]) * k), bh = Math.max(1, (box[3] - box[1]) * k);
                scale = Math.min(6, Math.max(1, Math.min(cr.width * 0.45 / bw, cr.height * 0.45 / bh)));
                const cx = (box[0] + box[2]) / 2 * k, cy = (box[1] + box[3]) / 2 * k;
                pointX = scale === 1 ? 0 : cr.width / 2 - left - cx * scale;
                pointY = scale === 1 ? 0 : cr.height / 2 - top - cy * scale;
                img.style.transformOrigin = "0 0";
                img.style.transform = `translate(${pointX}px, ${pointY}px) scale(${scale})`;
            };

            container.addEventListener('wheel', (e) => {
                e.preventDefault();
                const img = container.querySelector('img');
                if (!img) return;
                follow(img);

                img.style.transformOrigin = "0 0";
                img.style.transition = "transform 0.1s ease-out";

                const drawnNow = drawn(img);
                const ir = img.getBoundingClientRect();
                const xs = (e.clientX - ir.left) / drawnNow.a;
                const ys = (e.clientY - ir.top) / drawnNow.d;
                
                const delta = -e.deltaY;
                (delta > 0) ? (scale *= 1.2) : (scale /= 1.2);
                if (scale <= 1) return container._fitImage();
                scale = Math.min(20, scale);

                pointX = e.clientX - ir.left + drawnNow.e - xs * scale;
                pointY = e.clientY - ir.top + drawnNow.f - ys * scale;

                img.style.transform = `translate(${pointX}px, ${pointY}px) scale(${scale})`;
            });
            
            // A drag is never a brush stroke. Capture before image and badge clicks.
            let dragged = false, originX = 0, originY = 0;
            container.addEventListener('click', e => {
                if (!dragged || e.detail === 0) return;
                dragged = false;
                e.preventDefault();
                e.stopImmediatePropagation();
            }, true);
            container.addEventListener('mousedown', (e) => {
                const img = container.querySelector('img');
                dragged = false;
                originX = e.clientX; originY = e.clientY;
                if (img) follow(img);
                if (scale <= 1 || e.button !== 0 || e.target.closest('.icon-button-wrapper')) return;
                isDragging = true;
                startX = e.clientX - pointX;
                startY = e.clientY - pointY;
            });
            
            window.addEventListener('mousemove', (e) => {
                if (!isDragging) return;
                if (!dragged && Math.hypot(e.clientX - originX, e.clientY - originY) < 4) return;
                dragged = true;
                e.preventDefault();
                const img = container.querySelector('img');
                if (!img) return;
                
                pointX = e.clientX - startX;
                pointY = e.clientY - startY;
                img.style.transform = `translate(${pointX}px, ${pointY}px) scale(${scale})`;
            });

            window.addEventListener('mouseup', () => { isDragging = false; });
        });
    };

    // Editor hover: highlight the mask under the mouse and show its label.
    // The server sends a map of which mask is drawn at each pixel (see editor.hover_data).
    // In the editor the image is the plain photo and this also draws the masks over it, from
    // editor.drawing_attrs; on the labels page they are already in the image.
    // Used by the editor and the labels page:
    //   opts.select: hidden textbox for selections ("index,only|toggle|none")
    //   opts.pick: a plain click on a mask selects it (else plain clicks go to the image)
    //   opts.paint: hidden textbox for right clicks on a mask ("index")
    //   opts.merge: hidden textbox for Shift+clicks on a mask ("index"), instead of add/remove
    const setupHover = (imageSel, dataSel, opts) => {
        const c = document.querySelector(imageSel);
        const dataEl = document.querySelector(dataSel + ' .hover-data');
        if (!c) return;

        if (!c.dataset.hoverSetup) {
            c.dataset.hoverSetup = "true";
            c.style.position = 'relative';
            const overlay = document.createElement('canvas');
            overlay.style.cssText = 'position:absolute;pointer-events:none;z-index:10000;display:none;';
            const label = document.createElement('div');
            label.className = 'hover-label';
            c.appendChild(overlay);
            c.appendChild(label);
            // The masks, below the hover highlight
            const layer = document.createElement('canvas');
            layer.className = 'mask-layer';
            layer.style.cssText = 'position:absolute;left:0;top:0;pointer-events:none;z-index:1;display:none;transform-origin:0 0;';
            c.appendChild(layer);
            c._hover = { overlay, label, layer, current: '', map: null, masks: null };

            // A dense parts image needs one ID per whole object, plus selected children.
            // Use the same visibility rule for painting and hit testing.
            const showBadge = idx => {
                if (c._hover.hideIDs) return false;
                const h = c._hover;
                if (!h.masks) return true;
                return !/^\\d+-\\d+ /.test(h.labels[idx - 1] || '') || h.masks[idx - 1]?.[3];
            };
            // Draw the masks, their numbers and the click points. Selected masks are colored, others gray.
            c._paint = () => {
                const h = c._hover;
                h.painted = !!(h.map && h.masks);
                if (!h.painted) return;
                const { w, h: height, owner } = h.map;
                if (layer.width !== w || layer.height !== height) { layer.width = w; layer.height = height; }
                const ctx = layer.getContext('2d');
                // One RGBA color per mask, as a little-endian 32-bit number; 0 = no mask
                const colors = new Uint32Array(h.masks.length + 1);
                h.masks.forEach(([r, g, b, on], i) => {
                    colors[i + 1] = on ? ((128 << 24) | (b << 16) | (g << 8) | r) >>> 0 : 0x26808080;
                });
                const out = ctx.createImageData(w, height);
                const px = new Uint32Array(out.data.buffer);
                for (let i = 0; i < px.length; i++) px[i] = colors[owner[i]];
                ctx.putImageData(out, 0, 0);

                // Numbers and points are in image pixels
                const s = w / h.width;
                ctx.save();
                ctx.scale(s, s);
                ctx.font = `${h.font}px Arial, sans-serif`;
                ctx.textAlign = 'center';
                ctx.textBaseline = 'middle';
                for (const [x0, y0, x1, y1, idx] of h.badges) {
                    if (!showBadge(idx)) continue;
                    const m = h.masks[idx - 1];
                    if (!m) continue;
                    ctx.fillStyle = 'black';
                    ctx.fillRect(x0, y0, x1 - x0, y1 - y0);
                    ctx.lineWidth = 2;
                    ctx.strokeStyle = m[3] ? `rgb(${m[0]},${m[1]},${m[2]})` : 'rgb(128,128,128)';
                    ctx.strokeRect(x0 + 1, y0 + 1, x1 - x0 - 2, y1 - y0 - 2);
                    ctx.fillStyle = m[3] ? 'white' : 'rgb(150,150,150)';
                    ctx.fillText((h.labels[idx - 1] || '').split(' ')[0].replace(/^#/, ''), (x0 + x1) / 2, (y0 + y1) / 2 + h.font * 0.06);
                }
                const r = Math.max(5, Math.floor(h.width / 300));
                ctx.textAlign = 'left';
                ctx.textBaseline = 'bottom';
                for (const [x, y, include, number] of h.points) {
                    ctx.beginPath();
                    ctx.arc(x, y, r, 0, 2 * Math.PI);
                    ctx.fillStyle = include ? '#00ff00' : '#ff0000';
                    ctx.fill();
                    ctx.lineWidth = 1 / s;
                    ctx.strokeStyle = 'white';
                    ctx.stroke();
                    ctx.lineWidth = 4;
                    ctx.strokeStyle = 'black';
                    ctx.strokeText(number, x + r + 1, y - r - 1);
                    ctx.fillStyle = 'white';
                    ctx.fillText(number, x + r + 1, y - r - 1);
                }
                ctx.restore();
            };

            // Show a selection at once; the server's answer then replaces it (data-stamp)
            c._preselect = (idx, mode) => {
                const masks = c._hover.masks;
                if (!masks || !masks[idx - 1]) return;
                if (mode === 'only') masks.forEach((m, i) => { m[3] = i === idx - 1 ? 1 : 0; });
                else masks[idx - 1][3] ^= 1;
                c._paint();
            };

            // Keep the masks on the photo on every frame: zooming is animated
            let placed = '';
            const follow = () => {
                requestAnimationFrame(follow);
                const img = c.querySelector('img');
                // Not while a new photo is loading: the masks would be on the old one
                const show = c._hover.painted && img && img.complete && img.offsetWidth > 0;
                let place = '';
                if (show) {
                    const r = img.getBoundingClientRect(), cr = c.getBoundingClientRect();
                    const x = r.left - cr.left - c.clientLeft, y = r.top - cr.top - c.clientTop;
                    place = `translate(${x}px, ${y}px) scale(${r.width / layer.width}, ${r.height / layer.height})`;
                }
                if (place === placed) return;
                placed = place;
                layer.style.display = show ? 'block' : 'none';
                if (show) layer.style.transform = place;
            };
            follow();

            // Dim everything except mask `idx` (1-based) and optionally ring a point (image pixels)
            c._highlight = (idx, point) => {
                const h = c._hover, img = c.querySelector('img');
                if (!h.map || !img || !idx) return c._unhighlight();
                // Follow the image, including zoom and pan
                const r = img.getBoundingClientRect(), cr = c.getBoundingClientRect();
                overlay.style.left = (r.left - cr.left) + 'px';
                overlay.style.top = (r.top - cr.top) + 'px';
                overlay.style.width = r.width + 'px';
                overlay.style.height = r.height + 'px';
                const key = idx + ':' + (point ? point.join(',') : '');
                if (key !== h.current) {
                    h.current = key;
                    const ctx = overlay.getContext('2d');
                    const out = ctx.createImageData(h.map.w, h.map.h);
                    // Black at low opacity outside the mask; RGB stays 0
                    for (let i = 0; i < h.map.owner.length; i++) {
                        if (h.map.owner[i] !== idx) out.data[i * 4 + 3] = 90;
                    }
                    ctx.putImageData(out, 0, 0);
                    if (point && img.naturalWidth) {
                        ctx.beginPath();
                        ctx.arc(point[0] * h.map.w / img.naturalWidth, point[1] * h.map.h / img.naturalHeight,
                                Math.max(6, h.map.w / 70), 0, 2 * Math.PI);
                        ctx.lineWidth = Math.max(2, h.map.w / 400);
                        ctx.strokeStyle = '#ffeb3b';
                        ctx.stroke();
                    }
                    label.textContent = h.labels[idx - 1] || '';
                }
                overlay.style.display = 'block';
                label.style.display = 'block';
                c._hover.shown = idx;
            };
            c._unhighlight = () => {
                clearTimeout(c._hover.timer);
                c._hover.wanted = 0;
                overlay.style.display = 'none';
                label.style.display = 'none';
                c._hover.current = '';
                c._hover.shown = 0;
            };
            // Mouse hover: a mask lights up only after the mouse rests on it for HOVER_DELAY ms,
            // so sweeping across the image doesn't flicker. Leaving it hides it at once.
            const HOVER_DELAY = 250;
            const hoverTo = (idx) => {
                const h = c._hover;
                if (idx && idx === h.shown) return c._highlight(idx); // keep it aligned while zooming
                if (idx === h.wanted) return; // already waiting for this one
                if (h.shown) c._unhighlight();
                clearTimeout(h.timer);
                h.wanted = idx;
                if (idx) h.timer = setTimeout(() => { if (h.wanted === idx) c._highlight(idx); }, HOVER_DELAY);
            };

            c.addEventListener('mouseleave', () => c._unhighlight());
            c.addEventListener('wheel', () => c._unhighlight());
            // The mask number drawn under the mouse: [x0, y0, x1, y1, 1-based mask index] or undefined
            const badgeAt = (e) => {
                const img = c.querySelector('img');
                if (!img || !img.naturalWidth || !c._hover.badges) return undefined;
                const r = img.getBoundingClientRect();
                const x = (e.clientX - r.left) / r.width * img.naturalWidth;
                const y = (e.clientY - r.top) / r.height * img.naturalHeight;
                // Later numbers are drawn on top
                return [...c._hover.badges].reverse().find(b => showBadge(b[4]) && x >= b[0] && x <= b[2] && y >= b[1] && y <= b[3]);
            };

            c.addEventListener('mousemove', (e) => {
                const h = c._hover, img = c.querySelector('img');
                const badge = badgeAt(e);
                c.style.cursor = badge ? 'pointer' : '';
                if (!h.map || !img) return c._unhighlight();
                hoverTo(badge ? badge[4] : ownerAt(e));
            });

            // The mask shown under the mouse (1-based index), 0 for none
            const ownerAt = (e) => {
                const h = c._hover, img = c.querySelector('img');
                if (!h.map || !img) return 0;
                const r = img.getBoundingClientRect();
                const fx = (e.clientX - r.left) / r.width, fy = (e.clientY - r.top) / r.height;
                if (fx < 0 || fx >= 1 || fy < 0 || fy >= 1) return 0;
                return h.map.owner[Math.floor(fy * h.map.h) * h.map.w + Math.floor(fx * h.map.w)];
            };

            // Clicking a mask number selects that mask (Ctrl/Shift/Cmd: add or remove it),
            // and Ctrl/Cmd+click on a mask adds or removes it, instead of refining.
            // With opts.pick a plain click on a mask selects it, and one beside the masks clears.
            // Capture phase, so the image never sees the click.
            c.addEventListener('click', (e) => {
                const badge = badgeAt(e);
                const modifier = e.ctrlKey || e.metaKey;
                if (!badge && !modifier && !opts.pick) return;
                e.preventDefault();
                e.stopPropagation();
                const idx = badge ? badge[4] : ownerAt(e);
                if (opts.merge && e.shiftKey && !modifier) {
                    if (idx) sendToServer(opts.merge, `${idx}`);
                    return;
                }
                const toggle = modifier || e.shiftKey;
                if (idx) {
                    const mode = toggle ? 'toggle' : (badge || opts.pick ? 'only' : 'toggle');
                    c._preselect(idx, mode);
                    sendToServer(opts.select, `${idx},${mode}`);
                }
                else if (opts.pick && !toggle) sendToServer(opts.select, '0,none');
            }, true);
            c.addEventListener('contextmenu', (e) => {
                const badge = badgeAt(e);
                const idx = badge ? badge[4] : (opts.paint ? ownerAt(e) : 0);
                if (!badge && !(opts.paint && idx)) return;
                e.preventDefault();
                e.stopPropagation();
                if (opts.paint && idx) sendToServer(opts.paint, `${idx}`);
            }, true);
        }

        c._hover.badges = dataEl ? JSON.parse(dataEl.dataset.badges || '[]') : [];
        // Read the label texts on every update: renumbering or relabeling changes them
        // while the mask map stays the same
        const labelsJson = dataEl ? (dataEl.dataset.labels || '[]') : '[]';
        if (labelsJson !== c._hover.labelsJson) {
            c._hover.labelsJson = labelsJson;
            c._hover.labels = JSON.parse(labelsJson);
            c._hover.current = ''; // redraw the shown label
        }

        // New masks to draw. The map they belong to may still have to load, see below
        const stamp = dataEl ? (dataEl.dataset.stamp || '') : '';
        const newDrawing = stamp !== c._hover.stamp;
        if (newDrawing) {
            c._hover.stamp = stamp;
            c._hover.masks = stamp ? JSON.parse(dataEl.dataset.masks) : null;
            c._hover.points = stamp ? JSON.parse(dataEl.dataset.points) : [];
            c._hover.width = stamp ? +dataEl.dataset.width : 0;
            c._hover.font = stamp ? +dataEl.dataset.font : 0;
        }

        // Zoom to the mask the server asks for (arrow keys), once per request
        const focus = dataEl ? dataEl.dataset.focus : '';
        if (focus && focus !== c._hover.focus && c._zoomTo) {
            c._hover.focus = focus;
            const box = focus.split(',').slice(0, 4).map(Number);
            const apply = () => { c._zoomTo(box); c._unhighlight(); };
            // The new image may still be loading
            setTimeout(() => {
                const img = c.querySelector('img');
                if (img && !img.complete) img.addEventListener('load', apply, { once: true });
                else apply();
            }, 0);
        }

        // Load a new map when the server sends one
        const src = dataEl ? dataEl.dataset.map : '';
        if (src === c._hover.src) {
            if (newDrawing && c._hover.map) c._paint();
            return;
        }
        c._hover.src = src;
        c._hover.map = null;
        c._hover.current = '';
        // What is drawn stays until the new map is there, so nothing flickers
        if (!src || !c._hover.masks) c._paint();
        if (!src) return;
        const im = new Image();
        im.onload = () => {
            if (c._hover.src !== src) return; // a newer map arrived meanwhile
            const cv = document.createElement('canvas');
            cv.width = im.width; cv.height = im.height;
            const ctx = cv.getContext('2d');
            ctx.drawImage(im, 0, 0);
            const px = ctx.getImageData(0, 0, im.width, im.height).data;
            const owner = new Uint16Array(im.width * im.height);
            for (let i = 0; i < owner.length; i++) owner[i] = px[i * 4] + 256 * px[i * 4 + 1];
            c._hover.overlay.width = im.width;
            c._hover.overlay.height = im.height;
            c._hover.map = { w: im.width, h: im.height, owner };
            c._paint();
        };
        im.src = src;
    };

    // Send a value to the server through a hidden textbox (its .change event).
    // The timestamp makes repeating the same action a new value.
    const sendToServer = (id, value) => {
        const box = document.querySelector(`#${id} textarea, #${id} input`);
        if (!box) return;
        box.value = `${value},${Date.now()}`;
        box.dispatchEvent(new Event('input', { bubbles: true }));
    };

    // Click history: hovering a row highlights its mask and point, its buttons edit the click
    const setupHistory = () => {
        const panel = document.querySelector('#click-history');
        if (!panel) return;
        // Show the newest clicks and operations after each update
        panel.querySelectorAll('.click-history, .op-history').forEach(list => {
            if (list.dataset.scrolled) return;
            list.dataset.scrolled = "true";
            list.scrollTop = list.scrollHeight;
        });
        if (panel.dataset.historySetup) return;
        panel.dataset.historySetup = "true";
        const image = () => document.querySelector('#refine_image');
        panel.addEventListener('mouseover', (e) => {
            const row = e.target.closest('.ch-row'), c = image();
            if (row && c && c._highlight) c._highlight(+row.dataset.owner, [+row.dataset.x, +row.dataset.y]);
        });
        panel.addEventListener('mouseleave', () => {
            const c = image();
            if (c && c._unhighlight) c._unhighlight();
        });
        panel.addEventListener('click', (e) => {
            const btn = e.target.closest('button[data-action]');
            if (!btn) return;
            sendToServer('editor-history-action', `${btn.dataset.action},${btn.closest('.ch-row, .op-row').dataset.index}`);
        });
    };

    // Merge history (labels page): hovering a row highlights the merged mask
    const setupMergeHistory = () => {
        const panel = document.querySelector('#merge-history');
        if (!panel) return;
        const list = panel.querySelector('.click-history');
        if (list && !list.dataset.scrolled) {
            list.dataset.scrolled = "true";
            list.scrollTop = list.scrollHeight;
        }
        if (panel.dataset.historySetup) return;
        panel.dataset.historySetup = "true";
        const image = () => document.querySelector('#label_image');
        panel.addEventListener('mouseover', (e) => {
            const row = e.target.closest('.ch-row'), c = image();
            if (row && c && c._highlight && +row.dataset.owner) c._highlight(+row.dataset.owner);
        });
        panel.addEventListener('mouseleave', () => {
            const c = image();
            if (c && c._unhighlight) c._unhighlight();
        });
        panel.addEventListener('click', (e) => {
            if (!e.target.closest('button[data-action="undo"]')) return;
            const btn = document.querySelector('#labels-undo-merge-btn');
            if (btn) btn.click();
        });
    };

    // Label palette: a click sets the label of the selected masks
    // Labels page: label buttons relabel the selection, class rows select their masks
    const setupPalette = () => {
        const panel = document.querySelector('#labels-palette');
        if (panel && !panel.dataset.paletteSetup) {
            panel.dataset.paletteSetup = "true";
            panel.addEventListener('click', (e) => {
                const chip = e.target.closest('.lp-chip');
                if (chip) sendToServer('labels-set', chip.dataset.index);
            });
        }
        const classes = document.querySelector('#labels-classes');
        if (classes && !classes.dataset.classesSetup) {
            classes.dataset.classesSetup = "true";
            classes.addEventListener('click', (e) => {
                const row = e.target.closest('tr[data-index]');
                if (row && +row.dataset.index >= 0) sendToServer('labels-class', row.dataset.index);
            });
        }
    };

    // Editor right click: refine with the opposite of the click mode.
    // Gradio only reports left clicks, so the point goes to the server through a hidden textbox.
    const setupRightClick = () => {
        const c = document.querySelector('#refine_image');
        const box = document.querySelector('#editor-right-click textarea, #editor-right-click input');
        if (!c || !box || c.dataset.rightClickSetup) return;
        c.dataset.rightClickSetup = "true";
        c.addEventListener('contextmenu', (e) => {
            const img = c.querySelector('img');
            if (!img || !img.naturalWidth) return;
            const r = img.getBoundingClientRect();
            const fx = (e.clientX - r.left) / r.width, fy = (e.clientY - r.top) / r.height;
            if (fx < 0 || fx >= 1 || fy < 0 || fy >= 1) return;
            e.preventDefault();
            sendToServer('editor-right-click', `${Math.floor(fx * img.naturalWidth)},${Math.floor(fy * img.naturalHeight)}`);
        });
    };

    // Shortcuts, unless typing in a text field:
    //   Ctrl+Z (Cmd+Z): the visible undo button (last operation; on the input page the last click)
    //   Delete: delete the selected masks, editor or labels page (asks for confirmation)
    //   Left / Right: select the previous / next mask (editor, labels page) and zoom to it
    //   1-9 (labels page): set the label of the selected masks (one selected: then move to the next)
    //   M (labels page): merge the selected masks into one instance
    if (!window.__editorShortcuts) {
        window.__editorShortcuts = true;
        const visible = (selector) => [...document.querySelectorAll(selector)].find(b => b.offsetParent !== null);
        // Typing in a field (checkboxes, radios and buttons don't count)
        const typing = (t) => t && (t.isContentEditable || ['TEXTAREA', 'SELECT'].includes(t.tagName) ||
            (t.tagName === 'INPUT' && !['checkbox', 'radio', 'button', 'submit'].includes(t.type)));
        // Capture phase, so focused tabs or radios don't use the arrows first
        window.addEventListener('keydown', (e) => {
            if (typing(e.target) || e.ctrlKey || e.metaKey || e.altKey || e.shiftKey) return;
            const labels = visible('#label_image');
            if (!labels && !visible('#refine_image')) return;
            // 1-9 on the labels page: set the selected masks to that label
            if (labels && e.key.toLowerCase() === 'm') {
                e.preventDefault();
                e.stopPropagation();
                const btn = visible('#labels-merge-btn');
                if (btn && !e.repeat) btn.click();
                return;
            }
            if (labels && /^[1-9]$/.test(e.key)) {
                e.preventDefault();
                e.stopPropagation();
                if (!e.repeat) sendToServer('labels-set', `${+e.key - 1}`);
                return;
            }
            if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft') return;
            e.preventDefault();
            // One step per press: held-key repeats would race the server's selection update
            if (e.repeat) return;
            e.stopPropagation();
            sendToServer(labels ? 'labels-select' : 'editor-number-click', `0,${e.key === 'ArrowRight' ? 'next' : 'prev'}`);
        }, true);
        document.addEventListener('keydown', (e) => {
            if (typing(e.target)) return;
            let btn = null;
            if ((e.ctrlKey || e.metaKey) && !e.shiftKey && !e.altKey && e.key.toLowerCase() === 'z') {
                btn = visible('.undo-click-btn');
            } else if (e.key === 'Delete' && !e.ctrlKey && !e.metaKey && !e.altKey) {
                btn = visible('#delete-selected-btn') || visible('#labels-delete-btn');
            }
            if (!btn) return;
            e.preventDefault();
            btn.click();
        });
    }

    // Observer
    const observer = new MutationObserver(() => {
        setupCrosshair();
        setupZoom();
        setupHover('#refine_image', '#editor-hover-data', { select: 'editor-number-click' });
        setupHover('#label_image', '#labels-hover-data', { select: 'labels-select', pick: true, paint: 'labels-paint', merge: 'labels-merge' });
        setupRightClick();
        setupHistory();
        setupMergeHistory();
        setupPalette();
    });
    observer.observe(document.body, { childList: true, subtree: true });
    
    setupCrosshair();
    setupZoom();
    setupHover('#refine_image', '#editor-hover-data', { select: 'editor-number-click' });
    setupHover('#label_image', '#labels-hover-data', { select: 'labels-select', pick: true, paint: 'labels-paint', merge: 'labels-merge' });
    setupRightClick();
    setupHistory();
    setupMergeHistory();
    setupPalette();
}
"""

# Load the workspace additions alongside the original Gradio theme and interaction code.
_ui_assets = Path(__file__).resolve().parent / "assets"
custom_css += (_ui_assets / "workspace.css").read_text(encoding="utf-8")
workspace_js = (_ui_assets / "workspace.js").read_text(encoding="utf-8")

with gr.Blocks(title=APP_NAME, fill_width=True) as demo:

    
    # State Variables
    st_boxes = gr.State([])
    st_labels = gr.State([])
    st_selected_box_index = gr.State(None) # Track selected box for deletion
    
    st_clean_input_image = gr.State(None) # Store original uploaded image
    st_pending_point = gr.State(None) # Store first point of box click
    st_crop_box = gr.State(None) # Store crop box [x1, y1, x2, y2]
    st_points = gr.State([]) # Point prompts [x, y, label, class_name]
    
    # Hidden status box for messages
    status_box = gr.Textbox(visible=False)
    
    with gr.Column(elem_id="col-container"):
        gr.HTML(header_html(), elem_id="main-title")
        
        with gr.Tabs(elem_classes=["main-tabs"], selected=3 if ARGS.open_project else 0) as tabs:
            # --- SCREEN 0: SETUP ---
            with gr.TabItem("Setup", id=0, elem_id="setup-screen") as setup_screen:
                with gr.Tabs(elem_id="setup-tabs") as setup_tabs:
                    with gr.TabItem("New Project", id="new"):
                        load_last_btn = gr.Button("Load Last Project", variant="secondary", interactive=False,
                                                  elem_id="load-last-project-btn", size="sm")
                        with gr.Row(elem_id="source-files"):
                            with gr.Column(min_width=245):
                                upload_files = gr.File(label="Image folder", file_count="directory",
                                                       file_types=["image"], height=200)
                            with gr.Column(min_width=245):
                                single_image_input = gr.Image(
                                    label="Single image", sources=["upload", "webcam", "clipboard"],
                                    type="filepath", height=200)
                        with gr.Row(equal_height=True, elem_id="new-project-action"):
                            new_project_name = gr.Textbox(label="Project name", placeholder="Optional", min_width=170)
                            start_btn = gr.Button("Start Annotation", variant="primary", interactive=False, min_width=150)
                        if EXAMPLE_IMAGES:
                            with gr.Accordion("Example images", open=False):
                                gr.Examples(examples=EXAMPLE_IMAGES, inputs=single_image_input)

                    with gr.TabItem("Nanobanana Import", id="native", elem_id="native-import"):
                        gr.Markdown("### Import editable masks\n"
                                    "Use the original photo and its Nano Banana parts-level ZIP. "
                                    "The files stay local. No model or API call.")
                        with gr.Row(elem_id="import-files"):
                            native_photo = gr.File(type="filepath", file_types=["image"], label="1 · Original photo",
                                                   height=180, min_width=220, elem_id="native-photo")
                            native_zip = gr.File(type="filepath", file_types=[".zip"], label="2 · Parts-level ZIP",
                                                 height=180, min_width=220, elem_id="native-zip")
                        native_confirm = gr.Checkbox(label="Start a new project. I’ve saved any changes I want to keep.",
                                                     value=False, elem_id="native-confirm")
                        native_import = gr.Button("Import and open Editor", variant="primary", elem_id="native-open")
                        with gr.Accordion("Last import details", open=False):
                            native_report = gr.JSON(label="Masks and review flags")

                    with gr.TabItem("Save / Load", id="projects", elem_id="project-files") as project_files_tab:
                        with gr.Row(elem_id="save-load"):
                            with gr.Column(min_width=240):
                                project_name_input = gr.Textbox(label="Project name", placeholder="e.g. tray_01",
                                                                elem_id="project-name")
                                save_project_btn = gr.Button("Save Project", variant="primary")
                                gr.Markdown("Keep the JSON and its matching **_assets** folder together.")
                            with gr.Column(min_width=240):
                                project_dropdown = gr.Dropdown(label="Saved projects", choices=[], interactive=True)
                                with gr.Row():
                                    load_project_btn = gr.Button("Open Project", variant="secondary", min_width=110)
                                    refresh_projects_btn = gr.Button("Refresh", size="sm", min_width=70, scale=0)
                                with gr.Accordion("Delete projects", open=False):
                                    with gr.Row():
                                        delete_project_btn = gr.Button("Delete Project", variant="stop", size="sm")
                                        confirm_delete_btn = gr.Button("Confirm Delete", variant="stop", size="sm", visible=False)
                                        cancel_delete_btn = gr.Button("Cancel", size="sm", visible=False)
                                    with gr.Row():
                                        delete_all_btn = gr.Button("Delete ALL Projects", variant="stop", size="sm")
                                        confirm_delete_all_btn = gr.Button("Confirm Delete ALL", variant="stop", size="sm", visible=False)
                                        cancel_delete_all_btn = gr.Button("Cancel", size="sm", visible=False)
                        project_status = gr.Textbox(label="Status", interactive=False, lines=2, max_lines=5)

            # --- SCREEN 1: INPUT ---
            with gr.TabItem("Input", id=1, elem_id="input-screen") as input_screen:
                gr.Markdown("### Generate initial objects")
                
                # Navigation (Full Width)
                with gr.Row(elem_classes="nav-row"):
                    prev_btn = gr.Button("Previous", size="sm", scale=0)
                    nav_status = gr.Textbox(label="Status", show_label=False, value="0/0", interactive=False, scale=1, elem_classes="nav-status")
                    next_btn = gr.Button("Next", size="sm", scale=0)
                    prune_btn = gr.Button("🗑 Prune Image", size="sm", variant="stop", scale=0, min_width=0,
                                          elem_id="prune-image-btn")

                # Prompt Row (Full Width)
                with gr.Row():
                    txt_prompt = gr.Dropdown(label=f"Text Prompt ({TEXT_MODEL_LABEL})", choices=[], allow_custom_value=True, show_label=True, scale=4)
                    txt_class_name = gr.Dropdown(label="Class Name Override", choices=[], allow_custom_value=True, show_label=True, scale=2)
                    # Use the text prompt instead of the preset on this image only;
                    # moving to another image turns it off and the preset applies again
                    once_cb = gr.Checkbox(label="Only this time", value=False, scale=0, min_width=120,
                                          elem_id="prompt-once")
                    run_btn = gr.Button("Run Inference", variant="primary", scale=1)
                    input_low_memory = gr.Checkbox(label="Low memory", value=False, visible=SAM3_MODE_CONTROLS, scale=0, min_width=105)
                    input_tiled = gr.Checkbox(label="Tiled inference", value=False, visible=SAM3_MODE_CONTROLS, scale=0, min_width=105)

                # Presets (Full Width)
                preset_dropdown = gr.Dropdown(
                    label="Preset (runs all of its prompts at once, replaces the Text Prompt)",
                    choices=[("None", "")],
                    value="",
                    interactive=True
                )
                with gr.Accordion("Edit Presets", open=False):
                    preset_name_input = gr.Textbox(label="Preset Name", placeholder="Enter a name for the preset")
                    preset_table = gr.Dataframe(
                        headers=["Prompt", "Class Name (empty = same as prompt)"],
                        datatype=["str", "str"],
                        column_count=2,
                        type="array",
                        value=presets.items_to_rows([]),
                        interactive=True,
                        label="Prompts",
                        wrap=True,
                        column_widths=["50%", "50%"]
                    )
                    with gr.Row():
                        save_preset_btn = gr.Button("Save Preset", variant="primary", size="sm")
                        delete_preset_btn = gr.Button("Delete Preset", variant="stop", size="sm")

                with gr.Row():
                    # Left Column: Image
                    with gr.Column(scale=3):
                        img_input = gr.Image(
                            label="Current Image (Click 2 Corners for a Box, 1 Click for a Point)", 
                            type="pil", 
                            interactive=True,
                            elem_id="input_image",
                            elem_classes="zoom-image"
                        )
                    
                    # Right Column: Controls
                    with gr.Column(scale=1):
                        # Box Controls (Top Right)
                        with gr.Group():
                            # gr.Markdown("### Box Controls") # Removed header
                            click_effect = gr.Radio(["Crop Initial Image", "Include Area", "Exclude Area", *POINT_EFFECTS], value="Include Area", label="Click Effect")
                            point_label = gr.Dropdown(
                                label="Point Label (class of the next points)",
                                choices=[], value="", allow_custom_value=True, interactive=True, visible=False
                            )
                            undo_click_btn = gr.Button("Undo Click", variant="secondary", size="sm", elem_classes="undo-click-btn")
                        
                        # Crop List
                        crop_list_display = gr.Dataframe(
                            headers=["Del", "x1", "y1", "x2", "y2"],
                            datatype=["bool", "number", "number", "number", "number"],
                            column_count=5,
                            interactive=True,
                            label="Crop Area (Model runs at 1024x1024)",
                            wrap=True,
                            elem_classes="box-list-df"
                        )

                        # Box List (Moved here)
                        gr.Markdown("")
                        # [Delete?, Type, x1, y1, x2, y2]
                        box_list_display = gr.Dataframe(
                            headers=["Del", "Type", "x1", "y1", "x2", "y2"], 
                            datatype=["bool", "str", "number", "number", "number", "number"],
                            column_count=6,
                            interactive=True,
                            label="Added Boxes",
                            wrap=True,
                            elem_classes="box-list-df"
                        )
                        delete_box_btn = gr.Button("Delete Checked Boxes", variant="stop", size="sm")

            # --- SCREEN 3: EDITOR ---
            with gr.TabItem("Editor", id=3, elem_id="editor-screen") as editor_screen:
                with gr.Row(elem_id="editor-header"):
                    editor_img_counter = gr.Markdown("Image 0/0", elem_id="editor-img-counter")
                    with gr.Row(elem_id="editor-header-actions"):
                        refresh_editor_btn = gr.Button("Refresh", elem_id="refresh-editor-btn", size="sm", scale=0, min_width=0)
                        generate_more_btn = gr.Button("Generate More", size="sm", min_width=0, visible=not ARGS.offline_editor)
                        editor_low_memory = gr.Checkbox(label="Low memory", value=False, visible=SAM3_MODE_CONTROLS, scale=0, min_width=105)
                        editor_tiled = gr.Checkbox(label="Tiled inference", value=False, visible=SAM3_MODE_CONTROLS, scale=0, min_width=105)
                        refine_masks_btn = gr.Button("Refine Masks", size="sm", min_width=0,
                                                     elem_id="refine-masks-btn", visible=not ARGS.offline_editor)
                        editor_save_as = gr.Button("Save as…", size="sm", min_width=0, elem_id="save-as-btn")
                        finish_save_btn = gr.Button("Save", size="sm", variant="primary", min_width=0, elem_id="editor-save")
                        finish_img_btn = gr.Button("Finish & Next ▶", size="sm", min_width=0, elem_id="editor-next")

                with gr.Row(elem_id="editor-workspace"):
                    with gr.Column(scale=3, min_width=0, elem_id="editor-canvas"):
                        refine_image = gr.Image(
                            label="Mask editor", show_label=False,
                            type="pil",
                            interactive=False,
                            elem_id="refine_image",
                            elem_classes="zoom-image",
                            # Only used for the "small bits" preview; else the photo is sent as a file.
                            # JPEG encodes ~50x faster than the default WebP
                            format="jpeg"
                        )
                        # Masks to draw over the photo, and the hover map (hidden, read by the page script)
                        hover_data = gr.HTML(elem_id="editor-hover-data")
                        # Written by the page script as "...,timestamp" (hidden)
                        right_click_data = gr.Textbox(elem_id="editor-right-click", container=False, show_label=False)
                        history_action = gr.Textbox(elem_id="editor-history-action", container=False, show_label=False)
                        number_click = gr.Textbox(elem_id="editor-number-click", container=False, show_label=False)
                        # The answer to a confirmation popup, filled in by the button's js (hidden)
                        confirmed = gr.Textbox(elem_id="editor-confirmed", container=False, show_label=False)
                        gr.HTML("""
                            <div class="canvas-tools" aria-label="Canvas controls">
                              <button type="button" data-view="prev" aria-label="Previous mask" title="Previous mask (←)">←</button>
                              <button type="button" data-view="next" aria-label="Next mask" title="Next mask (→)">→</button>
                              <button type="button" data-view="fit" title="Show the entire photo">Fit</button>
                              <button type="button" data-view="ids" title="Show or hide mask numbers" aria-pressed="true">IDs</button>
                              <span id="active-mask" role="status">Choose a mask</span>
                            </div>""", elem_id="canvas-toolbar")
                        native_editor_review = gr.Markdown(elem_id="native-review")
                        # Class counts and area ranking, folded away until wanted
                        with gr.Accordion("Stats: masks per class, area ranking", open=False, elem_id="stats-accordion"):
                            stats = gr.HTML(elem_id="mask-stats")

                    with gr.Column(scale=1, min_width=0, elem_id="editor-side"):
                        with gr.Row(elem_id="click-mode-row", equal_height=True):
                            click_mode = gr.Radio(([] if ARGS.offline_editor else [("+ Include SAM", "Include (Green)"), ("− Exclude SAM", "Exclude (Red)")]) + [("Brush +", "Brush Include"), ("Brush −", "Brush Exclude")], value="Brush Include" if ARGS.offline_editor or controller.store.import_review else "Include (Green)", show_label=False, container=False, interactive=True, elem_id="click-mode", elem_classes="horizontal-radio", scale=1)
                            undo_btn = gr.Button("↶ Undo", variant="secondary", size="sm", scale=0, min_width=0,
                                                 elem_id="editor-undo-btn", elem_classes="undo-click-btn")

                        with gr.Group(elem_id="mask-panel"):
                            gr.HTML("""
                                <div class="mask-heading"><strong>Masks</strong>
                                  <span id="selection-count" role="status"></span>
                                </div>
                                <input id="mask-search" type="search" autocomplete="off" aria-label="Filter masks"
                                       placeholder="Find an ID or class, e.g. 1-2">
                                <div class="mask-hint">Click a name to focus. Tick boxes to combine.</div>
                                <div id="mask-not-found" hidden>No matching masks. Clear the filter to see all.</div>
                                """, elem_id="mask-tools")
                            mask_list = gr.CheckboxGroup(
                                choices=[],
                                value=[],
                                interactive=True,
                                show_label=False,
                                container=False,
                                elem_id="mask-list"
                            )
                            with gr.Row(elem_classes="selection-actions"):
                                select_all_btn = gr.Button("Select All", size="sm", min_width=0)
                                deselect_all_btn = gr.Button("Deselect All", size="sm", min_width=0)
                            with gr.Row(elem_classes="selection-actions"):
                                revert_btn = gr.Button("Revert Selected", size="sm", min_width=0)
                                delete_btn = gr.Button("Delete Selected", size="sm", variant="stop", min_width=0,
                                                       elem_id="delete-selected-btn")

                        with gr.Accordion("Select by class · Cleanup", open=False, elem_id="selection-options"):
                            gr.Markdown("Select by class", elem_classes="panel-title")
                            # Ticking a class adds its masks to the selection, unticking removes them
                            class_select = gr.CheckboxGroup(choices=[], value=[], interactive=True, show_label=False,
                                                            container=False, elem_id="class-select")
                            with gr.Row(elem_classes="mask-tool-row", equal_height=True):
                                score_slider = gr.Slider(0, 1, value=0.5, step=0.05, label="Confidence (0~1)",
                                                         scale=3, min_width=0)
                                select_score_btn = gr.Button("Select low confs", size="sm", variant="secondary",
                                                             scale=1, min_width=0)
                            with gr.Row(elem_classes="mask-tool-row", equal_height=True):
                                iou_slider = gr.Slider(0.3, 1, value=0.8, step=0.05, label="Duplicate IoU ≥",
                                                       scale=3, min_width=0)
                                select_dupes_btn = gr.Button("Select dupes", size="sm", variant="secondary",
                                                             scale=1, min_width=0)
                            # Moving the slider shows a sample square of that size and the bits that would go
                            with gr.Row(elem_classes="mask-tool-row", equal_height=True):
                                small_slider = gr.Slider(0, 5000, value=0, step=5, label="Small bits < px",
                                                         scale=3, min_width=0, elem_id="small-bits-slider")
                                remove_small_btn = gr.Button("Remove", size="sm", variant="secondary",
                                                             scale=1, min_width=0, elem_id="remove-small-btn")

                        with gr.Accordion("Model tools", open=False, visible=not ARGS.offline_editor):
                            with gr.Row(equal_height=True):
                                find_similar_btn = gr.Button("Find Similar", size="sm", min_width=0, elem_id="find-similar-btn")
                                find_similar_neg = gr.Checkbox(label="Deleted = not this", value=True,
                                                               container=False, min_width=0, elem_id="find-similar-neg")
                            recut_btn = gr.Button("Re-cut each (paid)", size="sm", min_width=0, elem_id="recut-btn")
                            split_btn = gr.Button("Split into objects (paid)", size="sm", min_width=0, elem_id="split-btn")

                        with gr.Group(elem_id="history-panel"):
                            gr.Markdown("History", elem_classes="panel-title")
                            history = gr.HTML(elem_id="click-history")

                        with gr.Accordion("Deleted (0)", open=False) as deleted_accordion:
                            deleted_list = gr.CheckboxGroup(
                                label="Deleted masks",
                                choices=[],
                                value=[],
                                interactive=True,
                                elem_classes="scrollable-radio"
                            )
                            restore_btn = gr.Button("Restore Checked", size="sm", variant="secondary")
                            renumber_btn = gr.Button("Renumber Masks (empties Deleted)", size="sm", variant="secondary")

                        with gr.Accordion("Nano Banana 3 key", open=False,visible=not ARGS.offline_editor):
                            # Read on page load, see key_state below
                            key_state = gr.Markdown()
                            key_input = gr.Textbox(label="Gemini API key (Google AI Studio)", type="password",
                                                   placeholder="Saved on this computer")
                            with gr.Row():
                                key_save_btn = gr.Button("Save key", variant="primary", size="sm", min_width=0)
                                key_delete_btn = gr.Button("Delete saved key", size="sm", min_width=0)

            # --- SCREEN 4: EXPORT ---
            with gr.TabItem("Labels", id=5, elem_id="labels-screen") as labels_screen:
                with gr.Row(elem_id="labels-header"):
                    gr.Markdown("### Fix labels")
                    labels_prev_btn = gr.Button("◀", size="sm", variant="secondary", min_width=0)
                    labels_counter = gr.Markdown("Image 0/0", elem_id="labels-counter")
                    labels_next_btn = gr.Button("▶", size="sm", variant="secondary", min_width=0)
                    with gr.Row(elem_id="labels-header-actions"):
                        labels_undo_btn = gr.Button("↶ Undo", size="sm", variant="secondary", scale=0, min_width=0,
                                                    elem_id="labels-undo-btn", elem_classes="undo-click-btn")
                        labels_generate_more_btn = gr.Button("Generate More", visible=not ARGS.offline_editor, size="sm", variant="secondary", scale=0, min_width=0)
                        labels_low_memory = gr.Checkbox(label="Low memory", value=False, visible=SAM3_MODE_CONTROLS, scale=0, min_width=105)
                        labels_tiled = gr.Checkbox(label="Tiled inference", value=False, visible=SAM3_MODE_CONTROLS, scale=0, min_width=105)
                        labels_refine_btn = gr.Button("✨ Refine Masks", size="sm", variant="secondary", scale=0, min_width=0,
                                                      elem_id="labels-refine-masks-btn", visible=not ARGS.offline_editor)
                        labels_finish_save_btn = gr.Button("Save", size="sm", variant="primary", scale=0, min_width=0)
                        labels_finish_img_btn = gr.Button("Finish & Next ▶", size="sm", variant="primary", scale=0, min_width=0)
                with gr.Row(elem_id="labels-workspace"):
                    with gr.Column(scale=3, min_width=0):
                        label_image = gr.Image(
                            label="Labels", show_label=False,
                            type="pil",
                            interactive=False,
                            elem_id="label_image",
                            elem_classes="zoom-image",
                            format="jpeg"
                        )
                        gr.Markdown("Click to select · Ctrl+click to add · Shift+click to merge · Right-click to paint · ← → to step",
                                    elem_classes="canvas-hint")
                        # Mask map for hover and clicks, and the page script's messages (hidden)
                        labels_hover = gr.HTML(elem_id="labels-hover-data")
                        labels_select = gr.Textbox(elem_id="labels-select", container=False, show_label=False)
                        labels_set = gr.Textbox(elem_id="labels-set", container=False, show_label=False)
                        labels_paint = gr.Textbox(elem_id="labels-paint", container=False, show_label=False)
                        labels_class = gr.Textbox(elem_id="labels-class", container=False, show_label=False)
                        labels_merge = gr.Textbox(elem_id="labels-merge", container=False, show_label=False)
                    with gr.Column(scale=1, min_width=0, elem_id="labels-side"):
                        with gr.Group():
                            gr.Markdown("Set label (keys 1–9)", elem_classes="panel-title")
                            labels_palette = gr.HTML(elem_id="labels-palette")
                            with gr.Row(equal_height=True):
                                labels_name = gr.Dropdown(choices=[], value=None, allow_custom_value=True,
                                                          show_label=False, container=False, scale=3,
                                                          min_width=0, elem_id="labels-name")
                                labels_set_btn = gr.Button("Set", size="sm", variant="secondary",
                                                           scale=1, min_width=0)
                        with gr.Group():
                            gr.Markdown("On this image (click to select)", elem_classes="panel-title")
                            labels_classes = gr.HTML(elem_id="labels-classes")
                        with gr.Group():
                            gr.Markdown("Masks", elem_classes="panel-title")
                            with gr.Row():
                                labels_all_btn = gr.Button("Select All", size="sm", variant="secondary", min_width=0)
                                labels_none_btn = gr.Button("Deselect All", size="sm", variant="secondary", min_width=0)
                                labels_merge_btn = gr.Button("Merge (M)", size="sm", variant="secondary", min_width=0,
                                                             elem_id="labels-merge-btn")
                                labels_delete_btn = gr.Button("Delete (Del)", size="sm", variant="stop", min_width=0,
                                                              elem_id="labels-delete-btn")
                            labels_mask_list = gr.CheckboxGroup(choices=[], value=[], interactive=True,
                                                                show_label=False, container=False,
                                                                elem_id="labels-mask-list")
                        with gr.Group(elem_id="merge-history-panel"):
                            with gr.Row(equal_height=True):
                                gr.Markdown("Merge history", elem_classes="panel-title")
                                labels_undo_merge_btn = gr.Button("Undo Merge", size="sm", variant="secondary",
                                                                  scale=0, min_width=0, elem_id="labels-undo-merge-btn")
                            labels_merge_history = gr.HTML(elem_id="merge-history")

            with gr.TabItem("parts-level mode", id=6, elem_id="parts-screen"):
                from src.sam3_annotation_tool.parts_level import panel
                panel(gr, allow_paid=not ARGS.offline_editor)

            with gr.TabItem("Export", id=4, elem_id="export-screen") as export_screen:
                gr.Markdown("### Export data")
                with gr.Row():
                    with gr.Column():
                        # Project State Display
                        export_status_display = gr.JSON(label="Ready for Export", value={})
                        
                        gr.Markdown("### Labels\nEdit **Export Label** to rename a class. Classes with the same label are exported as one.")
                        label_table = gr.Dataframe(
                            headers=["Class (from prompts)", "Objects", "Export Label"],
                            datatype=["str", "number", "str"],
                            column_count=3,
                            type="array",
                            static_columns=[0, 1],
                            interactive=True,
                            label="Export Labels",
                            wrap=True
                        )

                        with gr.Row():
                            txt_output_dir = gr.Textbox(label="Output Folder", value="output", scale=3)
                            export_type = gr.Dropdown(label="Export Type", choices=["YOLO", "COCO (Not supported yet)"], value="YOLO", scale=1)

                        with gr.Row(equal_height=True):
                            export_formats = gr.CheckboxGroup(
                                label="Export (with both, each goes to its own folder: mask/, bbox/)",
                                choices=EXPORT_FORMAT_CHOICES, value=["mask"], interactive=True, scale=3
                            )
                            export_all = gr.Checkbox(label="Select All", value=False, scale=1, min_width=120)

                        gr.Markdown("⚠️ **Warning:** Exporting will delete the current contents in the output directory before saving.")
                        
                        with gr.Row():
                            zip_export = gr.Checkbox(label="Zip Output", value=False, scale=0)
                            export_btn = gr.Button("Export", scale=0, min_width=150)
                            reset_btn = gr.Button("Reset Project", variant="stop", scale=0, min_width=150)
                        
                        gr.Markdown("ℹ️ **Note:** All classes in the project history will be included in `data.yaml` to ensure compatibility with tools like CVAT, make sure all labels in the CVAT project are added to the project history (prevents KeyError).")
                            
                        export_status = gr.Textbox(label="Export Status", interactive=False, elem_id="export-status", lines=5)

    # Every editor handler returns these, in this order (see editor.view)
    editor_outputs = [refine_image, hover_data, history, stats, mask_list, deleted_list, deleted_accordion, editor_img_counter,
                      class_select]
    # Handlers that only redraw the image.
    # Editor and labels updates take a fraction of a second, so they show no loading overlay
    # (show_progress="hidden"); refine clicks run SAM and show a small timer ("minimal").
    render_outputs = [refine_image, hover_data, history, stats]
    assert len(render_outputs) == editor.RENDER_LEN and len(editor_outputs) == editor.VIEW_LEN

    def native_review():
        summary=controller.store.import_review
        if not summary: return ""
        pending=len(summary.get("pending_candidate_ids",[]))
        missing=len(summary.get("empty_part_ids",[]))
        return (f"**{summary.get('parent_count', 0)} instances · {summary.get('part_count', 0)} parts**"
                f" · {summary.get('flagged_parents', 0)} flagged · {pending} unassigned · {missing} empty")

    def on_import_native(original,archive,confirmed):
        if not original or not archive or not confirmed:
            raise gr.Error("Choose both files and confirm opening a different project.")
        from src.sam3_annotation_tool.native_parts import import_project
        try:
            summary=import_project(controller,original,archive)
        except Exception as exc:
            raise gr.Error(f"Import failed: {exc}") from None
        return (gr.update(selected=3), summary, native_review(), controller.current_image,
                *editor.view([]), False, "Brush Include", "", controller.current_image,
                [], [], None, editor.image_counter(), None, [], [], "New project. Use Save to choose a name.")

    native_import.click(on_import_native,[native_photo,native_zip,native_confirm],
        [tabs, native_report, native_editor_review, st_clean_input_image, *editor_outputs, native_confirm,
         click_mode, project_name_input, img_input, st_boxes, st_labels, st_pending_point, nav_status,
         st_crop_box, crop_list_display, st_points, project_status],
        api_name="import_native_parts")
    for upload in (native_photo, native_zip):
        upload.change(lambda: False, outputs=native_confirm, show_progress="hidden")
    editor_screen.select(native_review, outputs=native_editor_review, show_progress="hidden")
    if ARGS.open_project:
        demo.load(lambda: (native_review(), *editor.view([]), controller.current_image, editor.image_counter()),
                  outputs=[native_editor_review, *editor_outputs, st_clean_input_image, nav_status])

    # --- Event Wiring ---
    
    # 1. Upload Files
    def handle_upload(files):
        # Load playlist
        img, _, _, _ = on_upload(files)
        # Enable start button if images found
        count = len(controller.project.playlist)
        if count > 0:
            return gr.update(interactive=True, value=f"Start Annotation ({count} images)")
        else:
            return gr.update(interactive=False, value="Start Annotation")

    upload_files.upload(
        fn=handle_upload,
        inputs=[upload_files],
        outputs=[start_btn]
    )
    
    def handle_single_image(file_path):
        if not file_path:
            return gr.update(interactive=False, value="Start Annotation")
        
        # Reuse on_upload logic which expects a list of paths
        img, _, _, _ = on_upload([file_path])
        
        if controller.project.playlist:
             return gr.update(interactive=True, value="Start Annotation (1 Image)")
        return gr.update(interactive=False, value="Start Annotation")

    single_image_input.change(
        fn=handle_single_image,
        inputs=[single_image_input],
        outputs=[start_btn]
    )
    
    # Project Save/Load
    def on_save_project(name):
        if not name: return "Please enter a project name."
        
        # Create saved_projects directory
        import os
        os.makedirs("saved_projects", exist_ok=True)
        
        filename = f"saved_projects/{name}.json"
        success, msg = controller.save_project(filename)
        return msg

    save_project_btn.click(
        fn=on_save_project,
        inputs=[project_name_input],
        outputs=[project_status]
    )

    def list_projects():
        import os
        if not os.path.exists("saved_projects"):
            return []
        files = [f for f in os.listdir("saved_projects") if f.endswith(".json")]
        return sorted(files)

    def on_load_project(filename):
        if not filename: return "No project selected.", gr.update(), gr.update(), None, [], [], None, "0/0", None, gr.update(), gr.update(), {}, gr.update(), gr.update(), []
        
        file_path = f"saved_projects/{filename}"
        success, msg = controller.load_project(file_path)
        
        if success:
            # Update UI state
            img = controller.current_image
            status = editor.image_counter()
            return (
                msg,
                gr.update(selected=1), # Go to Input
                gr.update(value=img, interactive=True),
                img, [], [], None, status, None, gr.update(value=[]), gr.update(value="Crop Initial Image"),
                get_export_status(),
                gr.update(choices=controller.project.prompt_history),
                gr.update(choices=controller.project.class_name_history),
                []
            )
        return msg, gr.update(), gr.update(), None, [], [], None, "0/0", None, gr.update(), gr.update(), {}, gr.update(), gr.update(), []

    load_project_btn.click(
        fn=on_load_project,
        inputs=[project_dropdown],
        outputs=[project_status, tabs, img_input, st_clean_input_image, st_boxes, st_labels, st_pending_point, nav_status, st_crop_box, crop_list_display, click_effect, export_status_display, txt_prompt, txt_class_name, st_points]
    )
    
    refresh_projects_btn.click(
        fn=lambda: gr.update(choices=list_projects()),
        inputs=[],
        outputs=[project_dropdown]
    )

    # Load Last Project: the project saved or loaded last (auto-saves count), straight to the Input tab
    load_last_btn.click(
        fn=lambda: on_load_project(last_project("saved_projects")),
        inputs=[],
        outputs=[project_status, tabs, img_input, st_clean_input_image, st_boxes, st_labels, st_pending_point, nav_status, st_crop_box, crop_list_display, click_effect, export_status_display, txt_prompt, txt_class_name, st_points]
    )

    def last_project_button():
        name = last_project("saved_projects")
        if not name: return gr.update(value="⏮ Load Last Project", interactive=False)
        return gr.update(value=f"⏮ Load Last Project ({os.path.splitext(name)[0]})", interactive=True)
    
    # Delete Project Logic
    def on_delete_click(filename):
        if not filename: return gr.update(visible=False), gr.update(visible=False), "Please select a project to delete."
        return gr.update(visible=True), gr.update(visible=True), f"Are you sure you want to delete '{filename}'? This cannot be undone."

    delete_project_btn.click(
        fn=on_delete_click,
        inputs=[project_dropdown],
        outputs=[confirm_delete_btn, cancel_delete_btn, project_status]
    )

    def on_cancel_delete():
        return gr.update(visible=False), gr.update(visible=False), "Deletion cancelled."

    cancel_delete_btn.click(
        fn=on_cancel_delete,
        inputs=[],
        outputs=[confirm_delete_btn, cancel_delete_btn, project_status]
    )

    def on_confirm_delete(filename):
        if not filename: return gr.update(visible=False), gr.update(visible=False), "No project selected.", gr.update()
        
        import os
        import shutil
        
        json_path = f"saved_projects/{filename}"
        assets_dir = f"saved_projects/{filename.replace('.json', '')}_assets"
        
        msg = []
        try:
            if os.path.exists(json_path):
                os.remove(json_path)
                msg.append(f"Deleted {filename}")
            
            if os.path.exists(assets_dir):
                shutil.rmtree(assets_dir)
                msg.append(f"Deleted assets folder")
                
            if not msg:
                return gr.update(visible=False), gr.update(visible=False), "Project files not found.", gr.update(choices=list_projects())
                
            return gr.update(visible=False), gr.update(visible=False), f"Success: {', '.join(msg)}", gr.update(choices=list_projects(), value=None)
            
        except Exception as e:
            return gr.update(visible=False), gr.update(visible=False), f"Error deleting project: {e}", gr.update(choices=list_projects())

    confirm_delete_btn.click(
        fn=on_confirm_delete,
        inputs=[project_dropdown],
        outputs=[confirm_delete_btn, cancel_delete_btn, project_status, project_dropdown]
    )

    # Delete All Projects Logic
    def on_delete_all_click():
        return gr.update(visible=True), gr.update(visible=True), "Are you sure you want to delete ALL projects? This cannot be undone."

    delete_all_btn.click(
        fn=on_delete_all_click,
        inputs=[],
        outputs=[confirm_delete_all_btn, cancel_delete_all_btn, project_status]
    )

    def on_cancel_delete_all():
        return gr.update(visible=False), gr.update(visible=False), "Deletion cancelled."

    cancel_delete_all_btn.click(
        fn=on_cancel_delete_all,
        inputs=[],
        outputs=[confirm_delete_all_btn, cancel_delete_all_btn, project_status]
    )

    def on_confirm_delete_all():
        import os
        import shutil
        
        folder = "saved_projects"
        if not os.path.exists(folder):
             return gr.update(visible=False), gr.update(visible=False), "No projects found.", gr.update(choices=[])
             
        try:
            # Delete all files and folders in saved_projects
            for filename in os.listdir(folder):
                file_path = os.path.join(folder, filename)
                try:
                    if os.path.isfile(file_path) or os.path.islink(file_path):
                        os.unlink(file_path)
                    elif os.path.isdir(file_path):
                        shutil.rmtree(file_path)
                except Exception as e:
                    print(f"Failed to delete {file_path}. Reason: {e}")
            
            return gr.update(visible=False), gr.update(visible=False), "All projects deleted.", gr.update(choices=[], value=None)
            
        except Exception as e:
            return gr.update(visible=False), gr.update(visible=False), f"Error deleting projects: {e}", gr.update(choices=list_projects())

    confirm_delete_all_btn.click(
        fn=on_confirm_delete_all,
        inputs=[],
        outputs=[confirm_delete_all_btn, cancel_delete_all_btn, project_status, project_dropdown]
    )
    
    # Init project list on load
    demo.load(fn=lambda: gr.update(choices=list_projects()), inputs=[], outputs=[project_dropdown])
    demo.load(fn=last_project_button, inputs=[], outputs=[load_last_btn])
    
    def start_session(project_name):
        if not controller.project.playlist:
             raise gr.Error("No images loaded.")
        
        # Initialize project path only if name provided
        if project_name:
            import os
            os.makedirs("saved_projects", exist_ok=True)
            filename = f"saved_projects/{project_name}.json"
            
            # Check if exists
            if os.path.exists(filename):
                 # Optional: Warn user? For now, just proceed (will overwrite if saved)
                 pass
                 
            controller.active_project_path = filename
            
            # Initial Save
            controller.save_project(filename)
        else:
            controller.active_project_path = None
        
        # Ensure we have the first image loaded
        if controller.current_image is None:
            print("⚠️ Current image is None, attempting to load index 0...")
            controller.load_image_at_index(0)
            
        img = controller.current_image
        if img is None:
             raise gr.Error("Failed to load first image.")
             
        status = editor.image_counter()
        
        return (
            gr.update(selected=1), # Switch to Input Tab
            gr.update(value=img, interactive=True), # img_input - Explicit update
            img, # st_clean_input_image
            [], # st_boxes
            [], # st_labels
            None, # st_pending
            status, # nav_status
            None, # st_crop_box
            gr.update(value=[]), # crop_list_display
            gr.update(value="Crop Initial Image"), # click_effect
            [] # st_points
        )

    start_btn.click(
        fn=start_session,
        inputs=[new_project_name],
        outputs=[tabs, img_input, st_clean_input_image, st_boxes, st_labels, st_pending_point, nav_status, st_crop_box, crop_list_display, click_effect, st_points]
    )
    
    # Navigation
    def on_nav_prev():
        img = controller.prev_image()
        status = editor.image_counter() if img else "0/0"
        return img, img, [], [], None, status, []

    def on_nav_next():
        img = controller.next_image()
        status = editor.image_counter() if img else "0/0"
        return img, img, [], [], None, status, []

    def on_prune_image(answer):
        """Remove the current image from the project (not from disk)."""
        if answer != "yes" or not controller.current_image_path:
            return tuple(gr.skip() for _ in range(7))
        name = os.path.basename(controller.current_image_path)
        img = controller.prune_current_image()
        controller.auto_save()
        gr.Info(f"Removed {name} from the project.")
        status = editor.image_counter() if img else "0/0"
        return gr.update(value=img), img, [], [], None, status, []

    prune_btn.click(
        fn=on_prune_image, inputs=[confirmed],
        outputs=[img_input, st_clean_input_image, st_boxes, st_labels, st_pending_point, nav_status, st_points],
        js="(_) => confirm('Remove this image and its masks from the project?\\nThe file itself is not deleted.') ? 'yes' : 'no'")

    prev_btn.click(
        fn=on_nav_prev,
        outputs=[img_input, st_clean_input_image, st_boxes, st_labels, st_pending_point, nav_status, st_points]
    )
    
    next_btn.click(
        fn=on_nav_next,
        outputs=[img_input, st_clean_input_image, st_boxes, st_labels, st_pending_point, nav_status, st_points]
    )
    
    # 2. Click on Image (Add Box)
    img_input.select(
        fn=on_input_image_select,
        inputs=[st_pending_point, st_boxes, st_labels, click_effect, st_clean_input_image, st_crop_box, st_points, point_label],
        outputs=[img_input, st_pending_point, st_boxes, st_labels, box_list_display, st_crop_box, crop_list_display, st_points]
    )
    
    # 2b. Undo Click
    undo_click_btn.click(
        fn=undo_last_click,
        inputs=[st_pending_point, st_boxes, st_labels, st_clean_input_image, st_crop_box, st_points, click_effect],
        outputs=[img_input, st_pending_point, st_boxes, st_labels, box_list_display, st_crop_box, crop_list_display, st_points]
    )
    
    # 3. Dataframe Edits
    box_list_display.change(
        fn=on_dataframe_change,
        inputs=[box_list_display, st_clean_input_image, st_crop_box, st_points],
        outputs=[img_input, st_boxes, st_labels]
    )

    crop_list_display.change(
        fn=on_crop_dataframe_change,
        inputs=[crop_list_display, st_clean_input_image, st_boxes, st_labels, st_points],
        outputs=[img_input, st_crop_box]
    )
    
    # 3b. Delete Checked
    delete_box_btn.click(
        fn=delete_checked_boxes,
        inputs=[box_list_display, st_clean_input_image, st_crop_box, st_points],
        outputs=[st_boxes, st_labels, box_list_display, img_input]
    )
    
    # 4. Run Inference (Button + Enter)
    run_inference_fn = run_inference_step1
    if SAM3_MODE_CONTROLS:
        # .input fires for a user action only, never for mirrored server updates.
        for group in ((input_low_memory, editor_low_memory, labels_low_memory),
                      (input_tiled, editor_tiled, labels_tiled)):
            for source in group:
                source.input(lambda checked: (checked, checked), inputs=source,
                             outputs=[other for other in group if other is not source],
                             queue=False, show_progress="hidden")
    
    def start_inference(img, prompt, boxes, preset, points, once=False):
        if once: preset = ""  # The text prompt replaces the preset on this image
        if img is None:
             raise gr.Error("Please upload an image.")
        if not prompt and not boxes and not preset and not points:
             raise gr.Error("Please enter a text prompt, add boxes or points, or select a preset.")
        return gr.update(value="Running Inference...", interactive=False)

    # Presets
    def preset_choices():
        return [("None", "")] + [(name, name) for name in presets.load_presets()]

    def on_preset_change(name, once=False):
        """Show the selected preset in the editor. The text prompt is only used without a preset."""
        try:
            items = presets.get_preset(name) if name else []
        except ValueError as e:
            raise gr.Error(str(e))
        return (
            name,
            presets.items_to_rows(items),
            gr.update(interactive=once or not name),
            gr.update(interactive=once or not name),
            gr.update(choices=[i.label for i in items], value=items[0].label if items else "")
        )

    def on_save_preset(name, rows):
        try:
            saved_name = presets.save_preset(name, presets.rows_to_items(rows))
        except ValueError as e:
            raise gr.Error(str(e))
        gr.Info(f"Preset '{saved_name}' saved.")
        return gr.update(choices=preset_choices(), value=saved_name)

    def on_delete_preset(name):
        if not name: raise gr.Error("Please select a preset to delete.")
        try:
            presets.delete_preset(name)
        except ValueError as e:
            raise gr.Error(str(e))
        gr.Info(f"Preset '{name}' deleted.")
        return gr.update(choices=preset_choices(), value="")

    def on_once_change(once, preset):
        """The prompt fields are usable without a preset, or with "Only this time"."""
        usable = once or not preset
        return gr.update(interactive=usable), gr.update(interactive=usable)

    once_cb.change(fn=on_once_change, inputs=[once_cb, preset_dropdown], outputs=[txt_prompt, txt_class_name])

    def on_image_changed(once, preset):
        """A new image: an "Only this time" prompt is dropped and the preset applies again."""
        if not once: return gr.skip(), gr.skip(), gr.skip()
        if preset:
            gr.Info(f"Back to preset '{preset}'.")
        return False, gr.update(value="", interactive=not preset), gr.update(value="", interactive=not preset)

    # Every image change (Previous/Next, Finish & Next, the Labels page, start, load) updates the counter
    nav_status.change(fn=on_image_changed, inputs=[once_cb, preset_dropdown],
                      outputs=[once_cb, txt_prompt, txt_class_name])

    preset_dropdown.change(
        fn=on_preset_change,
        inputs=[preset_dropdown, once_cb],
        outputs=[preset_name_input, preset_table, txt_prompt, txt_class_name, point_label]
    )

    click_effect.change(
        fn=lambda effect: gr.update(visible=effect in POINT_EFFECTS),
        inputs=[click_effect],
        outputs=[point_label]
    )

    save_preset_btn.click(
        fn=on_save_preset,
        inputs=[preset_name_input, preset_table],
        outputs=[preset_dropdown]
    )

    delete_preset_btn.click(
        fn=on_delete_preset,
        inputs=[preset_dropdown],
        outputs=[preset_dropdown]
    )

    # Init preset list on load
    demo.load(fn=lambda: gr.update(choices=preset_choices()), inputs=[], outputs=[preset_dropdown])

    # Event listeners for inference are defined at the end of the file to include counter updates

    
    # Editor
    select_all_btn.click(fn=editor.on_select_all, inputs=[mask_list], outputs=editor_outputs, show_progress="hidden")
    deselect_all_btn.click(fn=editor.on_deselect_all, inputs=[mask_list], outputs=editor_outputs, show_progress="hidden")
    # Releasing the slider applies it right away; the button re-applies the same value
    select_score_btn.click(fn=editor.on_select_score, inputs=[score_slider, mask_list], outputs=editor_outputs, show_progress="hidden")
    score_slider.release(fn=editor.on_select_score, inputs=[score_slider, mask_list], outputs=editor_outputs, show_progress="hidden")
    find_similar_btn.click(fn=editor.on_find_similar, inputs=[mask_list, find_similar_neg], outputs=editor_outputs,
                           show_progress="minimal")
    select_dupes_btn.click(fn=editor.on_select_duplicates, inputs=[iou_slider, mask_list], outputs=editor_outputs, show_progress="hidden")
    # While dragging, only the newest position is drawn
    small_slider.input(fn=editor.on_small_preview, inputs=[small_slider, mask_list], outputs=render_outputs,
                       show_progress="hidden", trigger_mode="always_last")
    remove_small_btn.click(fn=editor.on_remove_small, inputs=[small_slider, mask_list], outputs=editor_outputs,
                           show_progress="hidden")
    # .input = user changes only, so the image isn't redrawn twice after a refresh
    mask_list.input(fn=editor.render, inputs=[mask_list], outputs=render_outputs, show_progress="hidden")
    refine_image.select(fn=editor.on_click, inputs=[mask_list, click_mode], outputs=render_outputs, show_progress="minimal")
    right_click_data.change(fn=editor.on_right_click, inputs=[right_click_data, mask_list, click_mode], outputs=render_outputs, show_progress="minimal")
    undo_btn.click(fn=editor.on_undo, inputs=[mask_list], outputs=editor_outputs, show_progress="hidden")
    revert_btn.click(fn=editor.on_revert, inputs=[mask_list], outputs=render_outputs, show_progress="hidden")
    class_select.input(fn=editor.on_select_classes, inputs=[class_select, mask_list], outputs=editor_outputs,
                       show_progress="hidden")
    # Ask first: the js passes the popup's answer as the second input ("yes" / "no")
    delete_btn.click(fn=editor.on_delete, inputs=[mask_list, confirmed], outputs=editor_outputs, show_progress="hidden",
                     js="(sel, _) => [sel, (!sel || !sel.length || confirm(`Delete ${sel.length} selected mask(s)?\\nThey go to the Deleted list.`)) ? 'yes' : 'no']")
    refine_masks_btn.click(fn=refine_editor_with_modes, inputs=[mask_list, editor_low_memory], outputs=editor_outputs)
    recut_btn.click(fn=editor.on_recut, inputs=[mask_list, confirmed], outputs=editor_outputs,
                    js="(sel, _) => [sel, (!sel || !sel.length || confirm(`Re-cut ${sel.length} selected mask(s) with Nano Banana 3?\\n"
                       "This makes ${sel.length} paid API call(s) and sends the part of the photo around each mask to Google.`)) ? 'yes' : 'no']")
    split_btn.click(fn=editor.on_split, inputs=[mask_list, confirmed], outputs=editor_outputs,
                    js="(sel, _) => [sel, (!sel || !sel.length || confirm(`Replace ${sel.length} selected mask(s) by the single objects Nano Banana 3 finds there?\\n"
                       "This makes 1 paid API call and sends the area around the selection to Google.`)) ? 'yes' : 'no']")

    def save_key(key):
        if ARGS.offline_editor:raise gr.Error("Credential changes are disabled in the offline editor.")
        try:
            return nanobanana.save_api_key(key), ""
        except ValueError as e:
            raise gr.Error(str(e))

    key_save_btn.click(save_key, inputs=key_input, outputs=[key_state, key_input], show_progress="hidden")
    if not ARGS.offline_editor:
        key_delete_btn.click(nanobanana.delete_api_key, outputs=key_state, show_progress="hidden")
    if not ARGS.offline_editor:
        demo.load(fn=nanobanana.key_status, outputs=key_state)
    history_action.change(fn=editor.on_history_action, inputs=[history_action, mask_list], outputs=editor_outputs, show_progress="hidden")
    number_click.change(fn=editor.on_number_click, inputs=[number_click, mask_list], outputs=editor_outputs, show_progress="hidden")
    restore_btn.click(fn=editor.on_restore, inputs=[deleted_list, mask_list], outputs=editor_outputs, show_progress="hidden")
    renumber_btn.click(fn=editor.on_renumber, inputs=[mask_list, confirmed], outputs=editor_outputs, show_progress="hidden",
                       js="(sel, _) => [sel, confirm('Renumber the masks 1..N?\\nThe Deleted list is emptied.') ? 'yes' : 'no']")

    export_btn.click(
        fn=export_results,
        inputs=[txt_output_dir, export_type, zip_export, label_table, export_formats],
        outputs=[export_status]
    )
    # "Select All" ticks every format; unticking it goes back to masks only.
    # .input only fires on user clicks, so the two don't keep updating each other.
    export_all.input(fn=select_all_formats, inputs=[export_all], outputs=[export_formats])
    export_formats.input(fn=all_formats_selected, inputs=[export_formats], outputs=[export_all])
    
    # Helper to get project status
    def get_project_status():
        if not controller.project: return {}
        
        # Build dict directly to avoid type inference issues
        details = {}
        for path, store in controller.project.annotations.items():
            name = path.split("/")[-1]
            details[name] = len(store.objects)

        stats = {
            "total_images": len(controller.project.playlist),
            "current_index": controller.project.current_index,
            "annotated_images": len(controller.project.annotations),
            "total_objects": sum(len(s.objects) for s in controller.project.annotations.values()),
            "details": details
        }
        
        return stats

    # Helper for Export Status
    def get_export_status():
        if not controller.project: return {}
        
        # Map paths to indices
        playlist_map = {path: i for i, path in enumerate(controller.project.playlist)}
        
        finished_images = []
        total_objects = 0
        
        # Sort by index
        sorted_annotations = sorted(
            controller.project.annotations.items(),
            key=lambda x: playlist_map.get(x[0], -1)
        )
        
        for path, store in sorted_annotations:
            idx = playlist_map.get(path, -1)
            count = len(store.objects)
            
            # Only include images that have objects
            if count == 0:
                continue

            # Include if it has objects or is in the annotations map (meaning visited/saved)
            total_objects += count
            name = path.split("/")[-1]
            finished_images.append({
                "index": idx + 1, # 1-based index for display
                "filename": name,
                "object_count": count
            })
                
        return {
            "total_objects_annotated": total_objects,
            "finished_images_count": len(finished_images),
            "finished_images_list": finished_images
        }

    # Helper to get current image counter string
    def get_image_counter():
        return editor.image_counter()

    # Finish Image & Next
    def on_finish_image(stay_tab=3):
        print("🏁 Finishing image...")
        # Ensure current state is saved before moving
        if controller.current_image_path:
            controller.project.annotations[controller.current_image_path] = controller.store
            
        # Auto-save project
        controller.auto_save()
            
        img = controller.next_image()
        status = get_image_counter() if img else "Finished"
        
        if img:
            print(f"➡️ Next image loaded: {controller.project.current_index}")
            return (
                gr.update(selected=1), # Switch to Input Tab
                gr.update(value=img, interactive=True), # img_input
                img, # st_clean_input_image
                [], # st_boxes
                [], # st_labels
                None, # st_pending
                status, # nav_status
                None, # st_crop_box
                gr.update(value=[]),  # crop_list_display
                gr.update(value="Crop Initial Image"), # click_effect
                get_export_status(), # Update export status
                [] # st_points
            )
        else:
            print("🛑 Playlist finished.")
            # End of playlist
            return (
                gr.update(selected=stay_tab), # Stay on this page
                gr.update(), 
                gr.update(),
                [], [], None, 
                "Finished",
                gr.update(),
                gr.update(),
                gr.update(), # click_effect
                get_export_status(), # Update export status
                [] # st_points
            )

    finish_outputs = [tabs, img_input, st_clean_input_image, st_boxes, st_labels, st_pending_point, nav_status,
                      st_crop_box, crop_list_display, click_effect, export_status_display, st_points]

    def finish_confirm_js(hover_id):
        """js for a Finish button: "no" when Refine Masks is due and the user cancels the popup."""
        if ARGS.offline_editor:
            return "(_) => 'yes'"
        return ("(_) => { const d = document.querySelector('" + hover_id + " .hover-data'); "
                "return (d && d.dataset.map && d.dataset.refined === '0' && "
                "!confirm('Refine Masks has not been applied to this image.\\nFinish anyway?')) ? 'no' : 'yes'; }")

    def on_finish_image_confirmed(answer, stay_tab=3):
        if answer != "yes": return tuple(gr.skip() for _ in finish_outputs)
        return on_finish_image(stay_tab)

    finish_img_btn.click(fn=on_finish_image_confirmed, inputs=[confirmed], outputs=finish_outputs,
                         js=finish_confirm_js("#editor-hover-data"))
    labels_finish_img_btn.click(fn=lambda answer: on_finish_image_confirmed(answer, 5), inputs=[confirmed],
                                outputs=finish_outputs, js=finish_confirm_js("#labels-hover-data"))
    
    # Finish (Save Only) Logic
    def on_finish_save():
        print("💾 Saving current image state...")
        # Save current state
        if controller.current_image_path:
            controller.project.annotations[controller.current_image_path] = controller.store
            
        # Auto-save project
        controller.auto_save()
        
        # Update status display (but don't move tabs)
        return get_export_status()

    def on_finish_save_confirmed(answer):
        return on_finish_save() if answer == "yes" else gr.skip()

    finish_save_btn.click(fn=on_finish_save_confirmed, inputs=[confirmed], outputs=[export_status_display],
                          js=finish_confirm_js("#editor-hover-data"))
    labels_finish_save_btn.click(fn=on_finish_save_confirmed, inputs=[confirmed], outputs=[export_status_display],
                                 js=finish_confirm_js("#labels-hover-data"))
    
    # Back to the input screen to find more masks on the same image
    def on_generate_more(clean_img):
        return (
            gr.update(selected=1), # Switch to Input
            gr.update(value=clean_img, interactive=True), # Reset img_input
            [], # st_boxes (clear)
            [], # st_labels (clear)
            None, # st_pending (clear)
            gr.update(value=[]), # box_list_display (clear)
            [] # st_points (clear)
        )

    for btn in (generate_more_btn, labels_generate_more_btn):
        btn.click(
            fn=on_generate_more,
            inputs=[st_clean_input_image],
            outputs=[tabs, img_input, st_boxes, st_labels, st_pending_point, box_list_display, st_points]
        )

    # Run inference, then show the results in the editor
    def run_inference_once_aware(clean_image, text_prompt, boxes, labels, class_name, crop_box, preset, points, once, low_memory, tiled):
        # "Only this time": run the text prompt, the preset stays selected for the next images
        return run_with_modes(run_inference_fn,
                              (clean_image, text_prompt, boxes, labels, class_name, crop_box,
                               "" if once else preset, points), low_memory, tiled)

    run_btn.click(
        fn=start_inference,
        inputs=[st_clean_input_image, txt_prompt, st_boxes, preset_dropdown, st_points, once_cb],
        outputs=[run_btn]
    ).then(
        fn=run_inference_once_aware,
        inputs=[st_clean_input_image, txt_prompt, st_boxes, st_labels, txt_class_name, st_crop_box, preset_dropdown, st_points, once_cb, input_low_memory, input_tiled],
        outputs=[tabs, txt_prompt, txt_class_name]
    ).then(
        fn=editor.after_inference,
        inputs=[],
        outputs=editor_outputs
    ).then(
        fn=lambda: gr.update(value="Run Inference", interactive=True),
        inputs=[],
        outputs=[run_btn]
    )
    
    # Reset Project Logic
    def on_reset():
        controller.reset_project()
        return (
            gr.update(selected=0), # Go to Setup
            gr.update(value={}), # Clear export status display
            gr.update(value=""), # Clear export log
            gr.update(interactive=False, value="Start Annotation"), # Reset start button
            None, # Clear current image
            [], [], None, # Clear boxes, labels, pending
            "0/0", # Clear nav status
            None, # Clear crop box
            gr.update(value=[]), # Clear crop list
            gr.update(value="Crop Initial Image"), # Reset click effect
            gr.update(value="", choices=[]), # Clear prompt history
            gr.update(value="", choices=[]), # Clear class name history
            [], # Clear points
            [] # Clear export labels
        )

    reset_btn.click(
        fn=on_reset,
        inputs=[],
        outputs=[tabs, export_status_display, export_status, start_btn, img_input, st_boxes, st_labels, st_pending_point, nav_status, st_crop_box, crop_list_display, click_effect, txt_prompt, txt_class_name, st_points, label_table]
    )
    
    # Refresh keeps the current selection
    refresh_editor_btn.click(fn=editor.view, inputs=[mask_list], outputs=editor_outputs, show_progress="hidden")

    # Tab Switching Logic
    # (gr.Tabs.select doesn't fire in this Gradio version, so listen on the tabs themselves)
    # This also fires when inference switches to the editor, possibly before its own update
    editor_screen.select(fn=editor.on_open, inputs=[mask_list], outputs=editor_outputs, show_progress="hidden")

    # Labels page
    labels_outputs = [label_image, labels_hover, labels_palette, labels_classes, labels_mask_list,
                      labels_counter, labels_name, labels_merge_history]
    assert len(labels_outputs) == labeler.VIEW_LEN
    labels_screen.select(fn=labeler.on_open, inputs=[labels_mask_list], outputs=labels_outputs, show_progress="hidden")
    labels_select.change(fn=labeler.on_select, inputs=[labels_select, labels_mask_list], outputs=labels_outputs, show_progress="hidden")
    labels_set.change(fn=labeler.on_label_key, inputs=[labels_set, labels_mask_list], outputs=labels_outputs, show_progress="hidden")
    labels_paint.change(fn=labeler.on_paint, inputs=[labels_paint, labels_mask_list], outputs=labels_outputs, show_progress="hidden")
    labels_class.change(fn=labeler.on_select_class, inputs=[labels_class], outputs=labels_outputs, show_progress="hidden")
    labels_merge.change(fn=labeler.on_merge_click, inputs=[labels_merge, labels_mask_list], outputs=labels_outputs, show_progress="hidden")
    # Refine Masks runs SAM per mask: keep the progress bar
    labels_refine_btn.click(fn=refine_labels_with_modes, inputs=[labels_mask_list, labels_low_memory], outputs=labels_outputs)
    labels_undo_btn.click(fn=labeler.on_undo, inputs=[labels_mask_list], outputs=labels_outputs, show_progress="hidden")
    labels_undo_merge_btn.click(fn=labeler.on_undo_merge, inputs=[labels_mask_list], outputs=labels_outputs,
                                show_progress="hidden")
    labels_delete_btn.click(fn=labeler.on_delete, inputs=[labels_mask_list, confirmed], outputs=labels_outputs,
                            show_progress="hidden",
                            js="(sel, _) => [sel, (!sel || !sel.length || confirm(`Delete ${sel.length} selected mask(s)?\\nThey go to the Deleted list on the Editor page.`)) ? 'yes' : 'no']")
    labels_merge_btn.click(fn=labeler.on_merge, inputs=[labels_mask_list], outputs=labels_outputs, show_progress="hidden")
    labels_set_btn.click(fn=labeler.set_label, inputs=[labels_name, labels_mask_list], outputs=labels_outputs, show_progress="hidden")
    labels_mask_list.input(fn=labeler.view, inputs=[labels_mask_list], outputs=labels_outputs, show_progress="hidden")
    labels_all_btn.click(fn=lambda: labeler.view([o.object_id for o in controller.sorted_objects()]),
                         inputs=[], outputs=labels_outputs, show_progress="hidden")
    labels_none_btn.click(fn=lambda: labeler.view([]), inputs=[], outputs=labels_outputs, show_progress="hidden")
    # Changing the image here also moves the Input screen to it
    input_sync = [img_input, st_clean_input_image, st_boxes, st_labels, st_pending_point, nav_status, st_points]
    def sync_input():
        return (controller.current_image, controller.current_image, [], [], None, editor.image_counter(), [])
    labels_prev_btn.click(fn=lambda: labeler.on_navigate(-1), inputs=[], outputs=labels_outputs, show_progress="hidden").then(
        fn=sync_input, inputs=[], outputs=input_sync)
    labels_next_btn.click(fn=lambda: labeler.on_navigate(1), inputs=[], outputs=labels_outputs, show_progress="hidden").then(
        fn=sync_input, inputs=[], outputs=input_sync)

    export_screen.select(
        fn=lambda: (controller.get_label_rows(), get_export_status()),
        inputs=[],
        outputs=[label_table, export_status_display]
    )

    # Remember label edits even if the user leaves the tab without exporting
    label_table.input(fn=controller.set_label_rows, inputs=[label_table], outputs=[])

    # Load JS. Gradio 6.0.2 leaves the browser tab without the title, so set it here too
    demo.load(None, None, None, js=custom_js)
    demo.load(None, None, None, js=workspace_js)
    demo.load(None, None, None, js=f"() => {{ document.title = {json.dumps(APP_NAME)}; }}")

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1",server_port=ARGS.port,share=False,css=custom_css, theme=app_theme, ssr_mode=False, mcp_server=False, show_error=True,
                favicon_path=ICON_PATH)
