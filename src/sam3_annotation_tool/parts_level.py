"""Lossless parts-level sidecar; image generation is always separate from decoding."""
import io
import json
import tempfile
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

INSTANCE = "Make an annotation mask, not an illustration, on exactly the same coordinate grid as this source photograph. Return only the full-canvas PNG. Do not crop, reframe, rotate, center, rearrange, move, resize or redraw the strawberries. Keep every visible contour, occlusion, contact boundary and gap at its original pixel location. Segment each physically separate strawberry in the orange crate as a distinct instance, including red fruit, pale or white unripe parts of the same fruit, and its directly attached green calyx and short visible stem. Preserve thin attached leaf lobes. A calyx overlapping another fruit does not connect the two fruits. At an edge where neighboring fruits touch, separate them, even when both have the same red color. Preserve visible fragments of one physical fruit with that fruit's color only if ownership is evident; no invented hidden pixels. Assign a unique vivid flat RGB color to each individual strawberry and never reuse an instance color for another; flesh and its calyx receive exactly the same color. Avoid dark foreground colors. Crate, lining, equipment, loose unattached green fragments and all other pixels are pure black (#000000). Use hard pixel-aligned boundaries, no outlines, gradients, shadows, photo textures, legends, labels, antialiasing, or transparency."
SEMANTIC = "Generate only a three-color semantic mask PNG of this photograph, with the exact source framing, positions, shapes and orientation. Fill every visible strawberry body including pale white patches with flat pure red (#FF0000). Fill each berry's attached green calyx and its small attached stem with flat pure green (#00FF00). Everything else, including the tray and loose leaves, is pure black (#000000). Keep every occlusion: mark only visible pixels. No texture, labels, outlines, gradients or padding."


def rgb(image):
    if image is None:
        raise ValueError("Supply the photo and both label maps.")
    image = ImageOps.exif_transpose(image)
    if 'A' in image.getbands() and image.getchannel('A').getextrema()[0] < 255:
        raise ValueError("Use opaque RGB labels and a black background.")
    return np.asarray(image.convert("RGB"))


def aligned(image, size, allow_resize):
    if image is None: raise ValueError("Missing label map")
    image = ImageOps.exif_transpose(image)
    if image.size != size:
        if not allow_resize or image.width * size[1] != image.height * size[0]:
            raise ValueError("Canvas mismatch: correct registration before importing.")
        image = image.resize(size, Image.Resampling.NEAREST)
    return rgb(image)


def decode(photo, instances, semantic, allow_resize=False):
    src = rgb(photo)
    h, w = src.shape[:2]
    ins, sem = (aligned(im, (w,h), allow_resize) for im in (instances, semantic))
    # A generated 'flat' PNG can have >100k RGB values and reuse colors.
    # Split on local contrast, seed each spatially separate flat interior,
    # then grow only across short, similarly colored fringes. No hole filling.
    fg = ins.max(axis=2) > 75
    kernel = np.ones((3,3), np.uint8)
    span = cv2.dilate(ins,kernel) - cv2.erode(ins,kernel)
    core = fg & (span.max(axis=2) <= 28)
    count, comp, stats, _ = cv2.connectedComponentsWithStats(core.astype('uint8'))
    keep = stats[:,4] >= max(4, h*w//12000)
    keep[0] = False
    if not 1 <= keep.sum() <= 256:
        raise ValueError("No trustworthy flat regions or too many IDs; inspect PNG.")
    cores = np.where(keep[comp],comp,0)
    dist, nearest = cv2.distanceTransformWithLabels((cores==0).astype('uint8'),
        cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    pts = np.flatnonzero(cores)
    index = np.zeros(len(pts)+1, dtype=np.int32)
    index[nearest.ravel()[pts]] = pts
    near = index[nearest]
    diff = cv2.absdiff(ins, ins.reshape(-1,3)[near]).max(axis=2)
    labels = np.where(fg & (dist<=6) & (diff<60), cores.ravel()[near], 0)
    ids = np.flatnonzero(keep)
    r,g,b = sem.astype('int16').transpose(2,0,1)
    fruit = (r>120) & (r>1.6*np.maximum(g,b))
    leaf = (g>112) & (g>1.6*np.maximum(r,b))
    visible = fruit | leaf
    parent = labels > 0
    union = (visible | parent).sum()
    agreement = float((visible & parent).sum() / max(1, union))
    if agreement < .60 or not fruit.any():
        raise ValueError("Foreground disagreement: review scale, offsets and color codes.")
    review = (visible ^ parent) | (fg & ~parent) | ((sem.max(axis=2)>40) & ~visible)
    parents, pending = [], []
    owner = np.zeros((h,w), np.uint16)
    # Sort by first raster pixel; never renumber on a missing subpart.
    first = dict(zip(*np.unique(labels, return_index=True)))
    for n, c in enumerate(sorted(ids, key=first.get), 1):
        sel = labels == c
        owner[sel] = n
        yy, xx = np.where(sel)
        x, y, r, b = int(xx.min()), int(yy.min()), int(xx.max()+1), int(yy.max()+1)
        sl = np.s_[y:b, x:r]
        f = sel[sl] & fruit[sl]
        l = sel[sl] & leaf[sl]
        flags = []
        if f.sum() < max(4, h*w//3000, int(sel.sum()*.03)):
            pending.append(dict(candidate=n, reason="insufficient_flesh", bbox_xyxy=[x,y,r,b],
                                flesh_pixels=int(f.sum()), leaf_pixels=int(l.sum())))
            review[sel] = True
            owner[sel] = 0
            continue
        if not f.any(): flags.append("missing_flesh")
        if not l.any(): flags.append("missing_calyx")
        if x == 0 or y == 0 or r == w or b == h: flags.append("truncated")
        if (f.sum()+l.sum()) < sel.sum()*.85: flags.append("registration")
        if cv2.connectedComponents(sel[sl].astype('uint8'))[0] > 2: flags.append("fragmented_parent")
        if f.any():
            _, _, stats, _ = cv2.connectedComponentsWithStats(f.astype('uint8'))
            if (stats[1:,4] > max(4, f.sum()*.12)).sum() > 1: flags.append("multiple_flesh")
            # Two separated thick cores connected by a narrow neck.
            d = cv2.distanceTransform(np.pad(f.astype('uint8'), 1), cv2.DIST_L2, 3)
            if cv2.connectedComponents((d > d.max()*.55).astype('uint8'))[0] > 2:
                flags.append("possible_merge")
        if flags: review[sel] = True
        parents.append(dict(id=n, rgb="#" + bytes(ins.reshape(-1,3)[first[c]]).hex(), bbox_xyxy=[x,y,r,b],
                            flags=flags, parts=[dict(id=f"{n}-{k}", label=label, pixels=int(pix.sum()))
                                               for k,label,pix in [(1,'fruit',f),(2,'leaf',l)]]))
    # Flag cross-owner leaf components rather than reassigning their pixels.
    _, cc = cv2.connectedComponents(leaf.astype('uint8'))
    pairs, areas = np.unique(cc[leaf].astype('int64')*65536 + owner[leaf], return_counts=True)
    total = np.bincount(cc[leaf])
    pairs = pairs[((pairs % 65536) != 0) & (areas >= np.maximum(5, .05*total[pairs//65536]))]
    cross = np.flatnonzero(np.bincount(pairs//65536)>1)
    if len(cross):
        disputed = np.isin(cc, cross)
        review |= disputed
        flagged = set(np.unique(owner[disputed]))
        for row in parents:
            if row["id"] in flagged: row["flags"].append("leaf_crosses_boundary")
    if (fg & ~parent).sum() > .15 * parent.sum():
        raise ValueError("Too many off-palette pixels; export a flat PNG.")
    return src, owner, fruit, leaf, review, dict(mode="parts-level mode", width=w, height=h,
        status="draft_review_required", foreground_agreement_not_accuracy=agreement,
        unassigned=pending, review_pixels=int(review.sum()), review_instances=sum(bool(row['flags']) for row in parents), instances=parents)


def export(photo, instances, semantic, allow_resize=False):
    src, owner, fruit, leaf, review, data = decode(photo, instances, semantic, allow_resize)
    data["map_sizes"] = [list(x.size) for x in (instances, semantic)]
    data["resize"] = "nearest" if any(x.size != (data["width"], data["height"]) for x in (instances, semantic)) else "none"
    out = Path(tempfile.mkdtemp(prefix="w4nd-parts-")) / "parts.zip"
    canvas = src.copy()
    for m, color in [(fruit & (owner>0), [235,80,50]), (leaf & (owner>0), [40,240,108]), (review,[255,180,20])]:
        canvas[m] = (canvas[m]*.44 + np.asarray(color)*.56).astype('uint8')
    preview = Image.fromarray(canvas)
    draw = ImageDraw.Draw(preview)
    with ZipFile(out,"w",compression=ZIP_DEFLATED) as z:
        def png(name, arr):
            buf = io.BytesIO()
            Image.fromarray(arr).save(buf, "PNG")
            z.writestr(name + ".png", buf.getvalue())
        png("owner", owner)
        png("unassigned_leaf", (leaf & (owner==0)).astype('uint8')*255)
        png("unassigned_fruit", (fruit & (owner==0)).astype('uint8')*255)
        png("review", review.astype('uint8') * 255)
        png("instances_rgb", aligned(instances, preview.size, allow_resize))
        png("semantic_rgb", aligned(semantic, preview.size, allow_resize))
        for row in data['instances']:
            n = row['id']
            a,b,c,d = row["bbox_xyxy"]
            draw.text(((a+c)//2,(b+d)//2), str(n), font_size=max(13,preview.width//65), fill='white',stroke_width=2,stroke_fill='black')
            sel = owner == n
            png(str(n), sel.astype('uint8')*255)
            for part, mask in zip(row["parts"], [fruit, leaf]):
                png(part["id"], (sel & mask).astype('uint8')*255)
        z.writestr("parts.json", json.dumps(data, indent=2))
    return preview, data, str(out)


def panel(gr, allow_paid=True):
    gr.Markdown("### parts-level mode · Strawberry\n1 = fruit · 2 = leaf / calyx. Amber = inspect. "
                "All outputs are drafts. Review against the photo, correct either PNG and rerun. "
                "Import is offline; online generation is opt-in. Use the same oriented original for both prompts.")
    with gr.Row():
        inputs = [gr.Image(type="pil", image_mode=None, format="png", label=label) for label in
                  ("Original", "Instance IDs · unique RGB", "Semantic · red flesh / green calyx")]
    with gr.Accordion("Nano Banana 3 prompts",open=False):
        for name, prompt in [('1. Instances', INSTANCE), ('2. Semantic', SEMANTIC)]:
            gr.Textbox(value=prompt,label=name,interactive=False,buttons=["copy"])
    inputs.append(gr.Checkbox(label="Allow nearest-neighbor scaling of equal-aspect maps (inspect alignment)"))
    if allow_paid:
        agree = gr.Checkbox(label="Send this original to Google twice (paid; no retry).")
        generate = gr.Button("Generate both maps + build draft · 2 paid requests")
    run = gr.Button("Build nested masks", variant="primary")
    preview = gr.Image(label="Draft · amber regions need review", format="png")
    download = gr.File(label="Full-size lossless masks + parts.json")
    table = gr.JSON(label="Parent IDs and review flags")
    run.click(export, inputs, [preview, table, download], api_name=False)
    if allow_paid:
        generate.click(generate_draft, [inputs[0], agree],
                       [inputs[1], inputs[2], preview, table, download, agree],
                       api_name=False, concurrency_limit=1, trigger_mode="once")


def _request(original, prompt, key, model):
    """One explicit POST. No SDK retries, redirects or implicit alternative host."""
    import base64
    import urllib.request
    from urllib.error import HTTPError

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            return None

    buf = io.BytesIO()
    original.save(buf,"PNG")
    fmt = {"type":"image","mime_type":"image/png","image_size":"2K"}
    for ratio in ("1:1","3:4","4:3","16:9","9:16","2:3","3:2"):
        x,y = map(int,ratio.split(":"))
        if original.width*y == original.height*x:
            fmt["aspect_ratio"] = ratio
            break
    payload = {"model":model,
               "input":[{"type":"image","mime_type":"image/png",
                         "data":base64.b64encode(buf.getvalue()).decode()},
                        {"type":"text","text":prompt}],
               "generation_config":{"thinking_level":"high"}, "response_format":fmt}
    req = urllib.request.Request("https://generativelanguage.googleapis.com/v1beta/interactions",
        data=json.dumps(payload).encode(), headers={"x-goog-api-key":key,
        "Content-Type":"application/json","Api-Revision":"2026-05-20"},method="POST")
    try:
        with urllib.request.build_opener(NoRedirect).open(req,timeout=300) as response:
            data=json.load(response)
    except HTTPError as exc:
        raise RuntimeError(f"Google HTTP {exc.code}. No automatic retry.") from None
    except Exception:
        raise RuntimeError("Request failed. No automatic retry.") from None
    images = [item["data"] for step in data.get("steps",[]) if step.get("type")=="model_output"
              for item in step.get("content",[]) if item.get("type")=="image" and item.get("data")]
    if len(images)!=1:
        raise ValueError("Expected exactly one map; inspect provider response.")
    photo = Image.open(io.BytesIO(base64.b64decode(images[0])))
    if photo.format!="PNG": raise ValueError("Lossless PNG required.")
    return photo.copy()


def generate_draft(photo, consent):
    """Yield successful intermediate maps even if step two or validation fails."""
    if not consent or photo is None: raise ValueError("Select a photo and confirm paid processing.")
    from . import nanobanana
    key = nanobanana.api_key()
    if not key: raise ValueError("Configure GEMINI_API_KEY in the server environment.")
    original = Image.fromarray(rgb(photo))
    yield None, None, None, None, None, False
    instance = _request(original,INSTANCE,key,nanobanana.MODEL_ID)
    yield instance, None, None, None, None, False
    aligned(instance,original.size,True)
    semantic = _request(original,SEMANTIC,key,nanobanana.MODEL_ID)
    yield instance,semantic,None,None,None,False
    yield instance,semantic,*export(original,instance,semantic,True),False


if __name__ == "__main__":
    import argparse
    import shutil
    parser = argparse.ArgumentParser(description="Offline W4ND parts-level mode. No API calls.")
    for arg in ("photo", "instances", "semantic", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--allow-resize", action="store_true")
    args = parser.parse_args()
    dest = args.out
    dest.mkdir(exist_ok=False, parents=True)
    with Image.open(args.photo) as original, Image.open(args.instances) as instance, Image.open(args.semantic) as semantic:
        overlay, report, archive = export(original, instance, semantic, args.allow_resize)
    overlay.save(dest / "preview.png")
    shutil.copyfile(archive, dest / "parts.zip")
    print(f"{len(report['instances'])} drafts; {len(report['unassigned'])} pending; "
          f"{report['review_instances']} drafts have flags.")
