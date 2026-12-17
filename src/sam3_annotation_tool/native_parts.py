"""Load the existing Nano Banana parts sidecar as independent native W4ND masks."""
import base64
import hashlib
import io
import json
import tempfile
import uuid
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image,ImageOps
from .schemas import ObjectState

MAX_BYTES=12*1024*1024
MAX_TOTAL=150*1024*1024
MAX_PIXELS=16_000_000
CLASS_NAMES={"fruit":"Fruit","leaf":"Calyx"}
PARENT_CLASS="Strawberry"
LEGACY_IMPORTED_CLASSES={0:("イチゴ",PARENT_CLASS),
                         1:("果実",CLASS_NAMES["fruit"]),
                         2:("萼",CLASS_NAMES["leaf"])}


def imported_class_name(class_name, parent_id, part_index, source):
    """Read earlier built-in labels without relabeling unrelated user classes."""
    if source!="nano_banana_parts_archive" or type(parent_id) is not int or not 1<=parent_id<=65535 or type(part_index) is not int:
        return class_name
    names=LEGACY_IMPORTED_CLASSES.get(part_index)
    return names[1] if names and class_name==names[0] else class_name


def encode_mask(mask):
    b=io.BytesIO()
    Image.fromarray(np.asarray(mask,dtype=bool)).save(b,format="PNG",optimize=False)
    return base64.b64encode(b.getvalue()).decode("ascii")


def _png(data, size):
    if len(data)>MAX_BYTES:raise ValueError("Mask exceeds size limit.")
    with Image.open(io.BytesIO(data)) as im:
        if im.format!="PNG" or im.mode not in ("1","L") or im.size!=size:
            raise ValueError("Expected an exact-size monochrome mask PNG.")
        a=np.asarray(im)
        if im.mode=="L" and not np.isin(a,(0,255)).all():
            raise ValueError("Mask must be binary.")
        return a.astype(bool)


def decode_mask(encoded, size):
    return _png(base64.b64decode(encoded,validate=True),size)


def _object(root,part,clazz,mask,flags,source_key):
    ys,xs=np.where(mask)
    ident=uuid.uuid5(uuid.NAMESPACE_URL,f"w4nd:native-nb3:{source_key}:{root}:{part}")
    box=[int(xs.min()),int(ys.min()),int(xs.max())+1,int(ys.max())+1]
    return ObjectState(object_id=str(ident),parent_id=root,part_index=part,class_name=clazz,
        anchor_box=box,binary_mask=mask,initial_mask=mask.copy(),score=1.,
        review_flags=flags)


def import_project(controller,photo_path,parts_zip_path):
    photo_path=Path(photo_path)
    with Image.open(photo_path) as im:
        if im.width*im.height>MAX_PIXELS:raise ValueError("Original image is too large.")
        photo=ImageOps.exif_transpose(im).convert("RGB")
    size=photo.size
    with ZipFile(parts_zip_path) as z:
        members=z.infolist()
        if len(members)>850 or sum(f.file_size for f in members)>MAX_TOTAL or len({f.filename for f in members})!=len(members):
            raise ValueError("Unexpected archive size or duplicate entries.")
        def read(name):
            f=z.getinfo(name)
            if f.file_size>MAX_BYTES:raise ValueError(f"{name} exceeds size limit.")
            return z.read(f)
        metadata=read("parts.json")
        report=json.loads(metadata)
        if report.get("mode")!="parts-level mode" or (report.get("width"),report.get("height"))!=size:
            raise ValueError("Source size or ZIP format differs; use the same oriented original.")
        rows=report.get("instances")
        if not isinstance(rows,list) or not 1<=len(rows)<=256:raise ValueError("Invalid parent count.")
        with photo_path.open('rb') as f:
            h=hashlib.sha256()
            for block in iter(lambda:f.read(1048576),b''):h.update(block)
            sha=h.hexdigest()
        source_key=hashlib.sha256(sha.encode()+metadata).hexdigest()
        owners=np.zeros((size[1],size[0]),bool)
        objects=[]
        seen=set();skipped=[]
        if any(type(row.get("id")) is not int for row in rows):
            raise ValueError("Parent ID must be an integer.")
        for row in sorted(rows,key=lambda r:r["id"]):
            n=row.get("id")
            if type(n)!=int or not 1<=n<=65535 or n in seen:raise ValueError("Invalid or repeated parent ID.")
            seen.add(n)
            parent=_png(read(f"{n}.png"),size)
            if not parent.any() or (parent&owners).any():raise ValueError("A parent mask is empty or overlaps another parent.")
            owners|=parent
            flags=[str(x)[:100] for x in row.get("flags",[])][:20]
            objects.append(_object(n,0,PARENT_CLASS,parent,flags,source_key))
            done=set(); used=np.zeros(parent.shape,bool)
            for part in sorted(row.get("parts",[]),key=lambda p:{"fruit":1,"leaf":2}.get(p.get("label"),99)):
                clazz=part.get("label")
                idx={"fruit":1,"leaf":2}.get(clazz)
                if idx is None or idx in done or part.get("id")!=f"{n}-{idx}":raise ValueError("Unexpected part metadata, class or duplicate.")
                done.add(idx)
                binary=_png(read(f"{n}-{idx}.png"),size)
                if (binary&(~parent|used)).any():raise ValueError("Out-of-parent or intersecting child mask.")
                used|=binary
                if not binary.any():
                    skipped.append(f"{n}-{idx}");continue
                objects.append(_object(n,idx,CLASS_NAMES[clazz],binary,flags,source_key))
    # Fully validate first; don't discard an active project on decode failure.
    tmp=Path(tempfile.mkdtemp(prefix="w4nd-native-"))
    normalized=tmp/f"{photo_path.stem}-oriented.png"
    photo.save(normalized,format="PNG")
    controller.reset_project()
    controller.load_playlist([str(normalized)])
    controller.add_candidates_to_store(objects,list(range(len(objects))))
    summary=dict(source="nano_banana_parts_archive", source_original_sha256=sha,
                 width=size[0],height=size[1],parent_count=len(rows),part_count=len(objects)-len(rows),
                 flagged_parents=sum(bool(r.get("flags")) for r in rows),
                 pending_candidate_ids=[r.get("candidate") for r in report.get("unassigned",[])][:256],
                 empty_part_ids=skipped)
    controller.store.import_review=summary
    return summary


if __name__=="__main__":
    import argparse
    from .controller import AppController
    p=argparse.ArgumentParser(description="Build an ordinary editable W4ND project without model calls")
    p.add_argument("photo")
    p.add_argument("parts_archive")
    p.add_argument("project",type=Path)
    a=p.parse_args()
    if a.project.suffix.lower()!=".json" or a.project.exists():
        p.error("Choose a new .json project filename.")
    if a.project.with_name(a.project.stem+"_assets").exists():
        p.error("Choose a name without an existing assets folder.")
    c=AppController()
    summary=import_project(c,a.photo,a.parts_archive)
    ok,msg=c.save_project(str(a.project.resolve()))
    if not ok:raise RuntimeError(msg)
    print(json.dumps(summary,indent=2))
    print(msg)
