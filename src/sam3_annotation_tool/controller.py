from .schemas import ClickRecord, GlobalStore, ObjectState, PointClick, PromptItem, SelectorInput, ProjectState
def search_objects(*args,**kwargs):
    from .inference import search_objects as run
    return run(*args,**kwargs)

def segment_points(*args,**kwargs):
    from .inference import segment_points as run
    return run(*args,**kwargs)

def refine_object(*args,**kwargs):
    from .inference import refine_object as run
    return run(*args,**kwargs)
from .dataset_manager import DatasetManager
from .view_helpers import draw_candidates
from . import history
from .utils import fill_holes, join_contours, mask_bbox, mask_box_xyxy, mask_iou, region_count, small_regions
from contextlib import contextmanager
from PIL import Image
import numpy as np
import yaml
import os
import shutil
import uuid
import cv2

# What export_data can write: segmentation masks and/or bounding boxes
EXPORT_FORMATS = ("mask", "bbox")

# Name of the file, next to the project files, that holds the project saved or loaded last
LAST_PROJECT_FILE = ".last_project"


def remember_last_project(project_path: str):
    """Note `project_path` as the project to resume (the file name only, next to the project)."""
    try:
        with open(os.path.join(os.path.dirname(project_path), LAST_PROJECT_FILE), "w", encoding="utf-8") as f:
            f.write(os.path.basename(project_path))
    except OSError as e:
        print(f"Warning: could not remember the last project: {e}")


def last_project(folder: str) -> str:
    """The file name of the project saved or loaded last in `folder`, or "" if it's gone."""
    try:
        with open(os.path.join(folder, LAST_PROJECT_FILE), encoding="utf-8") as f:
            name = f.read().strip()
    except OSError:
        return ""
    return name if name and os.path.exists(os.path.join(folder, name)) else ""

class AppController:
    def __init__(self):
        self.store = GlobalStore()
        self.offline_edit = False
        self.current_image = None # PIL Image
        self.current_image_path = None # Path to current image
        
        # Playlist state
        self.project = ProjectState()
        self.global_class_map = {} # Map class_name -> int ID
        self.active_project_path = None # Path to the current project JSON file
        
    def load_playlist(self, file_paths: list[str]):
        """Load a list of image paths."""
        # Filter for images
        valid_exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
        playlist = sorted([p for p in file_paths if os.path.splitext(p)[1].lower() in valid_exts])
        
        self.project = ProjectState(playlist=playlist)
        self.current_image = None
        self.current_image_path = None
        self.store = GlobalStore()
        
        if self.project.playlist:
            return self.load_image_at_index(0)
        return None

    def load_image_at_index(self, index: int):
        if not self.project.playlist or index < 0 or index >= len(self.project.playlist):
            return None
            
        # Save current state if we have an image loaded
        if self.current_image_path:
            self.project.annotations[self.current_image_path] = self.store
            
        self.project.current_index = index
        path = self.project.playlist[index]
        
        try:
            image = Image.open(path).convert("RGB")
            self.current_image = image
            self.current_image_path = path
            
            # Restore store if exists, else new
            if path in self.project.annotations:
                self.store = self.project.annotations[path]
            else:
                self.store = GlobalStore(image_path=path)
                
            return image
        except Exception as e:
            print(f"Error loading image {path}: {e}")
            return None

    def prune_current_image(self):
        """Drop the current image from the project (the file on disk stays), with its masks.
        Opens the image that takes its place, or the previous one at the end. Returns it, or None."""
        playlist = self.project.playlist
        if not playlist or self.current_image_path not in playlist:
            return None
        index = playlist.index(self.current_image_path)
        playlist.pop(index)
        self.project.annotations.pop(self.current_image_path, None)
        self.current_image, self.current_image_path = None, None
        self.store = GlobalStore()
        if not playlist:
            self.project.current_index = 0
            return None
        return self.load_image_at_index(min(index, len(playlist) - 1))

    def next_image(self):
        return self.load_image_at_index(self.project.current_index + 1)

    def prev_image(self):
        return self.load_image_at_index(self.project.current_index - 1)
        
    def set_image(self, image: Image.Image):
        # Legacy support: treat as single image playlist without path
        # This might break if we rely on paths for export. 
        # Ideally we force file upload.
        # For now, let's just set it and reset store, but warn it won't work well with playlist export
        self.current_image = image
        self.current_image_path = None
        self.store = GlobalStore()
        self.project = ProjectState()

        
    def reset_project(self):
        """Reset the project state completely."""
        self.store = GlobalStore()
        self.current_image = None
        self.current_image_path = None
        self.project = ProjectState()
        self.global_class_map = {}
        self.active_project_path = None

    def auto_save(self):
        """Auto-save the project if an active path is set."""
        if self.active_project_path:
            print(f"💾 Auto-saving to {self.active_project_path}...")
            return self.save_project(self.active_project_path)
        return False, "No active project to save."

    def update_history(self, prompt: str, class_name: str):
        if prompt and prompt not in self.project.prompt_history:
            self.project.prompt_history.append(prompt)
        if class_name and class_name not in self.project.class_name_history:
            self.project.class_name_history.append(class_name)

    def update_history(self, prompt: str, class_name: str):
        if prompt and prompt not in self.project.prompt_history:
            self.project.prompt_history.append(prompt)
        if class_name and class_name not in self.project.class_name_history:
            self.project.class_name_history.append(class_name)

    @contextmanager
    def step(self, label: str, selected: list[str] = None, save: bool = False):
        """Run one operation on the current image as a single undo step: `with controller.step(...)`.

        `selected`: the selection before it, which undo brings back (None = every mask).
        `save`: auto-save afterwards. An operation that fails halfway is taken back completely;
        one that changed nothing leaves no step."""
        store = self.store
        before = history.copy_state(store)
        try:
            yield
        except Exception:
            if history.changed(store, before): history.restore(store, before)
            raise
        if not history.changed(store, before): return
        self._add_step(history.Step(label, None if selected is None else list(selected),
                                    history.pack(before), save))
        if save: self.auto_save()

    def record_selection(self, label: str, before: list[str], after: list[str]):
        """Make a button that only selects masks undoable. Repeating it (a slider) is one step."""
        if set(before or []) == set(after or []): return
        steps = self.store._steps
        if steps and steps[-1].state is None and steps[-1].label == label: return
        self._add_step(history.Step(label, list(before or [])))

    def _add_step(self, step):
        steps = self.store._steps
        steps.append(step)
        del steps[:-history.MAX_STEPS]

    def steps(self) -> list:
        """The undo steps of the current image, newest last."""
        return list(self.store._steps)

    def undo(self, index: int = None, changes_only: bool = False):
        """Go back to before the newest step, or before step `index` (undoing all later ones too).
        `changes_only`: the newest step that changed masks, not just the selection.
        Returns the step (its `selected` is the selection to show), or None if there is none."""
        steps = self.store._steps
        if changes_only:
            index = max((i for i, s in enumerate(steps) if s.state is not None), default=-1)
        elif index is None:
            index = len(steps) - 1
        if not 0 <= index < len(steps): return None
        undone = steps[index:]
        del steps[index:]
        oldest = next((s for s in undone if s.state is not None), None)
        if oldest:
            self.known_labels() # Labels that only the undone step used keep their number keys
            history.restore(self.store, history.unpack(oldest.state))
            if any(s.saved for s in undone): self.auto_save()
        return undone[0]

    def search_and_add(self, class_name: str, search_boxes: list[list[int]] = [], search_labels: list[int] = [], class_name_override: str = None, crop_box: list[int] = None):
        self.update_history(class_name, class_name_override)
        if self.current_image is None: return []
        
        # Create SelectorInput
        selector_input = SelectorInput(
            image=self.current_image,
            text=class_name,
            class_name_override=class_name_override,
            input_boxes=search_boxes,
            input_labels=search_labels,
            crop_box=crop_box
        )
        
        candidates = search_objects(selector_input)
        
        # We return candidates, but don't add to store yet (UI will decide)
        return candidates

    def search_preset(self, prompts: list[PromptItem], crop_box: list[int] = None):
        """Run every prompt of a preset on the current image and return all candidates."""
        for item in prompts:
            self.update_history(item.prompt, item.class_name)
        if self.current_image is None: return []

        # Boxes are examples of a single object type, so they don't apply to a preset
        return search_objects(SelectorInput(
            image=self.current_image,
            prompts=prompts,
            crop_box=crop_box
        ))

    def search_points(self, points: list[PointClick], crop_box: list[int] = None):
        """Segment one object per include point and return the candidates."""
        for p in points:
            self.update_history(None, p.class_name)
        if self.current_image is None: return []
        return segment_points(self.current_image, points, crop_box)

    def add_candidates_to_store(self, candidates: list[ObjectState], selected_indices: list[int]):
        added_ids = []
        for idx in selected_indices:
            if 0 <= idx < len(candidates):
                obj_state = candidates[idx]
                obj_state.number = self._next_number()
                self.store.objects[obj_state.object_id] = obj_state
                added_ids.append(obj_state.object_id)
        if added_ids: self.store.refined = False
        return added_ids

    def find_similar(self, exemplar_ids: list[str], use_deleted: bool = True, min_iou: float = 0.5) -> dict:
        """Search this image for objects like the given masks (SAM3 exemplars) and add the new ones.

        Each exemplar mask's box is a positive example; with `use_deleted`, the deleted masks'
        boxes are negative ones ("not this"). Results overlapping a mask already on the image,
        or a deleted one, by IoU >= `min_iou` are dropped. New masks get the exemplars' most
        common class. Returns {"found": all results, "added": IDs of the new masks}.
        """
        if self.current_image is None: return {"found": 0, "added": []}
        exemplars = [self.store.objects[i] for i in exemplar_ids if i in self.store.objects]
        positives = [b for b in (mask_box_xyxy(o.binary_mask) for o in exemplars) if b]
        if not positives: return {"found": 0, "added": []}
        negatives = []
        if use_deleted:
            negatives = [b for b in (mask_box_xyxy(o.binary_mask) for o in self.store.deleted.values()) if b]
        classes = [o.class_name for o in exemplars]
        class_name = max(dict.fromkeys(classes), key=classes.count)  # most common, first on ties

        candidates = search_objects(SelectorInput(
            image=self.current_image,
            class_name_override=class_name,
            input_boxes=positives + negatives,
            input_labels=[1] * len(positives) + [0] * len(negatives),
        ))
        existing = [o.binary_mask for o in [*self.store.objects.values(), *self.store.deleted.values()]]
        new = [c for c in candidates if all(mask_iou(c.binary_mask, m) < min_iou for m in existing)]
        added = self.add_candidates_to_store(new, range(len(new)))
        return {"found": len(candidates), "added": added}

    def _next_number(self) -> int:
        """Numbers keep counting past deleted masks until they are renumbered."""
        numbers = [o.number for o in [*self.store.objects.values(), *self.store.deleted.values()]]
        return max(numbers, default=0) + 1

    def sorted_objects(self, deleted: bool = False) -> list[ObjectState]:
        objects = self.store.deleted if deleted else self.store.objects
        return sorted(objects.values(), key=lambda o: o.number)

    def objects_with_score(self, max_score: float) -> list[str]:
        """IDs of the masks scoring at most `max_score` (the doubtful ones), in number order."""
        return [o.object_id for o in self.sorted_objects() if o.score <= max_score + 1e-9]

    def find_duplicates(self, min_iou: float) -> list[tuple[str, str, float]]:
        """Masks that overlap a better-scoring mask by IoU >= `min_iou`, any class.

        Returns (duplicate ID, kept ID, IoU); masks are kept greedily from the highest score,
        so each duplicate points at the mask it duplicates.
        """
        objects = sorted(self.store.objects.values(), key=lambda o: (-o.score, o.number))
        info = []
        for o in objects:
            ys, xs = np.nonzero(o.binary_mask)
            if len(xs) == 0: continue
            info.append((o, (ys.min(), ys.max() + 1, xs.min(), xs.max() + 1), len(xs)))

        kept, duplicates = [], []
        for o, (y0, y1, x0, x1), area in info:
            match = None
            for k, (ky0, ky1, kx0, kx1), karea in kept:
                if o.parent_id is not None or k.parent_id is not None:continue
                # Skip pairs whose boxes don't touch, and compare the rest inside their joint box
                if ky0 >= y1 or y0 >= ky1 or kx0 >= x1 or x0 >= kx1: continue
                # IoU can't reach the threshold when the areas differ too much
                if min(area, karea) < min_iou * max(area, karea): continue
                by0, by1, bx0, bx1 = min(y0, ky0), max(y1, ky1), min(x0, kx0), max(x1, kx1)
                a = o.binary_mask[by0:by1, bx0:bx1]
                b = k.binary_mask[by0:by1, bx0:bx1]
                inter = int(np.count_nonzero(np.logical_and(a, b)))
                iou = inter / (area + karea - inter)
                if iou >= min_iou - 1e-9:
                    match = (k.object_id, iou)
                    break
            if match:
                duplicates.append((o.object_id, *match))
            else:
                kept.append((o, (y0, y1, x0, x1), area))
        return duplicates

    def delete_objects(self, obj_ids: list[str]):
        """Move objects to the deleted list without orphaning imported child IDs."""
        chosen=set(obj_ids)
        removed={o.parent_id for i,o in self.store.objects.items() if i in chosen and
                 o.parent_id is not None and o.part_index==0}
        if any(o.parent_id in removed and o.part_index and i not in chosen
               for i,o in self.store.objects.items()):
            raise ValueError("Select the parent's active parts too before moving it to Deleted.")
        for obj_id in obj_ids:
            if obj_id in self.store.objects:
                self.store.deleted[obj_id] = self.store.objects.pop(obj_id)

    def restore_objects(self, obj_ids: list[str]):
        """Move objects back without restoring a part alone to a missing parent."""
        chosen=set(obj_ids)
        active_parents={o.parent_id for o in self.store.objects.values() if o.parent_id and o.part_index==0}
        restoring={o.parent_id for i,o in self.store.deleted.items() if i in chosen and o.parent_id and o.part_index==0}
        if any(o.parent_id and o.part_index and o.parent_id not in active_parents|restoring
               for i,o in self.store.deleted.items() if i in chosen):
            raise ValueError("Restore the parent mask with its part.")
        for obj_id in obj_ids:
            if obj_id in self.store.deleted:
                self.store.objects[obj_id] = self.store.deleted.pop(obj_id)
                self.store.refined = False

    def renumber(self):
        """Number the objects 1..N again and drop the deleted ones for good."""
        objects = self.sorted_objects()
        for number, obj in enumerate(objects, start=1):
            obj.number = number
        self.store.objects = {obj.object_id: obj for obj in objects}
        self.store.deleted = {}
        self.store.merges = [] # Their merged masks are gone for good
        self.store.clicks = [c for c in self.store.clicks if c.obj_id in self.store.objects]

    def get_candidate_preview(self, candidates: list[ObjectState], selected_index: int | set | list = None):
        """Generate preview image with candidates drawn."""
        if self.current_image is None or not candidates:
            return self.current_image
            
        return draw_candidates(self.current_image, candidates, selected_index)

    def get_candidates_dataframe(self, candidates: list[ObjectState]):
        """Get dataframe for UI list."""
        data = []
        for i, obj in enumerate(candidates):
            # Add ID column (i+1) to match the image labels
            data.append([
                i + 1,              # ID
                obj.class_name,     # Class
                f"{obj.score:.2f}"  # Score
            ])
        return data
        
    def refine_object(self, obj_id: str, point: list[int], label: int, selected_ids: list[str] = None):
        """Record a click on a mask and refine it. `selected_ids`: the selection at that moment."""
        if obj_id not in self.store.objects: return None
        if self.current_image is None: return None
        if self.offline_edit: raise ValueError("SAM inference is disabled in offline editor mode. Select a Brush mode.")
        self.store.clicks.append(ClickRecord(
            obj_id=obj_id, point=list(point), label=label,
            selected=list(selected_ids) if selected_ids is not None else [obj_id]
        ))
        return self._apply_clicks(obj_id)

    def paint_mask(self, obj_id, point, include, radius=5):
        if obj_id not in self.store.objects or self.current_image is None:
            raise ValueError("Select one mask before painting.")
        x,y=map(int,point)
        w,h=self.current_image.size
        if not 0<=x<w or not 0<=y<h or not 1<=int(radius)<=64:
            raise ValueError("Brush center or radius is outside allowed range.")
        if self.offline_edit and any(c.obj_id==obj_id and not c.brush_radius for c in self.store.clicks):
            raise ValueError("Reopen normally to replay this mask's prior SAM clicks.")
        self.store.clicks.append(ClickRecord(obj_id=obj_id,point=[x,y],label=int(bool(include)),
                                            selected=[obj_id],brush_radius=int(radius)))
        return self._apply_clicks(obj_id)

    def _restrict_hierarchy(self, obj, mask):
        if obj.parent_id is None:return np.asarray(mask,dtype=bool)
        result=np.asarray(mask,dtype=bool).copy()
        for other in self.store.objects.values():
            if other.object_id==obj.object_id or other.parent_id is None:continue
            if obj.part_index:
                if other.parent_id==obj.parent_id:
                    if not other.part_index: result &= other.binary_mask
                    else: result &= ~other.binary_mask
            elif not other.part_index and other.parent_id!=obj.parent_id:
                result &= ~other.binary_mask
            elif other.parent_id==obj.parent_id and other.part_index:
                result |= other.binary_mask
        return result

    def _apply_clicks(self, obj_id: str):
        """Replay native SAM prompts, then exact manual paint corrections."""
        obj = self.store.objects[obj_id]
        self.store.refined = False
        clicks = [c for c in self.store.clicks if c.obj_id == obj_id]
        sam_clicks = [c for c in clicks if not c.brush_radius]
        obj.input_points = [list(c.point) for c in sam_clicks]
        obj.input_labels = [c.label for c in sam_clicks]
        if sam_clicks:
            if self.offline_edit:
                # Manual paint remains possible on an existing model-refined mask.
                # Offline mode does not replay historical neural passes.
                if obj.parent_id is None:
                    raise ValueError("This mask has SAM clicks; reopen normally to replay their history.")
                raise ValueError("A mask with SAM clicks needs normal mode before further edits.")
            base=refine_object(self.current_image,obj)
        else:
            base=obj.initial_mask
        result=np.asarray(base,dtype=np.uint8).copy()
        for c in clicks:
            if c.brush_radius:
                cv2.circle(result,tuple(c.point),c.brush_radius,c.label,-1)
        obj.binary_mask=self._restrict_hierarchy(obj,result>0)
        return obj.binary_mask

    def visible_clicks(self) -> list[tuple[int, ClickRecord]]:
        """(index in the history, click) for clicks on masks that aren't deleted."""
        return [(i, c) for i, c in enumerate(self.store.clicks) if c.obj_id in self.store.objects]

    def clicks_for_selection(self, selected_ids) -> list[tuple[int, ClickRecord]]:
        """Clicks made while exactly these masks were selected (ignoring masks deleted since)."""
        current = set(selected_ids or [])
        return [(i, c) for i, c in self.visible_clicks()
                if set(c.selected) & self.store.objects.keys() == current]

    def edit_click(self, index: int, action: str):
        """Change one click of the history: "flip" include/exclude or "delete" it."""
        if not 0 <= index < len(self.store.clicks): return None
        click = self.store.clicks[index]
        if action == "flip":
            click.label = 1 - click.label
        elif action == "delete":
            del self.store.clicks[index]
        else:
            raise ValueError(f"Unknown click action: {action}")
        if click.obj_id in self.store.objects:
            return self._apply_clicks(click.obj_id)
        return None

    def find_nearest_object(self, point: list[int], among: list[str] = None):
        """Return the ID of the object under the point, or else the closest one.

        If several masks cover the point, the smallest one wins.
        `among` limits the search to these object IDs.
        """
        x, y = point
        # Masks by the distance from the point to their box, a lower bound of the real distance,
        # so the exact distance is only computed (inside the box) while it can still win
        boxes = []
        for obj_id, obj in self.store.objects.items():
            if among is not None and obj_id not in among: continue
            box = mask_bbox(obj.binary_mask)
            if box is None: continue
            y0, y1, x0, x1 = box
            dx = max(x0 - x, 0, x - (x1 - 1))
            dy = max(y0 - y, 0, y - (y1 - 1))
            boxes.append((dx * dx + dy * dy, obj_id, box))
        boxes.sort(key=lambda b: b[0])

        best_id, best_key = None, None
        for bound, obj_id, (y0, y1, x0, x1) in boxes:
            if best_key is not None and bound > best_key[0]: break
            ys, xs = np.nonzero(self.store.objects[obj_id].binary_mask[y0:y1, x0:x1])
            distance = int(((xs + x0 - x) ** 2 + (ys + y0 - y) ** 2).min())
            key = (distance, len(xs))
            if best_key is None or key < best_key:
                best_id, best_key = obj_id, key
        return best_id

    def undo_last_refinement(self):
        """Undo the last click on this image, whichever object it refined."""
        clicks = self.visible_clicks()
        if not clicks: return None
        return self.edit_click(clicks[-1][0], "delete")

    def undo_last_point(self, obj_id: str):
        """Undo the last click on one object."""
        clicks = [i for i, c in self.visible_clicks() if c.obj_id == obj_id]
        if not clicks:
            return self.store.objects[obj_id].binary_mask if obj_id in self.store.objects else None
        return self.edit_click(clicks[-1], "delete")

    def remove_object(self, obj_id: str):
        if obj_id in self.store.objects:
            del self.store.objects[obj_id]
            self.store.clicks = [c for c in self.store.clicks if c.obj_id != obj_id]
            return True
        return False

    def revert_object(self, obj_id: str):
        """Revert object to its initial state (before refinement)."""
        if obj_id not in self.store.objects: return None
        self.store.clicks = [c for c in self.store.clicks if c.obj_id != obj_id]
        return self._apply_clicks(obj_id)

    def known_labels(self) -> list[str]:
        """Class names used on any image of this project so far, plus the class name overrides, sorted.

        A label stays listed after its last mask is relabeled, so the number keys of the
        label palette don't shift in the middle of a review (until the project is reloaded).
        """
        if getattr(self, "_seen_labels", (None,))[0] is not self.project:
            self._seen_labels = (self.project, set())
        seen = self._seen_labels[1]
        stores = [*self.project.annotations.values(), self.store]
        seen.update(o.class_name for store in stores for o in store.objects.values())
        seen.update(self.project.class_name_history)
        return sorted(n for n in seen if n)

    def relabel(self, obj_ids: list[str], class_name: str) -> int:
        """Change the class name of these masks on the current image. Returns how many changed."""
        class_name = (class_name or "").strip()
        if not class_name: raise ValueError("Empty label")
        self.known_labels() # Remember the labels about to lose masks, so they keep their numbers
        changed = 0
        for obj_id in obj_ids:
            obj = self.store.objects.get(obj_id)
            if obj and obj.class_name != class_name:
                obj.class_name = class_name
                changed += 1
        return changed

    def get_label_rows(self):
        """Rows for the export label table: [class name, object count, export label]."""
        if self.current_image_path:
            self.project.annotations[self.current_image_path] = self.store
        counts = {}
        for store in self.project.annotations.values():
            for obj in store.objects.values():
                counts[obj.class_name] = counts.get(obj.class_name, 0) + 1
        return [[name, counts[name], self.get_export_label(name)] for name in sorted(counts)]

    def merge_objects(self, obj_ids: list[str]):
        """Make these masks one instance: the lowest-numbered one takes all their pixels
        and keeps its label; the others go to the deleted list. Returns the kept ID or None.

        The merged mask starts fresh (its refinement clicks are dropped), as the result
        of earlier clicks is now part of its initial mask.
        """
        objects = sorted((self.store.objects[i] for i in dict.fromkeys(obj_ids) if i in self.store.objects),
                         key=lambda o: o.number)
        if len(objects) < 2: return None
        if any(o.parent_id is not None for o in objects):
            raise ValueError("Merge of hierarchical masks is disabled; edit each part or parent independently.")
        target, others = objects[0], objects[1:]
        merged = {o.object_id for o in objects}
        # Everything undo_merge needs to put it back
        self.store.merges.append({
            "target": target.object_id,
            "others": [o.object_id for o in others],
            "numbers": [o.number for o in objects],
            "before": {k: getattr(target, k) for k in
                       ("binary_mask", "initial_mask", "input_points", "input_labels", "score", "anchor_box")},
            "clicks": [(i, c) for i, c in enumerate(self.store.clicks) if c.obj_id in merged],
            "refined": self.store.refined,
        })
        mask = np.logical_or.reduce([o.binary_mask.astype(bool) for o in objects])
        ys, xs = np.nonzero(mask)
        target.binary_mask = mask
        target.initial_mask = mask.copy()
        target.input_points, target.input_labels = [], []
        target.score = max(o.score for o in objects)
        if len(xs):
            target.anchor_box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        self.store.refined = False
        self.store.clicks = [c for c in self.store.clicks if c.obj_id not in merged]
        self.delete_objects([o.object_id for o in others])
        return target.object_id

    def replace_mask(self, obj_id: str, mask: np.ndarray):
        """Give an object a new outline from Nano Banana 3. Its clicks refined the old one: they go."""
        obj = self.store.objects[obj_id]
        ys, xs = np.nonzero(mask)
        obj.binary_mask = mask
        obj.initial_mask = mask
        obj.anchor_box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        obj.input_points, obj.input_labels = [], []
        obj.recut = True
        self.store.clicks = [c for c in self.store.clicks if c.obj_id != obj_id]
        self.store.refined = False

    def replace_with(self, obj_ids: list[str], masks: list[np.ndarray], class_name: str, min_iou: float = 0.5) -> list[str]:
        """Put new objects from Nano Banana 3 in place of these ones, which go to Deleted.
        Those that another mask of the image already covers are left out. Returns the new IDs."""
        kept = [o.binary_mask for i, o in self.store.objects.items() if i not in obj_ids]
        new = []
        for mask in masks:
            if any(mask_iou(mask, k) >= min_iou for k in kept): continue
            ys, xs = np.nonzero(mask)
            box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
            new.append(ObjectState(score=1.0, class_name=class_name, anchor_box=box, binary_mask=mask,
                                   initial_mask=mask, recut=True))
        if not new: return []
        self.delete_objects(obj_ids)
        return self.add_candidates_to_store(new, range(len(new)))

    def undo_merge(self):
        """Undo the newest merge on this image: the kept mask gets its old shape back and the
        merged ones return from the deleted list. Returns the record, or None if there is none.
        Raises ValueError when the kept mask was deleted since."""
        if not self.store.merges: return None
        record = self.store.merges[-1]
        target = self.store.objects.get(record["target"])
        if target is None:
            raise ValueError("The merged mask was deleted; restore it first.")
        self.store.merges.pop()
        for key, value in record["before"].items():
            setattr(target, key, value)
        self.restore_objects([i for i in record["others"] if i in self.store.deleted])
        for index, click in record["clicks"]:
            self.store.clicks.insert(min(index, len(self.store.clicks)), click)
        self.store.refined = record["refined"]
        return record

    def refine_masks(self, progress=None) -> dict:
        """Post-processing for every mask of the image (Refine Masks), safe to repeat:

        1. An include point at the center of the mask's visible part (where its number is drawn),
           then SAM again. Skipped when an include point is already there, for masks made
           of several regions (merged masks), which SAM would turn into one, and for masks
           re-cut by Nano Banana 3, which SAM got wrong before.
        2. Morphological hole filling (closing, then enclosed holes).

        Returns counts: {"masks", "sam", "filled_px"}.
        """
        from .view_helpers import inner_point, stack_masks
        if self.offline_edit:raise ValueError("Bulk SAM3 refinement is unavailable in the offline editor.")
        objects = [o for o in self.sorted_objects() if o.parent_id is None]
        stats = {"masks": len(objects), "sam": 0, "filled_px": 0}
        if self.current_image is None or not objects: return stats
        owner = stack_masks([o.binary_mask for o in objects], self.current_image.size[::-1])
        near = max(4, max(self.current_image.size) // 200) # "already there" distance, px
        for i, obj in enumerate(objects):
            if progress: progress((i, len(objects)), desc=f"Refining #{obj.number}")
            box = mask_bbox(obj.binary_mask)
            if box is None: continue
            y0, y1, x0, x1 = box
            center = (inner_point(owner[y0:y1, x0:x1] == i, (x0, y0))
                      or inner_point(obj.binary_mask[y0:y1, x0:x1], (x0, y0)))
            have = [c for c in self.store.clicks if c.obj_id == obj.object_id and c.label == 1]
            close = any(abs(c.point[0] - center[0]) <= near and abs(c.point[1] - center[1]) <= near for c in have)
            if not close and not obj.recut and region_count(obj.binary_mask) == 1:
                self.store.clicks.append(ClickRecord(obj_id=obj.object_id, point=list(center), label=1,
                                                     selected=[obj.object_id], auto=True))
                self._apply_clicks(obj.object_id)
                stats["sam"] += 1
            before = int(np.count_nonzero(obj.binary_mask))
            obj.binary_mask = fill_holes(obj.binary_mask)
            stats["filled_px"] += int(np.count_nonzero(obj.binary_mask)) - before
        self.store.refined = True
        return stats

    def remove_small_regions(self, obj_ids: list[str], min_area: int) -> dict:
        """Remove the separate bits smaller than `min_area` px from these masks.

        A mask made only of such bits is moved to Deleted instead (it can be restored).
        Returns counts: {"masks": changed masks, "regions": bits removed, "px": pixels removed,
        "deleted": IDs moved to Deleted}.
        """
        stats = {"masks": 0, "regions": 0, "px": 0, "deleted": []}
        for obj_id in obj_ids:
            obj = self.store.objects.get(obj_id)
            if obj is None: continue
            small, boxes = small_regions(obj.binary_mask, min_area)
            if not boxes: continue
            stats["regions"] += len(boxes)
            stats["px"] += int(np.count_nonzero(small))
            if np.array_equal(small, obj.binary_mask.astype(bool)):
                stats["deleted"].append(obj_id)
                continue
            obj.binary_mask = self._restrict_hierarchy(obj,obj.binary_mask.astype(bool) & ~small)
            stats["masks"] += 1
        if stats["deleted"]:
            self.delete_objects(stats["deleted"])
        return stats

    def get_export_label(self, class_name: str) -> str:
        return self.project.label_map.get(class_name, class_name)

    def set_label_rows(self, rows):
        """Store the edited export labels. An empty label falls back to the class name."""
        for class_name, _, label in rows or []:
            label = str(label or "").strip()
            if label and label != class_name:
                self.project.label_map[class_name] = label
            else:
                self.project.label_map.pop(class_name, None)

    @staticmethod
    def _mask_line(mask: np.ndarray, w: int, h: int) -> str | None:
        """YOLO segmentation coordinates of a mask, or None if it has no usable outline."""
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        # One polygon per object: separate regions (e.g. merged masks) stay one instance
        points = join_contours(contours).flatten()
        if len(points) < 6:  # Need at least 3 points
            return None
        coords = []
        for i in range(0, len(points), 2):
            coords.append(f"{max(0, min(1, points[i] / w)):.6f}")
            coords.append(f"{max(0, min(1, points[i + 1] / h)):.6f}")
        return " ".join(coords)

    @staticmethod
    def _bbox_line(mask: np.ndarray, w: int, h: int) -> str | None:
        """YOLO detection coordinates (cx cy w h) of the box around every pixel of a mask."""
        ys, xs = np.nonzero(mask)
        if len(xs) == 0:
            return None
        # Pixel edges: a mask covering columns 10..19 spans x 10 to 20
        x1, x2 = xs.min(), xs.max() + 1
        y1, y2 = ys.min(), ys.max() + 1
        values = [(x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h]
        return " ".join(f"{max(0.0, min(1.0, v)):.6f}" for v in values)

    def export_data(self, output_dir: str, purge: bool = False, zip_output: bool = False,
                    formats=EXPORT_FORMATS[:1]):
        """Export all images and annotations in the playlist as YOLO datasets.

        formats: any of EXPORT_FORMATS. "mask" writes segmentation polygons, "bbox" detection
        boxes. One format goes straight into output_dir; with both, each gets its own
        dataset folder (output_dir/mask, output_dir/bbox), since YOLO keeps one kind per dataset.
        """
        formats = [f for f in EXPORT_FORMATS if f in (formats or [])]
        if not formats:
            return None, "Choose at least one thing to export (Mask or BBox)."

        # Ensure current state is saved
        if self.current_image_path:
            self.project.annotations[self.current_image_path] = self.store

        if not self.project.annotations:
            return None, "No annotations to export."

        # Structure (per dataset):
        # dataset_dir/
        #   data.yaml
        #   images/
        #     train/
        #   labels/
        #     train/
        if purge:
            if os.path.exists(output_dir):
                shutil.rmtree(output_dir)

        dataset_dirs = {fmt: output_dir if len(formats) == 1 else os.path.join(output_dir, fmt)
                        for fmt in formats}
        for dataset_dir in dataset_dirs.values():
            os.makedirs(os.path.join(dataset_dir, "images", "train"), exist_ok=True)
            os.makedirs(os.path.join(dataset_dir, "labels", "train"), exist_ok=True)

        # Collect all unique class names to build map
        all_class_names = set()
        for store in self.project.annotations.values():
            for obj in store.objects.values():
                all_class_names.add(self.get_export_label(obj.class_name))

        class_list = sorted(all_class_names)
        class_map = {name: i for i, name in enumerate(class_list)}
        to_line = {"mask": self._mask_line, "bbox": self._bbox_line}

        exported_count = 0
        box_count = 0

        for path, store in self.project.annotations.items():
            if not store.objects:
                continue

            filename = os.path.basename(path)
            label_filename = os.path.splitext(filename)[0] + ".txt"

            # We need image size for normalization.
            try:
                with Image.open(path) as img:
                    w, h = img.size
            except:
                print(f"Could not read image size for {path}")
                continue

            for fmt, dataset_dir in dataset_dirs.items():
                shutil.copy2(path, os.path.join(dataset_dir, "images", "train", filename))
                lines = []
                for obj in store.objects.values():
                    coords = to_line[fmt](obj.binary_mask, w, h)
                    if coords is None:
                        continue
                    lines.append(f"{class_map[self.get_export_label(obj.class_name)]} {coords}")
                if fmt == "bbox":
                    box_count += len(lines)
                with open(os.path.join(dataset_dir, "labels", "train", label_filename), "w") as f:
                    f.write("\n".join(lines))

            exported_count += 1

        # Create data.yaml
        # yaml.safe_dump quotes names that aren't valid YAML as they are
        for dataset_dir in dataset_dirs.values():
            with open(os.path.join(dataset_dir, "data.yaml"), "w", encoding="utf-8") as f:
                yaml.safe_dump(
                    {"names": dict(enumerate(class_list)), "path": ".", "train": "images/train"},
                    f, sort_keys=False, allow_unicode=True
                )

        kinds = " + ".join({"mask": "masks", "bbox": f"bboxes ({box_count} boxes)"}[f] for f in formats)
        msg = f"Exported {exported_count} images ({kinds}) to {output_dir}"
        if len(formats) > 1:
            msg += f" in folders: {', '.join(formats)}"
        
        if zip_output:
            # Determine zip name based on project name if available
            zip_name = "dataset"
            if self.active_project_path:
                # Extract project name from path (e.g., "saved_projects/my_project.json" -> "my_project")
                zip_name = os.path.splitext(os.path.basename(self.active_project_path))[0]
            
            # Create a temp folder for staging the zip
            parent_dir = os.path.dirname(os.path.abspath(output_dir))
            temp_dir = os.path.join(parent_dir, "temp")
            os.makedirs(temp_dir, exist_ok=True)
            
            base_name = os.path.join(temp_dir, zip_name)
            
            # Create zip in temp folder
            zip_file = shutil.make_archive(base_name, 'zip', output_dir)
            
            # Clear output_dir
            for item in os.listdir(output_dir):
                item_path = os.path.join(output_dir, item)
                if os.path.isfile(item_path) or os.path.islink(item_path):
                    os.unlink(item_path)
                elif os.path.isdir(item_path):
                    shutil.rmtree(item_path)
            
            # Move zip to output_dir
            final_name = f"{zip_name}.zip"
            final_path = os.path.join(output_dir, final_name)
            shutil.move(zip_file, final_path)
            
            # Remove temp folder
            shutil.rmtree(temp_dir)
            
            msg += f" and zipped to {final_name} (original files deleted)"
            
        return None, msg

    def save_project(self, file_path: str):
        """Save project state to JSON and bundle images."""
        import json
        import os
        import shutil
        from .utils import mask_to_polygons
        from .native_parts import encode_mask
        
        # Ensure current state is saved
        if self.current_image_path:
            self.project.annotations[self.current_image_path] = self.store
            
        # Create assets directory
        base_dir = os.path.dirname(file_path)
        project_name = os.path.splitext(os.path.basename(file_path))[0]
        assets_dir_name = f"{project_name}_assets"
        assets_dir = os.path.join(base_dir, assets_dir_name)
        os.makedirs(assets_dir, exist_ok=True)
        
        # Map original paths to relative paths
        path_map = {} # original -> relative
        new_playlist = []
        
        # Process playlist
        for original_path in self.project.playlist:
            filename = os.path.basename(original_path)
            # Handle duplicate filenames by prepending index if needed? 
            # For now assume unique filenames or just overwrite (simple)
            # Better: check collision
            
            dest_path = os.path.join(assets_dir, filename)
            
            # Copy file if it doesn't exist or if we want to ensure it's there
            try:
                if not os.path.exists(dest_path) or os.path.abspath(original_path) != os.path.abspath(dest_path):
                    shutil.copy2(original_path, dest_path)
            except Exception as e:
                print(f"Warning: Failed to copy {original_path} to {dest_path}: {e}")
            
            # Store relative path
            relative_path = os.path.join(assets_dir_name, filename)
            path_map[original_path] = relative_path
            new_playlist.append(relative_path)
            
        data = {
            "playlist": new_playlist,
            "current_index": self.project.current_index,
            "prompt_history": self.project.prompt_history,
            "class_name_history": self.project.class_name_history,
            "label_map": self.project.label_map,
            "annotations": {},
            "deleted": {}, # Deleted masks per image, kept until renumbered
            "import_review": {},
            "clicks": {}, # Refinement click history per image
            "refined": [] # Images where Refine Masks is up to date
        }
        
        for path, store in self.project.annotations.items():
            # Get the new relative path key
            new_key = path_map.get(path)
            if not new_key:
                # If annotation exists for a file not in playlist (shouldn't happen but safe fallback)
                filename = os.path.basename(path)
                new_key = os.path.join(assets_dir_name, filename)
                
            def objects_to_data(objects):
                return {obj_id: {
                    "object_id": obj.object_id,
                    "number": obj.number,
                    "score": obj.score,
                    "class_name": obj.class_name,
                    "anchor_box": obj.anchor_box,
                    "input_points": obj.input_points,
                    "input_labels": obj.input_labels,
                    "recut": obj.recut,
                    **({"mask_png": encode_mask(obj.binary_mask),
                        "initial_png": encode_mask(obj.initial_mask if obj.initial_mask is not None else obj.binary_mask),
                        "parent_id":obj.parent_id,"part_index":obj.part_index,"review_flags":obj.review_flags}
                       if obj.parent_id is not None or any(c.obj_id==obj_id and c.brush_radius for c in store.clicks)
                       else {"polygons": mask_to_polygons(obj.binary_mask)})
                } for obj_id, obj in objects.items()}

            data["annotations"][new_key] = objects_to_data(store.objects)
            if store.import_review:data["import_review"][new_key]=store.import_review
            if store.deleted:
                data["deleted"][new_key] = objects_to_data(store.deleted)
            if store.clicks:
                data["clicks"][new_key] = [c.model_dump() for c in store.clicks]
            if store.refined:
                data["refined"].append(new_key)
            
        try:
            import tempfile
            with tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",dir=base_dir or ".",
                                             suffix=".json.tmp",delete=False) as f:
                tmp_path=f.name
                json.dump(data, f, indent=2, ensure_ascii=False)
            os.replace(tmp_path,file_path)
            
            # Update active project path
            self.active_project_path = file_path
            remember_last_project(file_path)

            return True, f"Project saved to {file_path} (Images bundled in {assets_dir_name})"
        except Exception as e:
            return False, f"Failed to save project: {e}"

    def load_project(self, file_path: str):
        """Load project state from JSON."""
        import json
        import os
        from .utils import polygons_to_mask
        from .native_parts import decode_mask, imported_class_name
        
        try:
            with open(file_path, 'r',encoding='utf-8-sig') as f:
                data = json.load(f)
        except Exception as e:
            return False, f"Failed to load file: {e}"
            
        base_dir = os.path.dirname(file_path)
        
        # Reconstruct absolute paths for playlist
        loaded_playlist = []
        for rel_path in data.get("playlist", []):
            abs_path = os.path.abspath(os.path.join(base_dir, rel_path))
            loaded_playlist.append(abs_path)
            
        # Rebuild without mutating the current editor if an exact mask is corrupt.
        loaded_project = ProjectState(
            playlist=loaded_playlist,
            current_index=data.get("current_index", -1),
            prompt_history=data.get("prompt_history", []),
            class_name_history=data.get("class_name_history", []),
            label_map=data.get("label_map", {})
        )
        
        # Restore Annotations
        missing_files = []
        deleted_data = data.get("deleted", {})
        clicks_data = data.get("clicks", {})
        refined_keys = set(data.get("refined", []))
        migrated_classes = {}
        for rel_path, objects_data in data.get("annotations", {}).items():
            abs_path = os.path.abspath(os.path.join(base_dir, rel_path))
            store = GlobalStore(image_path=abs_path,import_review=data.get("import_review",{}).get(rel_path,{}))
            
            # Need image size to restore masks
            try:
                with Image.open(abs_path) as img:
                    w, h = img.size
            except:
                print(f"Warning: Could not read image {abs_path} during load. Skipping masks.")
                missing_files.append(abs_path)
                continue
                
            def data_to_objects(objects_data):
                objects = {}
                for obj_id, obj_data in objects_data.items():
                    # Reconstruct mask
                    polygons = obj_data.get("polygons", [])
                    mask = decode_mask(obj_data["mask_png"],(w,h)) if "mask_png" in obj_data else polygons_to_mask(polygons,w,h)
                    initial = decode_mask(obj_data["initial_png"],(w,h)) if "initial_png" in obj_data else mask.copy()

                    old_name=obj_data["class_name"]
                    class_name=imported_class_name(old_name,obj_data.get("parent_id"),obj_data.get("part_index"),
                                                   store.import_review.get("source"))
                    if class_name!=old_name: migrated_classes[old_name]=class_name
                    objects[obj_id] = ObjectState(
                        object_id=obj_data["object_id"],
                        number=obj_data.get("number", 0),
                        score=obj_data["score"],
                        class_name=class_name,
                        anchor_box=obj_data["anchor_box"],
                        binary_mask=mask,
                        initial_mask=initial,
                        parent_id=obj_data.get("parent_id"),
                        part_index=obj_data.get("part_index"),
                        review_flags=obj_data.get("review_flags",[]),
                        input_points=obj_data.get("input_points", []),
                        input_labels=obj_data.get("input_labels", []),
                        recut=obj_data.get("recut", False)
                    )
                return objects

            try:
                store.objects = data_to_objects(objects_data)
                store.deleted = data_to_objects(deleted_data.get(rel_path, {}))
            except Exception as e:
                return False, f"Invalid mask in project: {e}"
            store.refined = rel_path in refined_keys
            if rel_path in clicks_data:
                store.clicks = [ClickRecord(**c) for c in clicks_data[rel_path]]
            else:
                # Projects saved before the history existed: one entry per saved point
                store.clicks = [
                    ClickRecord(obj_id=obj.object_id, point=list(pt), label=lbl, selected=[obj.object_id])
                    for obj in [*store.objects.values(), *store.deleted.values()]
                    for pt, lbl in zip(obj.input_points, obj.input_labels)
                ]
            # Projects saved before numbering existed: number in saved order
            if any(obj.number == 0 for obj in store.objects.values()):
                for number, obj in enumerate(store.objects.values(), start=1):
                    obj.number = number

            loaded_project.annotations[abs_path] = store

        surviving={o.class_name for store in loaded_project.annotations.values()
                   for o in (*store.objects.values(),*store.deleted.values())}
        for old_name,new_name in migrated_classes.items():
            if old_name in surviving: continue
            loaded_project.class_name_history=list(dict.fromkeys(
                new_name if x==old_name else x for x in loaded_project.class_name_history))
            old_export=loaded_project.label_map.pop(old_name,None)
            if old_export is not None:
                loaded_project.label_map.setdefault(new_name,new_name if old_export==old_name else old_export)
        self.project=loaded_project
        self.current_image,self.current_image_path=None,None
        self.store=GlobalStore()
        # Load current image
        if self.project.current_index >= 0:
            self.load_image_at_index(self.project.current_index)
            
        msg = f"Project loaded from {file_path}"
        if missing_files:
            msg += f". Warning: {len(missing_files)} images not found (annotations skipped)."
            
        # Update active project path
        self.active_project_path = file_path
        remember_last_project(file_path)

        return True, msg

    def get_all_masks(self):
        return [(obj.binary_mask, f"{obj.class_name}") for obj in self.store.objects.values()]
        
    def get_object_mask(self, obj_id):
        if obj_id in self.store.objects:
            return self.store.objects[obj_id].binary_mask
        return None

    def clean_and_export_dataset(self, dataset_path, tolerance_ratio=0.000805, min_area_ratio=0.000219):
        """Clean, validate, and zip a YOLO dataset."""
        manager = DatasetManager(dataset_path)
        
        # 1. Remove Zone.Identifier files
        manager.remove_zone_identifiers()
        
        # 2. Clean dataset (in-place)
        print(f"Cleaning dataset at {dataset_path}...")
        stats = manager.cleanup_dataset(tolerance_ratio, min_area_ratio)
        
        # 3. Finalize (Validation folders + Zip)
        print("Finalizing dataset...")
        zip_path = manager.finalize_dataset(create_zip=True)
        
        return stats, zip_path

# Global Controller
controller = AppController()
