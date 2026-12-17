"""Independent native alignment/edit/reopen regression. No model inference."""
import importlib
import json
import sys
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps

BASE = "src.sam3_annotation_tool"


def _no_inference(*args, **kwargs):
    raise AssertionError("Import, brush editing and reopen must not invoke inference")


def _load_editor(test_case):
    name = BASE + ".inference"
    stub = ModuleType(name)
    stub.search_objects = stub.segment_points = stub.refine_object = _no_inference
    # Keep imports scoped: other test modules must not inherit fake model backends.
    extra = {name: stub}
    try:
        import torch  # noqa: F401
    except ImportError:
        extra["torch"] = ModuleType("torch")
    scope = patch.dict(sys.modules, extra)
    scope.start()
    test_case.addCleanup(scope.stop)
    controller = importlib.import_module(BASE + ".controller")
    native_parts = importlib.import_module(BASE + ".native_parts")
    return controller.AppController, native_parts.import_project


def _bytes(mask):
    stream = BytesIO()
    Image.fromarray(mask.astype(np.uint8) * 255).save(stream, "PNG")
    return stream.getvalue()


class TestNativePartsIndependent(unittest.TestCase):
    def setUp(self):
        self.Controller, self.import_parts = _load_editor(self)
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.photo = self.base / "input.jpg"
        raw = np.zeros((22, 32, 3), np.uint8)
        raw[:11, :16] = (240, 40, 50)
        exif = Image.Exif()
        exif[274] = 6  # Raw 32 x 22, visually oriented 22 x 32.
        Image.fromarray(raw).save(self.photo, exif=exif)
        self.parts = self.base / "parts.zip"

        self.masks = {}
        owner = np.zeros((32, 22), np.uint16)
        records = []
        for parent, (x, y) in [(10, (12, 18)), (2, (12, 2)), (1, (2, 2))]:
            fruit = np.zeros(owner.shape, bool)
            fruit[y + 6:y + 9, x:x + 6] = True
            leaf = np.zeros_like(fruit)
            leaf[y:y + 5, x:x + 5] = True
            leaf[y + 1:y + 4, x + 1:x + 4] = False
            leaf[y + 5, x + 6] = True  # Singleton disconnected component; contour needs >=3 points.
            whole = fruit | leaf
            owner[whole] = parent
            self.masks[str(parent)] = whole
            self.masks[f"{parent}-1"] = fruit
            self.masks[f"{parent}-2"] = leaf
            records.append({
                "id": parent, "bbox_xyxy": [x, y, x + 7, y + 9],
                "flags": ["needs_review"] if parent == 1 else [],
                "parts": [
                    {"id": f"{parent}-2", "label": "leaf", "pixels": int(leaf.sum())},
                    {"id": f"{parent}-1", "label": "fruit", "pixels": int(fruit.sum())},
                ]
            })
        manifest = {"mode": "parts-level mode", "width": 22, "height": 32,
                    "status": "draft_review_required", "unassigned": [], "instances": records}
        with ZipFile(self.parts, "w") as archive:
            archive.writestr("parts.json", json.dumps(manifest))
            for label, m in reversed(list(self.masks.items())):
                archive.writestr(label + ".png", _bytes(m))
            buf = BytesIO()
            Image.fromarray(owner).save(buf, "PNG")
            archive.writestr("owner.png", buf.getvalue())

    def test_import_edit_selected_part_exact_reopen(self):
        controller = self.Controller()
        self.import_parts(controller, str(self.photo), str(self.parts))
        self.assertEqual(controller.current_image.size, (22, 32))
        with Image.open(self.photo) as raw:
            np.testing.assert_array_equal(np.asarray(controller.current_image),
                                          np.asarray(ImageOps.exif_transpose(raw).convert("RGB")))
        ordered = controller.sorted_objects()
        objects = {o.display_id: o for o in ordered}
        self.assertEqual(list(objects), ["1", "1-1", "1-2", "2", "2-1", "2-2", "10", "10-1", "10-2"])
        for key, expected in self.masks.items():
            np.testing.assert_array_equal(objects[key].binary_mask, expected, err_msg=key)
            self.assertIsInstance(objects[key].number, int)
        target_id = objects["1-2"].object_id
        self.assertNotEqual(target_id, objects["2-2"].object_id)
        before = {key: o.binary_mask.copy() for key, o in objects.items()}
        controller.paint_mask(target_id, [2, 2], include=False, radius=1)
        after = {o.display_id: o.binary_mask.copy() for o in controller.sorted_objects()}
        self.assertFalse(after["1-2"][2, 2])
        self.assertTrue(after["1-2"][7, 8])
        self.assertFalse(after["1-2"][4, 4])
        for key in before.keys() - {"1-2"}:
            np.testing.assert_array_equal(after[key], before[key], err_msg=key)
        project = self.base / "qa.json"
        ok, message = controller.save_project(str(project))
        self.assertTrue(ok, message)
        self.photo.unlink()  # The project, not the external images or parts ZIP, must reopen.
        self.parts.unlink()
        restored = self.Controller()
        ok, message = restored.load_project(str(project))
        self.assertTrue(ok, message)
        self.assertEqual(restored.current_image.size, (22, 32))
        reopened = {o.display_id: o for o in restored.sorted_objects()}
        self.assertEqual(list(reopened), list(objects))
        for key, original in objects.items():
            self.assertEqual(reopened[key].object_id, original.object_id)
            self.assertEqual(reopened[key].review_flags, original.review_flags)
            np.testing.assert_array_equal(reopened[key].binary_mask, after[key], err_msg=key)

    def test_legacy_polygon_project_still_opens_with_numeric_display(self):
        legacy_img = self.base / "legacy.png"
        Image.new("RGB", (9, 11)).save(legacy_img)
        project = self.base / "legacy.json"
        project.write_text(json.dumps({
            "playlist": ["legacy.png"], "current_index": 0,
            "annotations": {"legacy.png": {
                "legacy": {"object_id": "legacy", "class_name": "old", "score": 0.7,
                           "anchor_box": [1, 1, 4, 4],
                           "polygons": [[1, 1, 4, 1, 4, 4, 1, 4]]}
            }}
        }))
        controller = self.Controller()
        ok, message = controller.load_project(str(project))
        self.assertTrue(ok, message)
        restored, = controller.sorted_objects()
        self.assertEqual((restored.object_id, restored.number, restored.display_id), ("legacy", 1, "#1"))
        self.assertEqual(int(restored.binary_mask.sum()), 16)
