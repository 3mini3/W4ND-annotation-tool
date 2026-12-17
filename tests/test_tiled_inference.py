"""Synthetic selector tests; no torch, model weights, or network required."""
import unittest
import weakref
from unittest.mock import patch

import numpy as np
from PIL import Image

from src.sam3_annotation_tool.schemas import ObjectState, SelectorInput, PromptItem
from src.sam3_annotation_tool.tiled_inference import search_tiled


def obj(mask, score=0.65, label="fruit"):
    return ObjectState(score=score, class_name=label, anchor_box=[0]*4,
                       binary_mask=mask, initial_mask=mask)


class TileTests(unittest.TestCase):
    def setUp(self):
        self.ids = np.zeros((15, 21), dtype=np.uint8)
        self.ids[3:9, 7:9] = 1
        self.ids[3:9, 9:11] = 2
        self.ids[14, 20] = 3
        self.request = SelectorInput(image=Image.fromarray(self.ids), text="fruit")

    def predict(self, request):
        self.assertIsNone(request.crop_box)
        ids = np.asarray(request.image)
        return [obj(ids == n) for n in np.unique(ids) if n]

    def test_small_image_single_call(self):
        calls = []
        result = search_tiled(self.request, lambda req: calls.append(req) or self.predict(req))
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(result), 3)
        self.assertIs(calls[0].image, self.request.image)

    def test_nondivisible_adjacent_seam_and_last_pixel(self):
        out = search_tiled(self.request, self.predict, tile_size=12)
        self.assertEqual(len(out), 3)
        self.assertEqual(sorted(o.anchor_box for o in out),
                         [[7,3,8,8], [9,3,10,8], [20,14,20,14]])
        for n in (1, 2, 3):
            self.assertTrue(any(np.array_equal(o.binary_mask, self.ids == n) for o in out))
        self.assertEqual(len({o.object_id for o in out}), 3)

    def test_crop_presets_and_offsets(self):
        self.request.crop_box = [8, 2, 40, 12]
        self.request.prompts = [PromptItem(prompt="berry")]
        def predict(req):
            self.assertEqual(req.prompts[0].prompt, "berry")
            return self.predict(req)
        out = search_tiled(self.request, predict, tile_size=12)
        self.assertEqual(sorted(o.anchor_box for o in out), [[8,3,8,8], [9,3,10,8]])
        self.assertEqual(self.request.crop_box, [8,2,40,12])
        self.assertTrue(all(o.binary_mask.shape == self.ids.shape for o in out))

    def test_partial_high_score_copy_loses_to_complete_mask(self):
        ids = np.zeros((8, 21), dtype=np.uint8)
        ids[2:6, 11:18] = 1
        self.request.image = Image.fromarray(ids)
        def predict(req):
            mask = np.asarray(req.image) > 0
            return [obj(mask, 0.99 if mask.sum() == 4 else 0.60)]
        out = search_tiled(self.request, predict, tile_size=12)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].score, 0.60)
        np.testing.assert_array_equal(out[0].binary_mask, ids)

    def test_class_aware_confidence_and_previous_tile_released(self):
        self.request.image = self.request.image.crop((0, 0, 21, 10))
        refs = []
        def predict(req):
            self.assertTrue(all(ref() is None for ref in refs))
            mask = np.asarray(req.image) == 2
            refs.append(weakref.ref(mask))
            return [obj(mask, 0.5 + 0.1*len(refs)), obj(mask, label="leaf")]
        out = search_tiled(self.request, predict, tile_size=12)
        self.assertEqual(len(refs), 2)
        self.assertEqual(sorted(o.class_name for o in out), ["fruit", "leaf"])
        # Prefer intact object over an edge copy even with lower confidence.
        self.assertEqual(next(o.score for o in out if o.class_name == "fruit"), 0.6)

    def test_invalid_input_never_calls_model(self):
        for changes in (dict(input_boxes=[[1,1,2,2]]), dict(text=" "), dict(crop_box=[1,1,1,2])):
            with self.assertRaises(ValueError):
                search_tiled(self.request.model_copy(update=changes), lambda _: self.fail())

    def test_failure_propagates_without_partial_results(self):
        calls = []
        def predict(req):
            calls.append(req.image.size)
            if len(calls) == 2:
                raise RuntimeError("test OOM")
            return self.predict(req)
        with self.assertRaisesRegex(RuntimeError, "test OOM"):
            search_tiled(self.request, predict, tile_size=12)
        self.assertEqual(calls, [(12,12), (12,12)])

    def test_dense_output_limit_applies_after_deduplication(self):
        setting = "src.sam3_annotation_tool.tiled_inference.MAX_OUTPUT_MASK_BYTES"
        with patch(setting, self.ids.size * 3):
            self.assertEqual(len(search_tiled(self.request, self.predict, tile_size=12)), 3)
        with patch(setting, self.ids.size * 3 - 1):
            with self.assertRaisesRegex(MemoryError, "Select a smaller crop"):
                search_tiled(self.request, self.predict, tile_size=12)

    def test_tiny_duplicate_keeps_high_confidence(self):
        ids = np.zeros((8, 21), dtype=np.uint8)
        ids[3, 10] = 1
        self.request.image = Image.fromarray(ids)
        scores = iter([0.61, 0.93])
        out = search_tiled(self.request,
                           lambda req: [obj(np.asarray(req.image) > 0, next(scores))],
                           tile_size=12)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].score, 0.93)
        self.assertEqual(out[0].anchor_box, [10,3,10,3])
