"""Molmo3 (Ai2) as the text-prompt segmentation model, instead of SAM3's selector.

Chosen at startup (`python app.py --model molmo3-8b-4bit`). Molmo3 is a vision-language model
that answers "Segment every ..." with one mask per object (COCO RLE). SAM3's text model is
then not loaded; only the SAM3 tracker stays, for click refinement, point prompts and
Refine Masks (see inference.load_models).

Ai2 publishes fp32 weights only (4B: 19.5 GB, 8B: 34.8 GB on disk), so the 4/8-bit choices
quantize them with bitsandbytes while loading. Needs transformers >= 5.2 (trust_remote_code).
"""
import os
from typing import Optional

import numpy as np
from PIL import Image

from .schemas import ObjectState

SAM3 = "sam3"
# Startup choice -> (Hugging Face repo, pinned revision, quantization: "4bit", "8bit" or None = bf16)
# The revision is pinned because the model runs Ai2's remote code.
_REV_4B = "59552be9728184f8ed4a852100119619032ee864"
_REV_8B = "c142d44cd6a01715a847701b4e6c6c40a5476590"
MOLMO_MODELS = {
    "molmo3-8b-4bit": ("allenai/Molmo3-8B", _REV_8B, "4bit"),  # ~6 GB VRAM
    "molmo3-4b-8bit": ("allenai/Molmo3-4B", _REV_4B, "8bit"),  # ~5 GB VRAM
    "molmo3-4b-4bit": ("allenai/Molmo3-4B", _REV_4B, "4bit"),  # ~3 GB VRAM
    "molmo3-4b": ("allenai/Molmo3-4B", _REV_4B, None),         # ~16 GB VRAM
    "molmo3-8b": ("allenai/Molmo3-8B", _REV_8B, None),         # ~24 GB VRAM
}
MODEL_CHOICES = [SAM3, *MOLMO_MODELS]

# Only the text decoder (model.transformer) is quantized. The vision encoder, connector and the
# pointing / mask heads stay bf16: they are small and the masks depend on them.
# transformers matches these as regexes from the start of each module name.
SKIP_QUANT = [r"model\.(?!transformer\.)", "lm_head"]

# What Molmo3 is asked for each text prompt
PROMPT = "Segment every {}."
MAX_NEW_TOKENS = 512

# Image crops Molmo3 looks at (the model's default is 8). Fewer crops use less GPU memory: on an
# 8 GB GPU with the 8B model, 8 crops overflow into shared memory and a search takes minutes.
MAX_CROPS = int(os.environ.get("MOLMO_MAX_CROPS", "4"))

# Quantized models saved after their first load (see `load`), relative to the working directory
LOCAL_MODELS_DIR = "local_models"

_MODEL = None
_PROCESSOR = None


def is_molmo(model_name: Optional[str]) -> bool:
    return model_name in MOLMO_MODELS


def _embeddings_on_cpu(model):
    """Move the word embeddings (~1.2 GB for 8B) to the CPU and look tokens up there.

    Molmo3's embedding concatenates its two tables on every call: a full copy of the
    vocabulary, on the GPU, each step. Looking up only the rows needed, on the CPU,
    saves that spike and the table itself; it's a lookup, so the CPU is fast enough."""
    import torch
    import types
    import torch.nn.functional as F
    wte = model.model.transformer.wte
    gpu = wte.embedding.device
    wte.embedding.data = wte.embedding.data.cpu()
    wte.new_embedding.data = wte.new_embedding.data.cpu()
    torch.cuda.empty_cache()

    def forward(self, x):
        ids = x.cpu()
        n = self.embedding.shape[0]
        out = torch.empty(*ids.shape, self.embedding.shape[1], dtype=self.embedding.dtype)
        base = ids < n
        out[base] = F.embedding(ids[base], self.embedding)
        out[~base] = F.embedding(ids[~base] - n, self.new_embedding)
        return out.to(gpu, non_blocking=True)

    wte.forward = types.MethodType(forward, wte)


def local_dir(model_name: str) -> str:
    """Where a quantized model is saved after its first load, to load it from there next time."""
    return os.path.join(LOCAL_MODELS_DIR, model_name)


def load(model_name: str):
    """Load the chosen Molmo3 onto the GPU (once).

    The first time downloads the fp32 weights and quantizes them while loading, then saves the
    quantized model under local_models/ (4-bit 8B: ~6.7 GB on disk). Quantized models keep
    their word embeddings on the CPU (see _embeddings_on_cpu). Later starts load that copy: faster,
    and it skips reading the fp32 files (on Windows that has crashed now and then)."""
    import torch
    global _MODEL, _PROCESSOR
    if _MODEL is not None: return _MODEL, _PROCESSOR
    from transformers import AutoModelForImageTextToText, AutoProcessor
    repo, revision, quant = MOLMO_MODELS[model_name]
    saved = local_dir(model_name)
    if quant and os.path.exists(os.path.join(saved, "config.json")):
        print(f"⏳ Loading {model_name} from {saved}...")
        # The processor comes from Ai2's repo (cached): a saved copy loads as a generic class
        _PROCESSOR = AutoProcessor.from_pretrained(repo, trust_remote_code=True, revision=revision,
                                                max_crops=MAX_CROPS)
        _MODEL = AutoModelForImageTextToText.from_pretrained(
            saved, trust_remote_code=True, dtype=torch.bfloat16, device_map={"": 0}).eval()
        _embeddings_on_cpu(_MODEL)
        print(f"✅ {model_name} loaded ({torch.cuda.memory_allocated() / 2**30:.1f} GB on the GPU)")
        return _MODEL, _PROCESSOR

    print(f"⏳ Loading {model_name} ({repo}, {quant or 'bf16'})... the first time downloads the weights")
    kwargs = {"trust_remote_code": True, "revision": revision, "dtype": torch.bfloat16}
    if quant:
        from transformers import BitsAndBytesConfig
        if quant == "4bit":
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16, llm_int8_skip_modules=SKIP_QUANT)
        else:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_8bit=True, llm_int8_skip_modules=SKIP_QUANT)
        kwargs["device_map"] = {"": 0}
    _PROCESSOR = AutoProcessor.from_pretrained(repo, trust_remote_code=True, revision=revision,
                                                max_crops=MAX_CROPS)
    model = AutoModelForImageTextToText.from_pretrained(repo, **kwargs)
    if not quant:
        model = model.to("cuda" if torch.cuda.is_available() else "cpu")
    _MODEL = model.eval()
    if quant:
        try:
            print(f"💾 Saving the quantized model to {saved} for faster starts...")
            _MODEL.save_pretrained(saved)
        except Exception as e:  # Keep going: it only makes the next start faster
            print(f"⚠️  Could not save the quantized model: {e}")
            import shutil
            shutil.rmtree(saved, ignore_errors=True)
        _embeddings_on_cpu(_MODEL)
    if torch.cuda.is_available():
        print(f"✅ {model_name} loaded ({torch.cuda.memory_allocated() / 2**30:.1f} GB on the GPU)")
    return _MODEL, _PROCESSOR


def _ask(model, processor, image: Image.Image, prompt: str) -> dict:
    """One question about one image; the decoded answer (its "multi_modal" list holds the masks)."""
    import torch
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    inputs = processor.apply_chat_template(messages, images=[image], tokenize=True, return_tensors="pt")
    # Not model.device: that is the first parameter's, the word embeddings may be on the CPU
    inputs = inputs.to(model.lm_head.weight.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                             return_dict_in_generate=True)
    ids = out.sequences[0, inputs["input_ids"].shape[1]:]
    return processor.decode(ids, out.grounding[0], images=[image])


def answer_to_objects(answer: dict, processor, class_name: str, image_size, offset=(0, 0)) -> list[ObjectState]:
    """Every mask in a decoded answer as an object of `class_name`, in full-image pixels.

    `image_size` is the full image's (w, h); `offset` is where the (cropped) image Molmo3 saw
    starts in it."""
    from .inference import get_bbox_from_mask
    w, h = image_size
    ox, oy = offset
    objects = []
    for element in answer.get("multi_modal") or []:
        score = float(element.get("confidence") or 1.0)
        for rle in element.get("masks") or []:
            crop_mask = np.asarray(processor.rle_to_mask(rle), dtype=bool)
            mask = np.zeros((h, w), dtype=bool)
            mh, mw = min(crop_mask.shape[0], h - oy), min(crop_mask.shape[1], w - ox)
            mask[oy:oy + mh, ox:ox + mw] = crop_mask[:mh, :mw]
            box = get_bbox_from_mask(mask)
            if box is None: continue
            objects.append(ObjectState(score=score, anchor_box=box, binary_mask=mask,
                                       initial_mask=mask, class_name=class_name))
    return objects


def search(model_name: str, image: Image.Image, searches, crop_box=None) -> list[ObjectState]:
    """Text-prompt segmentation with Molmo3. `searches`: [(prompt text, class name), ...]."""
    import torch
    model, processor = load(model_name)
    image = image.convert("RGB")
    full_size = image.size
    offset = (0, 0)
    if crop_box:
        x1, y1 = max(0, crop_box[0]), max(0, crop_box[1])
        x2, y2 = min(full_size[0], crop_box[2]), min(full_size[1], crop_box[3])
        if x2 > x1 and y2 > y1:
            image = image.crop((x1, y1, x2, y2))
            offset = (x1, y1)

    candidates = []
    for text, class_name in searches:
        if not text: continue
        prompt = PROMPT.format(text.strip())
        answer = _ask(model, processor, image, prompt)
        found = answer_to_objects(answer, processor, class_name, full_size, offset)
        print(f"   - {model_name} '{prompt}' -> {len(found)} x '{class_name}'")
        candidates.extend(found)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return candidates
