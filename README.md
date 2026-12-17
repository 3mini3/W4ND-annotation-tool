<div align="center">

<img src="assets/icon.png" alt="W4ND icon" width="140">

# W4ND Annotation Tool

**Describe it, click it, fix it, export it.**<br>
Build segmentation and detection datasets with **SAM3** or **Molmo3**,<br>
and call in **Nano Banana 3** for the outlines they get wrong.

[![License](https://img.shields.io/badge/code-Apache%202.0-blue)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Gradio](https://img.shields.io/badge/UI-Gradio%206-F97316?logo=gradio&logoColor=white)](https://www.gradio.app/)
[![uv](https://img.shields.io/badge/packages-uv-DE5FE9)](https://docs.astral.sh/uv/)

[Models](#choose-your-model) · [Quickstart](#quickstart) · [Workflow](#workflow) · [Shortcuts](#shortcuts) · [Privacy](#privacy-and-api-keys) · [License](#license)

<img src="docs/editor.jpg" alt="The W4ND editor with segmented sheep" width="900">

</div>

## Not just SAM3

W4ND finds objects from a text prompt with the model you pick at startup, **SAM3** or **Molmo3**. When an outline still comes out wrong, select that mask and have **Nano Banana 3** cut it out again. Editing, labels and export are the same whichever models you use.

### Choose your model

| | **SAM3** | **Molmo3** | **Nano Banana 3** |
|---|---|---|---|
| Role | Finds objects | Finds objects | **Corrects masks you select** |
| Use it with | `--model sam3` (default) | `--model molmo3-8b-4bit` and others | **Re-cut each** and **Split into objects** in the editor |
| Runs | On your computer | On your computer | Google's Gemini API |
| Cost | Free | Free | **Paid, per call** |
| Images leave your computer | No | No | **Yes, the area around the selection** |
| Prompt style | Short noun phrases ("sheep") | Words or descriptions | None: uses the mask and its class |
| Box prompts, Find Similar | ✅ | — | — |

Point prompts and click refinement always use the SAM3 tracker.

<details>
<summary><b>Molmo3 sizes and GPU memory</b></summary>

| `--model` | Downloaded once | GPU memory |
|---|---|---|
| `molmo3-8b-4bit` | 34.8 GB | ~7 GB |
| `molmo3-4b-8bit` | 19.5 GB | ~5 GB |
| `molmo3-4b-4bit` | 19.5 GB | ~3.5 GB |
| `molmo3-4b` | 19.5 GB | ~16 GB |
| `molmo3-8b` | 34.8 GB | ~24 GB |

For comparison, `sam3` uses about 5 GB. The 4-bit and 8-bit versions need an NVIDIA GPU. They are saved in `local_models/` after the first start, so later starts are faster.

If the GPU has no room left, the SAM3 tracker runs on the CPU. If you have memory to spare, set `MOLMO_MAX_CROPS=8` (default 4) to let Molmo3 look at the image in more detail.

</details>

<details>
<summary><b>How Nano Banana 3 corrects masks</b></summary>

Nano Banana 3 is an image model, so W4ND does not use it to find objects. It follows [Google's guide](https://aistudio.google.com/learn/visual-perception-with-nano-banana-3) and paints flat color maps, which W4ND turns into masks.

**Re-cut each** redraws outlines, with one paid call per mask:

1. Cut out a square around the mask and send it with the mask's box in red.
2. Give up to five neighboring masks their own colors, so objects that touch are told apart.
3. Get back a flat color map and take the red area as the new mask.

If the result does not match the old mask, the old one stays.

**Split into objects** makes one paid call for the whole selection and has every object painted in its own color. The selected masks are replaced by the objects found. Use it when one mask holds several objects, or when some were missed. Touching objects painted in the same color stay together.

Check the new outline; **Undo** brings the old mask back.

**Refine Masks** does not run SAM3 on re-cut masks, so it keeps their outlines.

</details>

## Features

- **Prompt in several ways:** text, boxes, points, or a preset that runs several prompts at once.
- **Crop before inference** to pick up small objects in large images.
- **Refine with clicks:** include or exclude areas, with a click history.
- **Undo whole operations:** Refine Masks, bulk deletes, cut-offs and label changes each go back in one step.
- **Re-cut difficult masks** with Nano Banana 3 (paid API).
- **Find Similar:** use good masks as examples to find more of the same (SAM3).
- **Clean up quickly:** select masks by class, low confidence or overlap, and remove small stray regions.
- **Fix labels from the keyboard**, and merge an object that was split into pieces.
- **Work in batches:** load a folder, step through it, and resume the last project in one click.
- **Export to YOLO** as segmentation masks, bounding boxes or both, optionally zipped.

## Quickstart

You need [`uv`](https://docs.astral.sh/uv/getting-started/installation/) and a Hugging Face account. An NVIDIA GPU is strongly recommended.

**1. Get access to SAM3.** Every model choice uses the SAM3 tracker, so this is always required. Request access on the [facebook/sam3](https://huggingface.co/facebook/sam3) page, then create a [token](https://huggingface.co/settings/tokens) with read permission.

**2. Install.**

```bash
git clone https://github.com/3mini3/W4ND-annotation-tool.git
cd W4ND-annotation-tool
uv sync --extra cuda
```

Without an NVIDIA GPU, use `uv sync` and leave out `--extra cuda` in the commands below.

**3. Set your Hugging Face token.**

```powershell
# Windows (PowerShell)
$env:HF_TOKEN = "hf_..."
```

```bash
# Linux / macOS
export HF_TOKEN="hf_..."
```

**4. Start W4ND** with the model you want, then open <http://127.0.0.1:7860>.

```bash
# SAM3
uv run --extra cuda app.py

# Molmo3
uv run --extra cuda app.py --model molmo3-8b-4bit
```

The first start downloads the model weights. The `SAM3_MODEL` environment variable sets the default for `--model`; despite its name, it accepts every choice above.

<details>
<summary><b>Check that PyTorch sees your GPU</b></summary>

```bash
uv run --extra cuda python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The `cuda` extra installs PyTorch built for CUDA 12.8. You need a compatible NVIDIA driver, but not the CUDA Toolkit.

</details>

## Workflow

| Step | What you do |
|---|---|
| **1. Setup** | Open a folder or a single image and name the project, or load a saved one. |
| **2. Input** | Enter a prompt, draw boxes, place points or pick a preset, then **Run Inference**. |
| **3. Editor** | Delete wrong masks, refine the rest with clicks, find anything that was missed, and re-cut what clicks can't fix. |
| **4. Labels** | Correct class names and merge split objects. |
| **5. Export** | Rename or combine classes and write the YOLO dataset. |

| Input | Labels |
|---|---|
| <img src="docs/input.jpg" alt="Input tab with a text prompt"> | <img src="docs/labels.jpg" alt="Labels tab with every mask named"> |

> [!WARNING]
> Export deletes what is already in the output folder before it writes the new dataset.

Classes from the whole project are written to `data.yaml`, including those with no objects, so the dataset matches a CVAT project with the same labels. COCO export is not supported yet.

### Large SAM3 jobs

- **Low memory**, off by default, releases the unused SAM3 model during a
  compatible inference or refinement operation. Reloading can make a run
  slower. Standard startup still loads models; this is not a startup option.
- **Tiled inference**, off by default, processes a text prompt or preset on
  overlapping 1024 px tiles, including within a selected crop. It keeps
  separate instances and deduplicates overlapping masks of the same class.
  Objects cut across several tiles can still split. For points or boxes, turn
  tiling off; it does not apply to Refine Masks. On very dense results, select
  a smaller crop to limit memory used by the editor's full-size masks.
- Set the switches on **Input** or next to **Generate More** in **Editor** or
  **Labels**. The switches mirror one another and can be combined.

To edit saved Nano Banana instance and part masks without an API call, use
**Setup → Nanobanana Import**, then save the project and its assets together.
See the [editable parts workflow](docs/native-parts-editor.md).

## Shortcuts

| Key or action | Where | Effect |
|---|---|---|
| `←` / `→` | Editor, Labels | Previous / next mask |
| `1`–`9` | Labels | Give the selected masks that label |
| `M` | Labels | Merge the selected masks |
| `Shift` + click | Labels | Merge a piece into the selected mask |
| Left click | Editor | Refine the mask: include or exclude, as selected |
| Right click | Editor | Refine with the opposite of the selected mode |
| Right click | Labels | Apply the last used label |
| `Delete` | Editor, Labels | Delete the selected masks |
| `Ctrl` + `Z` | Input | Undo the last click |
| `Ctrl` + `Z` | Editor, Labels | Undo the last operation |
| Mouse wheel, drag | Images | Zoom, move |

## Privacy and API keys

With SAM3 and Molmo3, inference runs on your computer. **Re-cut each** and **Split into objects** send the area around the selected masks to Google and bill your key: one call per mask, or one for the whole selection. The app asks before sending. Check that you are allowed to share the images first.

Nano Banana 3 needs a Google AI Studio key. You can provide it in either way:

- **Environment variable:** set `GEMINI_API_KEY` before starting the app.
- **In the app:** enter it under **Nano Banana 3 key** in the editor. It is saved as **plain text** in `~/.sam3_annotation_tool/gemini_api_key`, outside the repository. **Delete saved key** removes it.

A key saved in the app takes priority over the environment variable. To use another model ID, set `NANOBANANA_MODEL_ID`.

Never put a key in the source code or in a commit.

## Development

```bash
uv run --extra cuda python -m pytest
```

| Path | Contents |
|---|---|
| `app.py` | Gradio UI and entry point |
| `src/sam3_annotation_tool/inference.py` | Model loading, SAM3 search and refinement |
| `src/sam3_annotation_tool/molmo.py` | Molmo3 |
| `src/sam3_annotation_tool/nanobanana.py` | Nano Banana 3 and its API key |
| `src/sam3_annotation_tool/controller.py` | Projects, masks and export |
| `src/sam3_annotation_tool/editor.py`, `labeler.py` | Editor and Labels tabs |
| `src/sam3_annotation_tool/history.py` | Undo per operation |
| `src/sam3_annotation_tool/presets.py` | Prompt presets |
| `scripts/` | Dataset checks and cleanup, Nano Banana 3 probe (makes paid calls) |
| `tests/` | Tests |

The Python package keeps its original name, `sam3_annotation_tool`.

## License

The code is licensed under [Apache 2.0](LICENSE). The models have their own terms, and their weights are not included here:

- **SAM3:** Meta's license, on the [model page](https://huggingface.co/facebook/sam3).
- **Molmo3:** Apache 2.0, see [Molmo3-8B](https://huggingface.co/allenai/Molmo3-8B) and [Molmo3-4B](https://huggingface.co/allenai/Molmo3-4B). Loading it runs code from Ai2's repository, pinned to a fixed revision.
- **Nano Banana 3:** the [Gemini API terms](https://ai.google.dev/gemini-api/terms).

## Credits

W4ND is a fork of [sam3-annotation-tool](https://github.com/G-Paris/sam3-annotation-tool) by [G-Paris](https://github.com/G-Paris), which provided the original SAM3 annotation app.

### [parts-level mode](docs/parts-level.md)

Experimental strawberry instance and flesh/calyx mask drafts. Offline PNG import or explicitly paid two-request Nano Banana generation.
