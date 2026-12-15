"""Nano Banana 3 のレイヤー分解がセグメンテーションに使えるかを調べる検証スクリプト。

確認すること:
  1. クラス指定(例: sheep だけ)のレイヤー分解が通るか
  2. レイヤーのアルファが元画像の位置と合うか(出力サイズ・縦横比)
  3. 同種の物体がインスタンスごとに別レイヤーになるか

API を 2 回呼ぶ(全物体 / クラス指定)。API キーは環境変数 GEMINI_API_KEY から読む。

    uv run --no-project --with google-genai --with pillow --with numpy \
        python scripts/probe_nanobanana3.py example_img/coco_sheep.jpg sheep OUT_DIR
"""
import base64
import io
import os
import sys

import numpy as np
from PIL import Image

MODEL_ID = "gemini-nano-banana-3"
ALPHA_THRESHOLD = 128


def layers_from(interaction) -> list[Image.Image]:
    """interaction.steps の model_output にある画像ブロックを全て取り出す。"""
    layers = []
    for step in getattr(interaction, "steps", None) or []:
        if getattr(step, "type", None) != "model_output": continue
        for block in step.content or []:
            if getattr(block, "type", None) == "image" and getattr(block, "data", None):
                layers.append(Image.open(io.BytesIO(base64.b64decode(block.data))))
    return layers


def report(tag: str, layers: list[Image.Image], src: Image.Image, out_dir: str):
    print(f"\n=== {tag}: {len(layers)} 枚のレイヤー (入力 {src.size}) ===")
    for i, layer in enumerate(layers):
        path = os.path.join(out_dir, f"{tag}_layer_{i}.png")
        layer.save(path)
        info = f"  [{i}] {layer.size} mode={layer.mode}"
        if layer.mode == "RGBA":
            alpha = np.asarray(layer.getchannel("A"))
            info += f" alpha>{ALPHA_THRESHOLD}: {(alpha > ALPHA_THRESHOLD).mean():.1%}"
        info += "  同サイズ" if layer.size == src.size else "  サイズ違い"
        print(info + f"  -> {path}")
    # 前景レイヤーのアルファを元画像に重ねて、位置が合っているかを目視する
    overlay = src.convert("RGB").copy()
    rng = np.random.default_rng(0)
    for layer in layers:
        if layer.mode != "RGBA": continue
        alpha = layer.getchannel("A").resize(src.size, Image.NEAREST)
        mask = np.asarray(alpha) > ALPHA_THRESHOLD
        if mask.mean() > 0.9: continue  # 背景レイヤー(ほぼ全面)は除く
        color = rng.integers(60, 255, 3)
        arr = np.asarray(overlay).copy()
        arr[mask] = (arr[mask] * 0.4 + color * 0.6).astype(np.uint8)
        overlay = Image.fromarray(arr)
    path = os.path.join(out_dir, f"{tag}_overlay.png")
    overlay.save(path)
    print(f"  重ね合わせ(位置確認用): {path}")


def main(image_path: str, class_name: str, out_dir: str):
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        sys.exit("GEMINI_API_KEY が未設定です。")
    from google import genai
    from google.genai import interactions

    os.makedirs(out_dir, exist_ok=True)
    src = Image.open(image_path).convert("RGB")
    buf = io.BytesIO()
    src.save(buf, "PNG")
    image_b64 = base64.b64encode(buf.getvalue()).decode()
    # PNG(透過)の指定は v1beta のみ。v1 は image/jpeg だけ受け付ける
    client = genai.Client(api_key=key, http_options={"api_version": "v1beta"})

    prompts = {
        "all": "Decompose the layers in this image.",
        "class": (f"Decompose the layers in this image, but only extract the {class_name}. "
                  f"Return each individual {class_name} as its own transparent layer, "
                  "keeping its original position and size, plus one background layer."),
    }
    for tag, text in prompts.items():
        print(f"\n▶ {tag}: {text}")
        interaction = client.interactions.create(
            model=MODEL_ID,
            input=[interactions.ImageContent(data=image_b64, mime_type="image/png"),
                   interactions.TextContent(text=text)],
            response_format=[interactions.ImageResponseFormat(mime_type="image/png")],
        )
        print(f"  status: {interaction.status}")
        report(tag, layers_from(interaction), src, out_dir)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
