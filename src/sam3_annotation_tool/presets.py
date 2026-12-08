"""Prompt presets: named lists of prompts that run together in one inference."""
import json
import os
from typing import Dict, List, Optional

from pydantic import TypeAdapter

from .schemas import PromptItem

PRESETS_PATH = "presets.json"

# Used until the user saves presets of their own.
DEFAULT_PRESETS: Dict[str, List[PromptItem]] = {
    "Strawberry (berry + stems)": [
        PromptItem(prompt="berry", class_name="berry"),
        PromptItem(prompt="top leaves and stems", class_name="top leaves and stems"),
    ],
}

_ADAPTER = TypeAdapter(Dict[str, List[PromptItem]])


def load_presets(path: Optional[str] = None) -> Dict[str, List[PromptItem]]:
    """Load all presets. A broken file raises instead of being silently replaced."""
    path = path or PRESETS_PATH
    if not os.path.exists(path):
        return {name: list(items) for name, items in DEFAULT_PRESETS.items()}
    with open(path, "r", encoding="utf-8") as f:
        return _ADAPTER.validate_json(f.read())


def _write(presets: Dict[str, List[PromptItem]], path: str):
    # Write to a sibling file first so a crash can't leave a half-written presets file.
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(_ADAPTER.dump_python(presets), f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, path)


def save_preset(name: str, items: List[PromptItem], path: Optional[str] = None) -> str:
    """Create or overwrite a preset. Returns the name it was saved under."""
    path = path or PRESETS_PATH
    name = (name or "").strip()
    if not name:
        raise ValueError("Please enter a preset name.")
    if not items:
        raise ValueError("A preset needs at least one prompt.")
    presets = load_presets(path)
    presets[name] = items
    _write(presets, path)
    return name


def delete_preset(name: str, path: Optional[str] = None):
    path = path or PRESETS_PATH
    presets = load_presets(path)
    if name not in presets:
        raise ValueError(f"Preset '{name}' not found.")
    del presets[name]
    _write(presets, path)


def get_preset(name: str, path: Optional[str] = None) -> List[PromptItem]:
    presets = load_presets(path)
    if name not in presets:
        raise ValueError(f"Preset '{name}' not found.")
    return presets[name]


def rows_to_items(rows) -> List[PromptItem]:
    """Convert editor table rows to prompts, skipping rows without a prompt."""
    items = []
    for row in rows or []:
        prompt = str(row[0] or "").strip()
        class_name = str(row[1] or "").strip()
        if prompt:
            items.append(PromptItem(prompt=prompt, class_name=class_name))
    return items


def items_to_rows(items: List[PromptItem], min_rows: int = 5) -> List[List[str]]:
    """Convert prompts to editor table rows, padded with blank rows to fill in."""
    rows = [[item.prompt, item.class_name] for item in items]
    blanks = max(min_rows - len(rows), 1)  # Always leave a blank row for adding a prompt
    return rows + [["", ""] for _ in range(blanks)]
