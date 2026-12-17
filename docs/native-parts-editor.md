# Nano Banana parts in the ordinary W4ND Editor

Use **Import editable parts**, point to the original file and the existing
parts-level ZIP, confirm the new project, and open **Editor**. No model is
called. Whole-instance rows (e.g. `1 Strawberry`) and nested rows
`1-1 Fruit`, `1-2 Calyx` are independently selectable and retain the original
integer parent/part metadata separately from the class and mask UUID.
Choose exactly one row, then **Brush +**/**Brush −** with a 5-pixel radius.
The right click applies the opposite. Native Undo restores the previous
mask with the original sidebar history; the project file holds the edited
result, initial mask and brush clicks, not historical Undo snapshots.

Select Setup → Save / Load to name the project. The JSON plus
`<name>_assets/` folder are portable together. The project's photo is saved
as lossless EXIF-oriented pixels; keep the original untouched. Masks use
exact embedded binary PNG rather than polygons for native hierarchical or
brush-edited labels. Existing polygon-only projects still open. Archive
warnings and unassigned IDs are retained in the project, but unresolved
pixels are not silently made into a false parent. Empty part masks are
listed as omitted. A child brush is clipped to its parent and does not
overwrite sibling regions. Edit the parent first if you need to expand it.
A parent cannot delete or remove the active coverage of its children.
Paid Re-cut/Split and generic Merge are not run on hierarchical masks.
Legacy flat exports do not preserve the hierarchy; keep the native project.

## Local preview without SAM, GPU or API

    python -m src.sam3_annotation_tool.native_parts source.jpg parts.zip saved_projects/NanoBanana-editable.json
    python app.py --offline-editor --port 7874 --open-project saved_projects/NanoBanana-editable.json

The CLI refuses to overwrite an existing project. The browser opens at
http://127.0.0.1:7874, not on a network/share address. In this mode only manual
editing is intended; launch standard W4ND for the existing model actions.
