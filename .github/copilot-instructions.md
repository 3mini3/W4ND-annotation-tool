# W4ND Annotation Tool - Copilot Instructions

## Project Overview
W4ND is a Python-based image annotation tool with a **Gradio** web interface. The model for text prompts is chosen at startup (`--model`): **SAM3** (default) or **Molmo3**, both local. **Nano Banana 3** (paid Gemini API) is not a startup model: the editor uses it to correct selected masks (Re-cut each, Split into objects). The SAM3 tracker is always loaded, for click refinement and point prompts.

The product name is W4ND; the Python package is still `sam3_annotation_tool`.

## Architecture & Core Components
The project follows a loose MVC (Model-View-Controller) pattern:
- **View (`app.py`)**: Defines the Gradio UI layout, event listeners, and state variables (`gr.State`). It delegates logic to the Controller.
- **Controller (`src/sam3_annotation_tool/controller.py`)**: Manages application state (`AppController`), including the current image, playlist, and annotations (`GlobalStore`). It coordinates between the UI and the Inference engine.
- **Model/Logic (`src/sam3_annotation_tool/inference.py`)**: Loads the models (`Sam3Model`, `Sam3TrackerModel`), runs SAM3 and passes text prompts to the chosen model.
- **Other models**: `molmo.py` (Molmo3, text prompts) and `nanobanana.py` (Nano Banana 3, re-cutting masks, and its API key).
- **Undo (`history.py`)**: Wrap every handler that changes masks in `with controller.step("Name", selected_ids, save=True):`. Replace mask arrays, never edit them in place.
- **Screens**: `editor.py` (Editor tab) and `labeler.py` (Labels tab); `presets.py` stores prompt presets.
- **Data Models (`src/sam3_annotation_tool/schemas.py`)**: Defines core data structures like `ObjectState`, `ProjectState`, and `SelectorInput`.
- **Helpers (`src/sam3_annotation_tool/view_helpers.py`)**: UI-specific utilities (drawing boxes on images, formatting dataframes).

## Development Workflow
- **Package Manager**: This project uses **`uv`** with `pyproject.toml` and `uv.lock`.
- **Syncing Deps**: Use `uv sync` to install dependencies (ensures exact versions).
- **Running the App**: Use `uv run app.py` to start the application.
- **Running Tests**: Use `uv run python -m pytest` or `uv run tests/test_ui_callbacks.py`.
- **Terminal Safety**: **ALWAYS** check the current working directory (`pwd`) before running terminal commands to ensure you are in the project root.

## Critical Constraints & "Gotchas"
- **Gradio Version**: Must use `gradio==6.0.2` (or strictly pinned version in `pyproject.toml`). Newer unstable/nightly versions of Gradio cause the frontend to freeze (MutationObserver loops). Do NOT upgrade Gradio blindly.
- **License Separation**:
    - Code is **Apache 2.0**.
    - SAM3 is under **Meta's license**, Molmo3 is Apache 2.0, Nano Banana 3 is under the Gemini API terms.
    - **NEVER** bundle `.pt` or model weight files in the repo. They must be ignored in `.gitignore`.
- **API Keys**: The Gemini key comes from `GEMINI_API_KEY` or `~/.sam3_annotation_tool/gemini_api_key`. **NEVER** log, show or commit it. Calls are billed and send images to Google: tests must mock the API.
- **Transformers Version**: Pinned to `5.5.3`. The SAM3 tracker needs the key mapping in `inference.py`; without it, parts of the model silently stay at random weights.
- **Project Structure Change**: We migrated from `requirements.txt` to `pyproject.toml` + `uv.lock`. Do not use pip commands directly; use `uv add` or `uv sync`.

## Communication Protocol
- **Explain First**: Before making significant changes (especially to `src/` or core logic), explain the plan and reasoning.
- **Bash Suggestions**: Always provide the specific bash commands you intend to run or suggest the user runs.
- **Feedback Loop**: Don't perform long chains of silent edits. Stop and report progress.

## Coding Conventions
- **Gradio State**: Use `gr.State` for transient UI state (like current selection indices). Use `AppController` for persistent data (like annotations).
- **Error Handling**: In `app.py` callbacks, raise `gr.Error("Message")` to show user-friendly error notifications in the UI.
- **Path Handling**: Use `os.path.join` for cross-platform compatibility.
- **Imports**: Use absolute imports from `src` (e.g., `from src.sam3_annotation_tool.controller import controller`).

## Key Files
- `app.py`: Main entry point and UI definition.
- `src/sam3_annotation_tool/controller.py`: Central logic and state management.
- `src/sam3_annotation_tool/inference.py`: Model loading and SAM3 integration.
- `src/sam3_annotation_tool/schemas.py`: Data structures.
