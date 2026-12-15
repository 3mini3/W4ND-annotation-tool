"""Load Last Project: the project saved or loaded last is remembered next to the project files."""
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.sam3_annotation_tool.controller import AppController, last_project, remember_last_project


def test_nothing_remembered_yet(tmp_path):
    assert last_project(str(tmp_path)) == ""


def test_remembered_name_is_returned_until_the_file_is_gone(tmp_path):
    project = tmp_path / "a.json"
    project.write_text("{}")
    remember_last_project(str(project))
    assert last_project(str(tmp_path)) == "a.json"
    project.unlink()
    assert last_project(str(tmp_path)) == ""


def test_save_and_load_update_the_last_project(tmp_path):
    controller = AppController()
    first, second = str(tmp_path / "first.json"), str(tmp_path / "second.json")
    assert controller.save_project(first)[0] and last_project(str(tmp_path)) == "first.json"
    assert controller.save_project(second)[0] and last_project(str(tmp_path)) == "second.json"
    assert controller.load_project(first)[0] and last_project(str(tmp_path)) == "first.json"
