import importlib.util
import sys
import pytest
import gradio as gr

@pytest.mark.parametrize("offline",[False, True])
def test_gradio_inference_controls(monkeypatch, offline, tmp_path):
    from src.sam3_annotation_tool import inference
    from src.sam3_annotation_tool.controller import controller
    monkeypatch.setattr(controller, "offline_edit", False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(inference, 'load_models', lambda *a: None)
    monkeypatch.setattr(inference, 'TEXT_MODEL', 'sam3')
    monkeypatch.setattr(sys, 'argv', ['app.py'] + (['--offline-editor'] if offline else []))
    from pathlib import Path
    spec = importlib.util.spec_from_file_location('w4nd_test_preview', Path(__file__).resolve().parents[1] / 'app.py')
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)
    cfg = app.demo.get_config_file()
    opts = [c for c in cfg['components'] if c.get('props',{}).get('label') in ('Low memory', 'Tiled inference')]
    assert len(opts) == 6
    assert all(c['props']['value'] is False and c['props']['visible'] is (not offline) for c in opts)
    run = next(dep for dep in app.demo.fns.values() if dep.fn.__name__ == 'run_inference_once_aware')
    assert run.inputs[-2:] == [app.input_low_memory, app.input_tiled]
    seen = []
    app.run_inference_fn = lambda *a: seen.append((a[-2], inference._MODE.get()))
    run.fn(None, 'fruit', [], [], '', None, 'preset', [], True, True, True)
    assert seen == [('', (not offline, not offline))]
    assert inference._MODE.get() == (False, False)
