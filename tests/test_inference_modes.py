from types import SimpleNamespace
import pytest
from src.sam3_annotation_tool import inference as inf


@pytest.fixture
def models(monkeypatch):
    calls = []
    for key in ("_IMG_MODEL", "_IMG_PROCESSOR", "_TRK_MODEL", "_TRK_PROCESSOR"):
        monkeypatch.setattr(inf, key, object())
    monkeypatch.setattr(inf, "trk_device", "cuda")
    monkeypatch.setattr(inf, "TEXT_MODEL", "sam3")
    monkeypatch.setattr(inf, "_EMBED_CACHE", {"warm": object()})
    monkeypatch.setattr(inf, "_release_unused_cuda", lambda: calls.append("cache"))

    def tracker(local_only, *, force_cpu):
        assert local_only and force_cpu
        assert inf._IMG_MODEL is None and not inf._EMBED_CACHE
        inf._TRK_MODEL = inf._TRK_PROCESSOR = object()
        inf.trk_device = "cpu"
        calls.append("tracker")

    def selector(local_only):
        assert local_only and inf._TRK_MODEL is None and not inf._EMBED_CACHE
        inf._IMG_MODEL = inf._IMG_PROCESSOR = object()
        calls.append("selector")

    def warm():
        inf._IMG_MODEL = inf._IMG_PROCESSOR = inf._TRK_MODEL = inf._TRK_PROCESSOR = object()
        calls.append("warm")

    monkeypatch.setattr(inf, "_load_tracker", tracker)
    monkeypatch.setattr(inf, "_load_selector", selector)
    monkeypatch.setattr(inf, "load_models", warm)
    return calls


def test_selector_reuses_warm_weights_and_releases(models):
    @inf._model_stage("selector")
    def forward():
        assert inf._IMG_MODEL is not None
        assert inf._TRK_MODEL is None and not inf._EMBED_CACHE

    for _ in range(2):
        with inf.inference_mode(low_memory=True):
            forward()
        assert inf._IMG_MODEL is None and inf._TRK_MODEL is None
    assert models.count("selector") == 1


def test_tracker_cpu_cleanup_on_error_then_normal_mode(models):
    @inf._model_stage("tracker")
    def forward(fail):
        if fail:
            assert inf.trk_device == "cpu" and inf._IMG_MODEL is None
            inf._EMBED_CACHE["new"] = object()
            raise RuntimeError("test error")
        assert inf._IMG_MODEL is not None and inf._TRK_MODEL is not None

    with pytest.raises(RuntimeError, match="test error"):
        with inf.inference_mode(low_memory=True):
            forward(True)
    assert inf._TRK_MODEL is None and not inf._EMBED_CACHE
    forward(False)
    assert models.count("warm") == 1
    assert models.count("tracker") == 1


def test_tiles_share_the_same_selector(monkeypatch, models):
    import sys
    name = "src.sam3_annotation_tool.tiled_inference"

    def tiled(inp, predict):
        return [predict(inp), predict(inp), predict(inp)]

    monkeypatch.setitem(sys.modules, name, SimpleNamespace(search_tiled=tiled))

    @inf._model_stage("selector")
    def forward(inp):
        return inf._IMG_MODEL

    inf._release_selector()
    with inf.inference_mode(low_memory=True, tiled=True):
        results = forward("in")
    assert results[0] is results[1] is results[2]
    assert results[0] is not None and inf._IMG_MODEL is None
    assert models.count("selector") == 1


def test_options_reject_other_backend(monkeypatch, models):
    monkeypatch.setattr(inf, "TEXT_MODEL", "molmo3")
    with pytest.raises(ValueError, match="require"):
        with inf.inference_mode(low_memory=True):
            pytest.fail("Must reject before running the user's action")
    assert models == []

