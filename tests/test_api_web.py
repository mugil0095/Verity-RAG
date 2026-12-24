"""The API pieces the React app depends on: gate status on /stats, the demo preload, and /ui."""
import json
import shutil
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from verityrag import api
from verityrag.pipeline import VerityRAGPipeline

DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture()
def small_data(tmp_path):
    """A slice of the committed demo files: enough to index, train and calibrate, fast."""
    for name, n in (("corpus.json", 80), ("eval_answerable.json", 40), ("eval_unanswerable.json", 40)):
        rows = json.loads((DATA / name).read_text(encoding="utf-8"))[:n]
        (tmp_path / name).write_text(json.dumps(rows), encoding="utf-8")
    return tmp_path


def test_stats_reports_an_uncalibrated_gate_on_a_fresh_pipeline():
    api.pipeline = VerityRAGPipeline()
    body = TestClient(api.app).get("/stats").json()
    assert body["gate_calibrated"] is False
    assert body["reranker_trained"] is False and body["index_size"] == 0


def test_preload_demo_indexes_trains_and_calibrates(small_data):
    pipe = VerityRAGPipeline()
    info = api.preload_demo(pipe, small_data)
    assert info["documents"] == 80 and info["chunks"] == pipe.index.size() > 0
    assert info["reranker_trained"] is True and info["gate_calibrated"] is True
    assert pipe.agent.sufficiency_gate.is_calibrated


def test_preload_demo_answers_and_refuses_after_loading(small_data):
    api.pipeline = VerityRAGPipeline()
    api.preload_demo(api.pipeline, small_data)
    client = TestClient(api.app)
    assert client.get("/stats").json()["gate_calibrated"] is True
    refused = client.post("/query", json={"question": "How do I bake sourdough bread?"}).json()
    assert refused["abstained"] is True and refused["abstain_reason"] == "sufficiency"


def test_preload_demo_reads_its_folder_from_the_environment(small_data, monkeypatch):
    monkeypatch.setenv("VERITYRAG_DATA_DIR", str(small_data))
    assert api.preload_demo(VerityRAGPipeline())["documents"] == 80


def test_startup_preloads_only_when_asked(monkeypatch):
    calls = []
    monkeypatch.setattr(api, "preload_demo", lambda pipe: calls.append(pipe) or {})
    api.pipeline = VerityRAGPipeline()

    monkeypatch.delenv("VERITYRAG_PRELOAD", raising=False)
    with TestClient(api.app):
        pass
    assert calls == []

    monkeypatch.setenv("VERITYRAG_PRELOAD", "demo")
    with TestClient(api.app):
        pass
    assert calls == [api.pipeline]


@pytest.fixture()
def dist(tmp_path):
    (tmp_path / "assets").mkdir()
    (tmp_path / "index.html").write_text("<!doctype html><title>VerityRAG</title><div id=root></div>")
    (tmp_path / "assets" / "app.js").write_text("console.log('hi')")
    return tmp_path


def test_web_ui_is_served_from_the_built_folder(dist):
    app = FastAPI()
    assert api.mount_web_ui(app, dist) is True
    client = TestClient(app)
    page = client.get("/ui/")
    assert page.status_code == 200 and "VerityRAG" in page.text
    assert client.get("/ui").status_code == 200  # redirected to /ui/
    assert client.get("/ui/assets/app.js").text == "console.log('hi')"


def test_web_ui_is_skipped_until_the_app_is_built(tmp_path):
    app = FastAPI()
    assert api.mount_web_ui(app, tmp_path) is False
    assert TestClient(app).get("/ui/").status_code == 404


def test_web_ui_folder_comes_from_the_environment(dist, monkeypatch):
    monkeypatch.setenv("VERITYRAG_WEB_DIST", str(shutil.copytree(dist, dist / "copy")))
    app = FastAPI()
    assert api.mount_web_ui(app) is True
