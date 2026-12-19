import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app import build_round2, create_app
from runner import LocalRunner

FALLBACK_SRC = (Path(__file__).resolve().parent.parent / "fallback_controller.py").read_text()
WEAK = "def choose_move(robot_id, pos, local_view, shared_visited, teammates, mem):\n    return 'STAY'\n"


class FakeLLM:
    def __init__(self, code):
        self.code, self.calls = code, 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kw):
        self.calls += 1
        content = "```python\n" + self.code + "```"
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


@pytest.fixture
def make_client(tmp_path):
    def _make(code=FALLBACK_SRC):
        fake = FakeLLM(code)
        app = create_app(runner=LocalRunner(), llm=(fake, "m"), data_dir=tmp_path)
        return TestClient(app), fake
    return _make


def test_round2_starts_with_elite():
    r1 = [{"strategy_name": "a", "code": "A", "score": 10, "status": "completed"},
          {"strategy_name": "b", "code": "B", "score": 99, "status": "completed"},
          {"strategy_name": "c", "code": "C", "score": 500, "status": "crashed"}]
    out = build_round2(r1, [("m1", "M1"), ("m2", "M2"), ("m3", "M3"), ("m4", "M4")])
    assert out[0] == ("elite_b", "B") and len(out) == 4


def test_round2_with_no_completed_round1_uses_fallback_elite():
    r1 = [{"strategy_name": "c", "code": "C", "score": 0, "status": "crashed"}]
    out = build_round2(r1, [("m1", "M1")])
    assert out[0][0] == "elite_fallback" and "choose_move" in out[0][1]


def test_round1_returns_four_results_with_code_and_saves(make_client, tmp_path):
    client, _ = make_client()
    with client:
        body = client.post("/api/round1").json()
    assert body["round"] == "round1" and len(body["results"]) == 4
    assert all("code" in r and r["status"] == "completed" for r in body["results"])
    assert json.loads((tmp_path / "round1.json").read_text())["results"][0]["code"]


def test_evolve_before_round1_is_rejected(make_client):
    client, _ = make_client()
    with client:
        assert client.post("/api/evolve").status_code == 400


def test_evolve_never_scores_below_round1(make_client):
    client, _ = make_client(WEAK)
    with client:
        r1 = client.post("/api/round1").json()["results"]
        r2 = client.post("/api/evolve").json()["results"]
    assert max(x["score"] for x in r2) >= max(x["score"] for x in r1)
    assert r2[0]["strategy_name"].startswith("elite_")


def test_round1_is_reloaded_from_disk_on_startup(make_client, tmp_path):
    client, _ = make_client()
    with client:
        client.post("/api/round1")
    client2 = TestClient(create_app(runner=LocalRunner(), llm=(FakeLLM(WEAK), "m"), data_dir=tmp_path))
    with client2:
        state = client2.get("/api/state").json()
    assert state["round1"] and len(state["round1"]) == 4 and state["current"] == "round1"


def test_rerun_kill_robot_uses_no_llm(make_client):
    client, fake = make_client()
    with client:
        client.post("/api/round1")
        before = fake.calls
        out = client.post("/api/rerun", json={"kill_robot": {"id": 2, "tick": 40}, "walls": []}).json()
    assert len(out["results"]) == 4 and fake.calls == before
    assert all(r["frames"][45]["robots"][2] is None for r in out["results"] if len(r["frames"]) > 45)


def test_export_returns_python_file(make_client):
    client, _ = make_client()
    with client:
        client.post("/api/round1")
        res = client.get("/api/export")
    assert "attachment" in res.headers["content-disposition"] and "def choose_move" in res.text


def test_save_and_load_demo(make_client):
    client, _ = make_client()
    with client:
        assert client.get("/api/demo").status_code == 404
        client.post("/api/round1")
        client.post("/api/save_demo")
        demo = client.get("/api/demo").json()
    assert len(demo["round1"]) == 4


class OfflineRunner(LocalRunner):
    async def setup(self, n):
        raise ConnectionError("no network")


def test_startup_survives_daytona_being_unreachable(tmp_path):  # replay mode must work offline
    app = create_app(runner=OfflineRunner(), llm=(FakeLLM(WEAK), "m"), data_dir=tmp_path)
    with TestClient(app) as client:
        state = client.get("/api/state").json()
        assert state["runner"] == "LocalRunner" and len(state["slots"]) == 4
        assert "no network" in state["runner_note"]
        assert client.post("/api/round1").status_code == 200


def test_3d_assets_are_served_locally(make_client):  # 3D view must work with no internet (replay mode)
    client, _ = make_client()
    with client:
        three = client.get("/static/vendor/three.module.min.js")
        orbit = client.get("/static/vendor/OrbitControls.js")
        scene = client.get("/static/scene3d.js")
        page = client.get("/").text
    assert three.status_code == 200 and 'const t="170"' in three.text[:400]
    assert orbit.status_code == 200 and scene.status_code == 200
    assert '"three": "/static/vendor/three.module.min.js"' in page


def test_index_is_served(make_client):
    client, _ = make_client()
    with client:
        res = client.get("/")
    assert res.status_code == 200 and "<canvas" in res.text.lower()
