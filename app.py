"""SwarmForge server: orchestrates Qwen -> Daytona rounds and serves the dashboard.

Run:  uvicorn app:app --port 8000
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

import llm
from runner import LocalRunner, make_runner, run_all

ROOT = Path(__file__).resolve().parent
log = logging.getLogger("swarmforge.app")
load_dotenv(ROOT / ".env")

N_SANDBOXES = 4
BASE_CONFIG = {"walls": [], "kill_robot": None, "noise": 0.0}


def build_round2(round1: list[dict], mutations: list[tuple[str, str]]) -> list[tuple[str, str]]:
    done = [r for r in round1 if r.get("status") == "completed"]
    if done:
        best = max(done, key=lambda r: r["score"])
        elite = (f"elite_{best['strategy_name']}", best["code"])
    else:
        elite = ("elite_fallback", llm.FALLBACK_SRC)
    return [elite] + list(mutations[: N_SANDBOXES - 1])


def _ms(t0: float) -> int:
    return round((time.perf_counter() - t0) * 1000)


def create_app(runner=None, llm=None, data_dir: Path | None = None) -> FastAPI:  # noqa: A002 - llm=(client, model)
    data_dir = Path(data_dir or ROOT)
    state: dict = {"slots": [], "round1": None, "round2": None, "current": None, "rerun": None,
                   "runner": None, "llm": llm}
    busy = asyncio.Lock()

    def _llm():
        if state["llm"] is None:
            state["llm"] = _make_llm()
        return state["llm"]

    @asynccontextmanager
    async def lifespan(_app):
        state["runner_note"] = ""
        try:
            state["runner"] = runner or make_runner()
            slots = await state["runner"].setup(N_SANDBOXES)
        except Exception as e:  # noqa: BLE001 - no network must not stop replay mode
            state["runner_note"] = f"Daytona unavailable ({type(e).__name__}: {e}); running locally"
            log.warning(state["runner_note"])
            state["runner"] = LocalRunner()
            slots = await state["runner"].setup(N_SANDBOXES)
        state["slots"] = [s.to_json() for s in slots]
        saved = data_dir / "round1.json"
        if saved.exists():
            try:
                state["round1"] = json.loads(saved.read_text(encoding="utf-8"))["results"]
                state["current"] = "round1"
            except (json.JSONDecodeError, KeyError):
                pass
        try:
            yield
        finally:
            await state["runner"].close()

    app = FastAPI(title="SwarmForge", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")

    async def _run(candidates, config):
        t0 = time.perf_counter()
        results = await run_all(state["runner"], candidates, config)
        for r, (_, code) in zip(results, candidates):
            r["code"] = code
        return results, _ms(t0)

    def _current():
        return state["round2"] if state["current"] == "round2" else state["round1"]

    @app.get("/")
    async def index():
        return FileResponse(ROOT / "index.html")

    @app.get("/api/state")
    async def get_state():
        return {"slots": state["slots"], "round1": state["round1"], "round2": state["round2"],
                "current": state["current"], "rerun": state["rerun"], "brain": llm_label(),
                "runner": type(state["runner"]).__name__, "runner_note": state.get("runner_note", "")}

    @app.post("/api/round1")
    async def round1():
        if busy.locked():
            raise HTTPException(409, "A run is already in progress")
        async with busy:
            client, model = _llm()
            t0 = time.perf_counter()
            candidates = await llm_generate(client, model)
            llm_ms = _ms(t0)
            results, run_ms = await _run(candidates, BASE_CONFIG)
            state.update(round1=results, round2=None, rerun=None, current="round1")
            (data_dir / "round1.json").write_text(json.dumps({"results": results}), encoding="utf-8")
            return {"round": "round1", "results": results, "llm_ms": llm_ms, "run_ms": run_ms}

    @app.post("/api/evolve")
    async def evolve():
        if not state["round1"]:
            raise HTTPException(400, "Run Round 1 first")
        if busy.locked():
            raise HTTPException(409, "A run is already in progress")
        async with busy:
            client, model = _llm()
            done = [r for r in state["round1"] if r.get("status") == "completed"]
            top = sorted(done, key=lambda r: r["score"], reverse=True)[:2]
            t0 = time.perf_counter()
            mutations = await llm_mutate(client, model, top, N_SANDBOXES - 1) if top else []
            llm_ms = _ms(t0)
            candidates = build_round2(state["round1"], mutations)
            results, run_ms = await _run(candidates, BASE_CONFIG)
            state.update(round2=results, rerun=None, current="round2")
            return {"round": "round2", "results": results, "llm_ms": llm_ms, "run_ms": run_ms}

    @app.post("/api/rerun")
    async def rerun(body: dict = Body(default_factory=dict)):
        current = _current()
        if not current:
            raise HTTPException(400, "Run Round 1 first")
        if busy.locked():
            raise HTTPException(409, "A run is already in progress")
        config = {"walls": body.get("walls") or [], "kill_robot": body.get("kill_robot"), "noise": 0.0}
        async with busy:
            candidates = [(r["strategy_name"], r["code"]) for r in current]
            results, run_ms = await _run(candidates, config)
            state["rerun"] = {"config": config, "results": results, "of": state["current"]}
            return {"round": f"{state['current']}_rerun", "results": results, "config": config, "run_ms": run_ms}

    @app.get("/api/export")
    async def export():
        pool = (state["rerun"] or {}).get("results") or _current()
        done = [r for r in pool or [] if r.get("status") == "completed"]
        if not done:
            raise HTTPException(400, "No completed run to export")
        best = max(done, key=lambda r: r["score"])
        header = f"# SwarmForge winning policy: {best['strategy_name']} (score {best['score']})\n"
        return Response(header + best["code"], media_type="text/x-python",
                        headers={"Content-Disposition": 'attachment; filename="controller.py"'})

    @app.post("/api/save_demo")
    async def save_demo():
        snap = {k: state[k] for k in ("slots", "round1", "round2", "rerun", "current")}
        snap["brain"] = llm_label()
        (data_dir / "demo_run.json").write_text(json.dumps(snap), encoding="utf-8")
        return {"saved": True}

    @app.get("/api/demo")
    async def demo():
        path = data_dir / "demo_run.json"
        if not path.exists():
            raise HTTPException(404, "No demo_run.json saved yet")
        return JSONResponse(json.loads(path.read_text(encoding="utf-8")))

    return app


# Indirections so the module-level names stay patchable and readable.
def _make_llm():
    return llm.make_client()


def llm_label() -> str:
    return llm.provider_label()


async def llm_generate(client, model):
    return await llm.generate_round1(client, model)


async def llm_mutate(client, model, top, n):
    return await llm.mutate(client, model, top, n)


app = create_app()
