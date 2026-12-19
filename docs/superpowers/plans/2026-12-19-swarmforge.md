# SwarmForge Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A FastAPI app where Qwen Cloud writes swarm controllers, Daytona runs 4 of them in parallel sandboxes on a 20x20 grid, and a canvas dashboard shows Round 1 → evolved Round 2 → Kill Robot #2.

**Architecture:** `sim.py` is a self-contained simulator + CLI that runs inside each sandbox and prints one JSON line. `runner.py` hides *where* sim runs (local subprocess for tests/offline, Daytona for the demo) behind one async interface. `llm.py` talks to any OpenAI-compatible endpoint (Qwen Cloud; Nosana as stretch). `app.py` orchestrates rounds and serves `index.html`.

**Tech Stack:** Python 3.11+, FastAPI, uvicorn, `daytona` SDK, `openai` SDK, pytest, vanilla JS + `<canvas>`.

**Spec:** `docs/superpowers/specs/2026-12-19-swarmforge-design.md` (plus the original `daytona-swarm-hackathon-spec.md`).

## Global Constraints
- Controllers: pure Python stdlib, one function `choose_move(robot_id, pos, local_view, shared_visited, teammates, mem) -> 'N'|'S'|'E'|'W'|'STAY'`.
- Grid 20x20, 4 robots, 5 targets, max 200 ticks, 3 seeds `(0, 1, 2)`, 4 sandboxes.
- Score: `1000*targets_found + 10*unique_cells - 50*collisions - 2*duplicate_visits - 1*ticks` (mean over seeds, rounded int).
- Coordinates are `(x, y)`; `N` = y-1, `S` = y+1, `E` = x+1, `W` = x-1. Border cells are walls.
- `sim.py` prints exactly one JSON object on stdout; everything else to stderr.
- Round 2 = best Round 1 controller unchanged (elite) + 3 Qwen mutations.
- Secrets only in `.env` (gitignored): `DAYTONA_API_KEY`, `QWEN_API_KEY`, optional `QWEN_BASE_URL` (default `https://dashscope-intl.aliyuncs.com/compatible-mode/v1`), `QWEN_MODEL` (default `qwen-plus`), `LLM_PROVIDER` (`qwen`|`nosana`), `NOSANA_BASE_URL`, `NOSANA_MODEL`, `NOSANA_API_KEY`, `RUNNER` (`daytona`|`local`).

## Review Focus
1. Controller raises, returns `None`/`'n'`/garbage → that robot STAYs, `controller_errors` increments, run completes.
2. Controller hangs (infinite loop) → that sandbox shows `crashed` after the timeout; the other 3 results still come back.
3. Qwen output with prose, code fences, missing `choose_move`, or a non-stdlib import → fallback controller substituted (or sim reports `crashed` JSON, never no-JSON).
4. `kill_robot` with an id that doesn't exist, tick 0, or killing every robot → still valid JSON, no crash.
5. Judge wall on a robot start or a target cell → ignored; a target walled off → run still completes and `total_targets` stays 5.

## Timing vs. checkpoints
Tasks 1–2 → +30 min · Task 3 → +50 min · Tasks 4–5 → +70 min · Task 6 → +90 min · Task 7 → +100 min · freeze, Task 8. If code may be written before the event, do Tasks 1, 2 and 6 beforehand.

---

### Task 1: Simulator core (`sim.py`)

**Files:**
- Create: `sim.py`, `tests/test_sim.py`, `requirements.txt`, `.gitignore`, `.env.example`

**Interfaces:**
- Produces:
  - `MOVES: dict[str, tuple[int,int]]` and `SIZE = 20`
  - `@dataclass GridMap: walls: set[tuple[int,int]]; targets: list[tuple[int,int]]; starts: list[tuple[int,int]]`
  - `generate_map(seed: int, extra_walls: list[tuple[int,int]] = ()) -> GridMap` — border walls + ~12% random interior walls; starts `[(1,1),(2,1),(1,2),(2,2)]`; 5 targets; regenerate interior until all targets BFS-reachable from `(1,1)`; `extra_walls` applied *after*, skipping starts and targets.
  - `run_episode(choose_move, grid: GridMap, seed: int, kill_robot: dict | None = None, noise: float = 0.0, max_ticks: int = 200) -> dict` with keys `targets_found, total_targets, unique_cells, collisions, duplicate_visits, ticks, controller_errors, frames, collision_cells`
  - `score(m: dict) -> int`
  - `evaluate(choose_move, walls=(), kill_robot=None, noise=0.0, seeds=(0,1,2)) -> dict` — the stdout contract: `status, score, targets_found, total_targets, unique_cells, collisions, duplicate_visits, ticks, controller_errors, fail_summary, frames, map` (means rounded to int; `frames` + `map` from seed 0; `map = {"size":20,"walls":[[x,y]...],"targets":[[x,y]...]}`)
  - CLI: `python sim.py config.json` — reads `{"strategy_name", "walls", "kill_robot", "noise"}`, imports `controller.py` from the script's directory, prints `evaluate(...)` + `strategy_name`. If import fails: prints `{"status":"crashed","error":"<msg>","score":0,...zeros}`.

Rules `run_episode` must implement (spec-pinned):
- Each tick, robots act in id order on a snapshot of positions. `local_view` is 3x3 rows `[dy+1][dx+1]` with `'#'` (wall/off-grid), `'T'` (unfound target), `'R'` (other live robot), `'.'`; with probability `noise` each non-centre cell is replaced by `'.'` (rng seeded by `seed`). `teammates` excludes self and dead robots. `mem` is a per-robot dict that persists across ticks.
- Invalid return or exception → `STAY`, `controller_errors += 1`.
- Move into wall → stay, `collisions += 1`. Two robots targeting the same cell, or swapping, or moving into a robot that stays → those robots stay, `+1` collision each. Record collision cells.
- Entering a cell already in `shared_visited` → `duplicate_visits += 1`; `unique_cells = len(shared_visited)` (starts count as visited).
- Standing on an unfound target finds it. Episode ends when all found or at `max_ticks`; `ticks` = ticks used.
- `kill_robot={"id":k,"tick":t}` removes robot k from tick t on (unknown id → ignored).
- `frames`: one per tick `{"tick", "robots": [[x,y] | null], "found_targets": [[x,y]]}`.
- `fail_summary`: one sentence built from the worst collision cell, duplicate ratio, unfound target count, and killed robot.

- [ ] **Step 1: Scaffold** — `git init`; `requirements.txt` = `fastapi uvicorn daytona openai python-dotenv pytest httpx`; `.gitignore` with `.env`, `__pycache__/`, `.venv/`; `.env.example` with the Global Constraints keys; `python -m venv .venv` and install.
- [ ] **Step 2: Write failing tests in `tests/test_sim.py`**

```python
def stay(*a): return "STAY"
def boom(*a): raise RuntimeError("x")

def test_map_is_deterministic_and_reachable():
    a, b = generate_map(0), generate_map(0)
    assert a == b and len(a.targets) == 5 and a.starts == [(1,1),(2,1),(1,2),(2,2)]
    assert all(t not in a.walls for t in a.targets)

def test_score_formula():
    assert score(dict(targets_found=2, unique_cells=10, collisions=1, duplicate_visits=5, ticks=100)) == 2000+100-50-10-100

def test_stay_controller_runs_full_length():
    m = run_episode(stay, generate_map(0), seed=0)
    assert m["ticks"] == 200 and m["collisions"] == 0 and m["unique_cells"] == 4 and len(m["frames"]) == 200

def test_bad_controller_is_not_fatal():                       # Review Focus 1
    m = run_episode(boom, generate_map(0), seed=0, max_ticks=5)
    assert m["controller_errors"] == 4 * 5

def test_swap_counts_as_collision():                           # robot 0 at (1,1) E, robot 1 at (2,1) W
    swap = lambda rid, *a: {0: "E", 1: "W"}.get(rid, "STAY")
    m = run_episode(swap, generate_map(0), seed=0, max_ticks=1)
    assert m["collisions"] == 2 and m["frames"][0]["robots"][:2] == [[1, 1], [2, 1]]

def test_kill_robot_edge_cases():                              # Review Focus 4
    g = generate_map(0)
    assert run_episode(stay, g, seed=0, kill_robot={"id": 99, "tick": 0})["ticks"] == 200
    m = run_episode(stay, g, seed=0, kill_robot={"id": 1, "tick": 0}, max_ticks=3)
    assert m["frames"][0]["robots"][1] is None

def test_extra_walls_skip_starts_and_targets():                # Review Focus 5
    g0 = generate_map(0)
    g = generate_map(0, extra_walls=[g0.starts[0], g0.targets[0], (5, 5)])
    assert g0.starts[0] not in g.walls and g0.targets[0] not in g.walls and (5, 5) in g.walls

def test_evaluate_contract_is_json():
    out = evaluate(stay)
    json.dumps(out)
    assert {"status","score","frames","map","fail_summary","total_targets"} <= out.keys()

def test_cli_reports_crash_on_bad_import(tmp_path):            # Review Focus 3
    # copy sim.py into tmp_path, write controller.py containing "import numpy_does_not_exist"
    # run [sys.executable, "sim.py", "cfg.json"] with cwd=tmp_path
    # assert json.loads(last stdout line)["status"] == "crashed"
```

- [ ] **Step 3: Run** `pytest tests/test_sim.py -v` → FAIL (module not found).
- [ ] **Step 4: Implement `sim.py`** to the Interfaces above.
- [ ] **Step 5: Run** `pytest tests/test_sim.py -v` → all PASS.
- [ ] **Step 6: Commit** `git add -A && git commit -m "sim: grid simulator, scoring, CLI contract"`

---

### Task 2: Fallback controller (`fallback_controller.py`)

**Files:**
- Create: `fallback_controller.py`, `tests/test_fallback.py`

**Interfaces:**
- Consumes: `generate_map`, `run_episode`, `evaluate` from Task 1.
- Produces: `fallback_controller.py` defining `choose_move(...)` (stdlib only). Also importable as source text: later tasks read the file contents to upload it.

Approach: frontier exploration with teammate repulsion — keep a known-walls map in `mem`, BFS from `pos` to the nearest cell not in `shared_visited` and not adjacent-claimed by a lower-id teammate's position; step toward visible `'T'` first; never step into a cell a teammate currently occupies.

- [ ] **Step 1: Write failing tests**

```python
def test_fallback_finds_most_targets_cleanly():
    out = evaluate(fallback.choose_move)
    assert out["targets_found"] >= 4 and out["collisions"] <= 5 and out["controller_errors"] == 0

def test_fallback_survives_killed_robot():
    out = evaluate(fallback.choose_move, kill_robot={"id": 2, "tick": 40})
    assert out["targets_found"] >= 3
```

- [ ] **Step 2: Run** `pytest tests/test_fallback.py -v` → FAIL.
- [ ] **Step 3: Implement** `choose_move` in `fallback_controller.py`.
- [ ] **Step 4: Run** `pytest tests/test_fallback.py -v` → PASS. Then `cp fallback_controller.py controller.py && python sim.py <cfg>` prints one JSON line. (**Checkpoint +30 min.**)
- [ ] **Step 5: Commit** `"fallback frontier controller"`

---

### Task 3: Runners (`runner.py`) — local + Daytona

**Files:**
- Create: `runner.py`, `tests/test_runner.py`

**Interfaces:**
- Consumes: `sim.py` CLI contract (Task 1).
- Produces:
  - `@dataclass SlotInfo: slot: int; sandbox_id: str; create_ms: int`
  - `class LocalRunner` and `class DaytonaRunner`, both with
    `async def setup(self, n: int) -> list[SlotInfo]` and
    `async def run(self, slot: int, name: str, code: str, config: dict, timeout_s: int = 30) -> dict`
    returning the sim JSON plus `sandbox_id`, `strategy_name`, `exec_ms`, and `status` (`completed`|`crashed`; crashed on timeout, non-zero exit, or unparsable stdout, with `score: 0`).
  - `async def run_all(runner, candidates: list[tuple[str, str]], config: dict, timeout_s: int = 30) -> list[dict]` — slot i runs candidate i, via `asyncio.gather`. Tests use `CFG = {"walls": [], "kill_robot": None, "noise": 0.0}`.
  - `def make_runner() -> LocalRunner | DaytonaRunner` from `RUNNER` env.
- `DaytonaRunner`: `setup` creates n sandboxes in parallel with `asyncio.to_thread`, timing each create; uploads `sim.py` once to each. `run` uploads `controller.py` + `config.json`, executes `python sim.py config.json` with the timeout, parses the last stdout line. Confirm exact SDK names at the workshop (expected: `Daytona().create()`, `sandbox.fs.upload_file(bytes, path)`, `sandbox.process.exec(cmd, timeout=...)` → `.result`/`.exit_code`).

- [ ] **Step 1: Write failing tests (LocalRunner only)**

```python
async def test_run_all_returns_one_result_per_candidate():
    r = LocalRunner(); await r.setup(2)
    out = await run_all(r, [("fb", FALLBACK_SRC), ("fb2", FALLBACK_SRC)], CFG)
    assert [o["status"] for o in out] == ["completed", "completed"] and out[0]["strategy_name"] == "fb"

async def test_hanging_controller_is_crashed_not_blocking():   # Review Focus 2
    r = LocalRunner(); await r.setup(2)
    hang = "def choose_move(*a):\n    while True: pass\n"
    out = await run_all(r, [("hang", hang), ("fb", FALLBACK_SRC)], CFG, timeout_s=3)
    assert out[0]["status"] == "crashed" and out[1]["status"] == "completed"
```

- [ ] **Step 2: Run** `pytest tests/test_runner.py -v` → FAIL.
- [ ] **Step 3: Implement `LocalRunner`** (temp dir per slot, `asyncio.create_subprocess_exec`, `asyncio.wait_for`) and `run_all`.
- [ ] **Step 4: Run** → PASS. Commit `"runner: local runner + fan-out"`.
- [ ] **Step 5: Implement `DaytonaRunner`** with the same interface.
- [ ] **Step 6: Smoke test** `RUNNER=daytona python -c "import asyncio,runner; ..."` running the fallback in 1 sandbox, then 4. Expected: 4 real sandbox IDs, `status: completed`. (**Checkpoint +50 min.**)
- [ ] **Step 7: Commit** `"runner: Daytona sandboxes"`

---

### Task 4: LLM client (`llm.py`)

**Files:**
- Create: `llm.py`, `tests/test_llm.py`

**Interfaces:**
- Produces:
  - `STRATEGIES = ["frontier_repulsion", "sector_partition", "pheromone_trail", "greedy_nearest_unvisited"]`
  - `clean_code(text: str) -> str` — strips ```` ``` ```` fences and leading prose; keeps the first fenced block if present.
  - `validate(code: str) -> bool` — `compile()` succeeds and an `ast` scan finds `def choose_move`.
  - `make_client() -> tuple[AsyncOpenAI, str]` from `LLM_PROVIDER` env (qwen default; nosana uses `NOSANA_*`).
  - `async def generate_round1(client, model) -> list[tuple[str, str]]` — 4 parallel calls, one per strategy; any invalid → `(name + "_fallback", FALLBACK_SRC)`.
  - `async def mutate(client, model, top: list[dict], n: int = 3) -> list[tuple[str, str]]` — `top` items have `strategy_name, code, score, collisions, duplicate_visits, targets_found, fail_summary`; n parallel calls each asked to fix a different failure mode (collisions / overlap / recovery after a robot dies); invalid → fallback.
  - Prompts include: the exact signature, the local_view legend, the coordinate/move convention, the score formula, "stdlib only, no I/O, must return within 1 ms".

- [ ] **Step 1: Write failing tests**

```python
def test_clean_code_strips_fences_and_prose():
    assert clean_code("Here you go:\n```python\ndef choose_move(*a):\n    return 'N'\n```\nEnjoy") .startswith("def choose_move")

def test_validate_rejects_missing_function_and_syntax_errors():  # Review Focus 3
    assert not validate("def other(): pass") and not validate("def choose_move(:") and validate("def choose_move(*a): return 'N'")

async def test_generate_round1_substitutes_fallback_on_garbage(fake_client_returning("sorry, I can't")):
    out = await generate_round1(fake, "m")
    assert len(out) == 4 and all(validate(code) for _, code in out)
```

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5: Live check** one real `generate_round1` call against Qwen; print names + first line of each. Commit `"llm: Qwen generate + mutate with guardrails"`.

---

### Task 5: Orchestrator + API (`app.py`)

**Files:**
- Create: `app.py`, `tests/test_app.py`

**Interfaces:**
- Consumes: `make_runner`, `run_all`, `SlotInfo` (Task 3); `make_client`, `generate_round1`, `mutate` (Task 4).
- Produces (HTTP):
  - `GET /` → `index.html`
  - `GET /api/state` → `{"slots": [SlotInfo...], "round1": [...]|null, "round2": [...]|null, "current": "round1"|"round2"}`
  - `POST /api/round1` → generates + runs Round 1, saves `round1.json` (code included per result), returns results. On startup, load `round1.json` if present.
  - `POST /api/evolve` → `build_round2` then runs it; returns round2 results.
  - `POST /api/rerun` body `{"kill_robot": {"id":2,"tick":40}|null, "walls": [[x,y]...]}` → reruns the *current* round's 4 controllers, no LLM; returns results.
  - `GET /api/export` → winning `controller.py` as `Content-Disposition: attachment`.
  - `POST /api/save_demo` → writes everything shown so far to `demo_run.json`; `GET /api/demo` returns it (used by `?mode=replay`).
  - `def build_round2(round1: list[dict], mutations: list[tuple[str,str]]) -> list[tuple[str,str]]` — `[("elite_" + best.name, best.code)] + mutations[:3]`; best = highest score among `completed`.

- [ ] **Step 1: Write failing tests** (FastAPI `TestClient`, runner = `LocalRunner`, LLM monkeypatched to return fallback code)

```python
def test_round2_starts_with_elite():
    r1 = [{"strategy_name":"a","code":"A","score":10,"status":"completed"},
          {"strategy_name":"b","code":"B","score":99,"status":"completed"},
          {"strategy_name":"c","code":"C","score":500,"status":"crashed"}]
    assert build_round2(r1, [("m1","M1"),("m2","M2"),("m3","M3")])[0] == ("elite_b", "B")

def test_evolve_never_scores_below_round1(client):
    r1 = client.post("/api/round1").json(); r2 = client.post("/api/evolve").json()
    assert max(x["score"] for x in r2) >= max(x["score"] for x in r1)

def test_rerun_kill_robot_uses_no_llm(client, llm_spy):
    client.post("/api/round1"); llm_spy.reset()
    out = client.post("/api/rerun", json={"kill_robot":{"id":2,"tick":40}, "walls":[]}).json()
    assert len(out) == 4 and llm_spy.calls == 0

def test_export_returns_python_file(client):
    client.post("/api/round1"); res = client.get("/api/export")
    assert "attachment" in res.headers["content-disposition"] and "def choose_move" in res.text
```

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement** (sandboxes set up in FastAPI `lifespan`; load `.env` via `python-dotenv`). **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `"app: rounds, elitism, rerun, export"`

---

### Task 6: Dashboard (`index.html`)

**Files:**
- Create: `index.html`

**Interfaces:**
- Consumes: the HTTP API from Task 5; result objects with `frames`, `map`, `sandbox_id`, `create_ms`, `exec_ms`, `status`, `score`, `fail_summary`.

Layout (desktop, projector-friendly): header with round label and buttons **Run Round 1**, **Evolve (Qwen)**, **Kill Robot #2**, **Export Winning Policy**; a 2x2 grid of sandbox cards, each with a 20x20 canvas, sandbox ID, create/exec ms badges, status pill (`Running`/`Crashed`/`Finished`), score bar; a bottom strip comparing best Round 1 vs best Round 2 score. Each robot gets a fixed colour; its trail is painted at ~35% opacity so overlap is visible; targets drawn as rings that fill when found. All 4 cards replay in sync at ~25 ticks/s. While a request is in flight, cards show `Running` with a spinner and the elapsed seconds. `?mode=replay` loads `/api/demo` and never calls the LLM or Daytona.

- [ ] **Step 1: Build** static canvas replay against a saved Round 1 response (`RUNNER=local`).
- [ ] **Step 2: Verify in the browser:** `uvicorn app:app --port 8000`, open `http://localhost:8000`, click Run Round 1 → 4 cards animate, scores and IDs shown, no console errors. (**Checkpoint +70 min** with Daytona runner.)
- [ ] **Step 3: Wire** Evolve, Kill Robot #2 (`{"id":2,"tick":40}`), Export, replay mode. Verify each button in the browser. (**Checkpoint +90 min.**)
- [ ] **Step 4: Commit** `"dashboard: canvas replay + controls"`

---

### Task 7 (stretch, only if green at +90 min): Nosana brain and wall drawing

**Files:**
- Modify: `llm.py`, `index.html`, `app.py`

- [ ] **Step 1: Nosana** — before hacking starts, post a Nosana job serving an open Qwen coder model with an OpenAI-compatible server (vLLM/LMDeploy template from Nosana docs) and put its URL in `NOSANA_BASE_URL`. With `LLM_PROVIDER=nosana`, run one `mutate` call live. Add a "brain: Qwen Cloud / Nosana" badge to the header. If the job isn't up by +90 min, drop it.
- [ ] **Step 2: Wall drawing** — clicking a canvas cell toggles a wall in a pending list shown on every card; Kill Robot / Rerun sends `walls`. Verify a wall placed on a start or target cell is ignored (Review Focus 5 already tested in Task 1).
- [ ] **Step 3: Commit** `"stretch: Nosana provider, judge walls"`

---

### Task 8: Demo hardening (feature freeze, last 30 min)

- [ ] **Step 1:** Run Round 1 for real on Daytona; keep `round1.json` only if Round 1 visibly shows overlap/collisions (re-run if it's already perfect).
- [ ] **Step 2:** Full dress rehearsal: Evolve → Kill Robot #2 → Export; `POST /api/save_demo`.
- [ ] **Step 3:** Open `?mode=replay` with Wi-Fi off; confirm it plays end to end.
- [ ] **Step 4:** Record a 60 s screen capture as the last-resort backup. Rehearse the 3-minute pitch twice with a timer.
- [ ] **Step 5:** `pytest -q` all green; commit `"demo assets"`.
