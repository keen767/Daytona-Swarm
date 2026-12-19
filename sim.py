"""SwarmForge grid simulator.

Runs inside each Daytona sandbox:  python sim.py config.json
Imports choose_move from controller.py (same directory), evaluates it on 3 seeded
maps and prints exactly ONE JSON object to stdout. All debug output goes to stderr.
Standard library only.
"""
from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import random
import sys
import traceback
from collections import Counter, deque
from dataclasses import dataclass

SIZE = 20
MAX_TICKS = 200
NUM_TARGETS = 5
WALL_DENSITY = 0.12
SEEDS = (0, 1, 2)
STARTS = [(1, 1), (2, 1), (1, 2), (2, 2)]
MOVES = {"N": (0, -1), "S": (0, 1), "E": (1, 0), "W": (-1, 0), "STAY": (0, 0)}


@dataclass
class GridMap:
    walls: set
    targets: list
    starts: list


def score(m: dict) -> int:
    return int(1000 * m["targets_found"] + 10 * m["unique_cells"] - 50 * m["collisions"]
               - 2 * m["duplicate_visits"] - 1 * m["ticks"])


def _in_grid(c) -> bool:
    return 0 <= c[0] < SIZE and 0 <= c[1] < SIZE


def _reachable(walls: set, src: tuple) -> set:
    seen, q = {src}, deque([src])
    while q:
        x, y = q.popleft()
        for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            c = (x + dx, y + dy)
            if _in_grid(c) and c not in walls and c not in seen:
                seen.add(c)
                q.append(c)
    return seen


def generate_map(seed: int, extra_walls=()) -> GridMap:
    rng = random.Random(seed)
    border = {(x, y) for x in range(SIZE) for y in range(SIZE)
              if x in (0, SIZE - 1) or y in (0, SIZE - 1)}
    base_zone = {(x, y) for x in range(1, 4) for y in range(1, 4)}
    while True:
        walls = set(border)
        for x in range(1, SIZE - 1):
            for y in range(1, SIZE - 1):
                if (x, y) not in base_zone and rng.random() < WALL_DENSITY:
                    walls.add((x, y))
        open_cells = _reachable(walls, STARTS[0])
        candidates = sorted(c for c in open_cells if c[0] + c[1] >= 8)
        if len(candidates) >= NUM_TARGETS:
            targets = rng.sample(candidates, NUM_TARGETS)
            break
    for c in extra_walls or ():
        try:
            if len(c) != 2:
                continue
            c = (int(c[0]), int(c[1]))
        except (TypeError, ValueError, OverflowError):
            continue  # malformed wall entries are ignored, never fatal
        if _in_grid(c) and c not in STARTS and c not in targets:
            walls.add(c)
    return GridMap(walls=walls, targets=targets, starts=list(STARTS))


def _local_view(grid: GridMap, pos, occupied: set, unfound: set, rng, noise: float):
    x, y = pos
    view = []
    for dy in (-1, 0, 1):
        row = []
        for dx in (-1, 0, 1):
            c = (x + dx, y + dy)
            if dx == 0 and dy == 0:
                row.append(".")
                continue
            if not _in_grid(c) or c in grid.walls:
                ch = "#"
            elif c in occupied:
                ch = "R"
            elif c in unfound:
                ch = "T"
            else:
                ch = "."
            if noise and rng.random() < noise:
                ch = "."
            row.append(ch)
        view.append(row)
    return view


def run_episode(choose_move, grid: GridMap, seed: int, kill_robot: dict | None = None,
                noise: float = 0.0, max_ticks: int = MAX_TICKS) -> dict:
    rng = random.Random(seed * 7919 + 1)
    random.seed(seed)  # controllers that use the global random module replay identically (elitism relies on it)
    n = len(grid.starts)
    pos = list(grid.starts)
    alive = [True] * n
    mems = [{} for _ in range(n)]
    visited = set(grid.starts)
    unfound = set(grid.targets)
    found: list = []
    collisions = duplicates = errors = moves = 0
    collision_cells: Counter = Counter()
    frames = []
    ticks = 0
    kill_id = kill_tick = None
    if isinstance(kill_robot, dict):
        try:
            kill_id, kill_tick = int(kill_robot.get("id")), int(kill_robot.get("tick", 0))
        except (TypeError, ValueError, OverflowError):
            kill_id = None

    for tick in range(max_ticks):
        if kill_id is not None and 0 <= kill_id < n and tick >= kill_tick:
            alive[kill_id] = False
        live = [i for i in range(n) if alive[i]]
        snapshot = {i: pos[i] for i in live}
        occupied = set(snapshot.values())

        intents = {}
        for i in live:
            mates = {j: p for j, p in snapshot.items() if j != i}
            view = _local_view(grid, pos[i], occupied - {pos[i]}, unfound, rng, noise)
            try:
                mv = choose_move(i, pos[i], view, set(visited), mates, mems[i])
            except KeyboardInterrupt:
                raise
            except BaseException:  # includes SystemExit from exit() in controller code
                mv = None
            if not isinstance(mv, str) or mv not in MOVES:
                errors += 1
                mv = "STAY"
            dx, dy = MOVES[mv]
            dest = (pos[i][0] + dx, pos[i][1] + dy)
            if mv != "STAY" and (not _in_grid(dest) or dest in grid.walls):
                collisions += 1
                collision_cells[dest] += 1
                dest = pos[i]
            intents[i] = dest

        blocked_once: set = set()
        changed = True
        while changed:
            changed = False
            counts = Counter(intents.values())
            blocked = set()
            for i, d in intents.items():
                if d == snapshot[i]:
                    continue
                if counts[d] > 1:
                    blocked.add(i)
                    continue
                for j, dj in intents.items():
                    if j != i and snapshot[j] == d and (dj == snapshot[j] or dj == snapshot[i]):
                        blocked.add(i)  # into a robot that stays, or a head-on swap
                        break
            for i in blocked:
                if i not in blocked_once:
                    collisions += 1
                    collision_cells[intents[i]] += 1
                    blocked_once.add(i)
                intents[i] = snapshot[i]
                changed = True

        for i in live:
            new = intents[i]
            if new != pos[i]:
                moves += 1
                if new in visited:
                    duplicates += 1
                visited.add(new)
                pos[i] = new
                if new in unfound:
                    unfound.discard(new)
                    found.append(new)

        frames.append({
            "tick": tick,
            "robots": [list(pos[i]) if alive[i] else None for i in range(n)],
            "found_targets": [list(t) for t in found],
        })
        ticks = tick + 1
        if not unfound:
            break

    return {
        "targets_found": len(found), "total_targets": len(grid.targets),
        "unique_cells": len(visited), "collisions": collisions,
        "duplicate_visits": duplicates, "ticks": ticks, "controller_errors": errors,
        "moves": moves, "frames": frames, "collision_cells": collision_cells,
        "killed": (kill_id, kill_tick) if kill_id is not None and 0 <= kill_id < n else None,
    }


def _fail_summary(m: dict) -> str:
    parts = []
    if m["collisions"]:
        cell, _ = m["collision_cells"].most_common(1)[0]
        parts.append(f"{m['collisions']} collisions, worst near ({cell[0]}, {cell[1]})")
    if m["duplicate_visits"] and m["moves"]:
        pct = round(100 * m["duplicate_visits"] / m["moves"])
        parts.append(f"{m['duplicate_visits']} duplicate visits ({pct}% of moves re-walked explored cells)")
    missing = m["total_targets"] - m["targets_found"]
    if missing:
        parts.append(f"{missing} of {m['total_targets']} targets never found")
    if m["controller_errors"]:
        parts.append(f"{m['controller_errors']} invalid moves or controller exceptions")
    if m["killed"]:
        parts.append(f"Robot {m['killed'][0]} went offline at tick {m['killed'][1]}")
    if not parts:
        return "Clean run: all targets found with no collisions."
    return "; ".join(parts) + "."


def _map_json(grid: GridMap) -> dict:
    return {"size": SIZE, "walls": [list(c) for c in sorted(grid.walls)],
            "targets": [list(t) for t in grid.targets], "starts": [list(s) for s in grid.starts]}


METRICS = ("targets_found", "unique_cells", "collisions", "duplicate_visits", "ticks", "controller_errors")


def evaluate(choose_move, walls=(), kill_robot=None, noise: float = 0.0, seeds=SEEDS) -> dict:
    runs, grids = [], []
    for s in seeds:
        g = generate_map(s, walls)
        grids.append(g)
        runs.append(run_episode(choose_move, g, seed=s, kill_robot=kill_robot, noise=noise))
    out = {"status": "completed"}
    for k in METRICS:
        out[k] = round(sum(r[k] for r in runs) / len(runs))
    out["total_targets"] = NUM_TARGETS
    out["seed_scores"] = [score(r) for r in runs]
    out["score"] = round(sum(out["seed_scores"]) / len(runs))
    out["fail_summary"] = "On the map shown: " + _fail_summary(runs[0])
    out["frames"] = runs[0]["frames"]
    out["map"] = _map_json(grids[0])
    return out


def crashed_result(error: str, walls=()) -> dict:
    out = {"status": "crashed", "error": error, "score": 0, "total_targets": NUM_TARGETS,
           "seed_scores": [], "fail_summary": f"Controller failed: {error}", "frames": [],
           "map": _map_json(generate_map(SEEDS[0], walls))}
    out.update({k: 0 for k in METRICS})
    return out


def main(argv) -> int:
    cfg = {}
    if len(argv) > 1:
        with open(argv[1], encoding="utf-8") as f:
            cfg = json.load(f)
    walls = cfg.get("walls") or []
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        with contextlib.redirect_stdout(sys.stderr):  # controller prints must not corrupt stdout
            spec = importlib.util.spec_from_file_location("controller", os.path.join(here, "controller.py"))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            fn = getattr(mod, "choose_move", None)
            if not callable(fn):
                raise AttributeError("controller.py does not define choose_move")
            out = evaluate(fn, walls=walls, kill_robot=cfg.get("kill_robot"),
                           noise=float(cfg.get("noise") or 0.0))
    except Exception as e:  # noqa: BLE001 - any controller failure becomes a crashed result
        traceback.print_exc(file=sys.stderr)
        out = crashed_result(f"{type(e).__name__}: {e}", walls)
    out["strategy_name"] = cfg.get("strategy_name", "unknown")
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
