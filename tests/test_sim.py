import json
import shutil
import subprocess
import sys
from pathlib import Path

from sim import evaluate, generate_map, run_episode, score

ROOT = Path(__file__).resolve().parent.parent


def stay(*a):
    return "STAY"


def boom(*a):
    raise RuntimeError("x")


def test_map_is_deterministic_and_reachable():
    a, b = generate_map(0), generate_map(0)
    assert a == b and len(a.targets) == 5 and a.starts == [(1, 1), (2, 1), (1, 2), (2, 2)]
    assert all(t not in a.walls for t in a.targets)


def test_different_seeds_give_different_maps():
    assert generate_map(0) != generate_map(1)


def test_score_formula():
    m = dict(targets_found=2, unique_cells=10, collisions=1, duplicate_visits=5, ticks=100)
    assert score(m) == 2000 + 100 - 50 - 10 - 100


def test_stay_controller_runs_full_length():
    m = run_episode(stay, generate_map(0), seed=0)
    assert m["ticks"] == 200 and m["collisions"] == 0 and m["unique_cells"] == 4
    assert len(m["frames"]) == 200


def test_bad_controller_is_not_fatal():  # Review Focus 1
    m = run_episode(boom, generate_map(0), seed=0, max_ticks=5)
    assert m["controller_errors"] == 4 * 5


def test_garbage_return_counts_as_error():  # Review Focus 1
    m = run_episode(lambda *a: "n", generate_map(0), seed=0, max_ticks=2)
    assert m["controller_errors"] == 4 * 2 and m["collisions"] == 0


def test_swap_counts_as_collision():  # robot 0 at (1,1) E, robot 1 at (2,1) W
    swap = lambda rid, *a: {0: "E", 1: "W"}.get(rid, "STAY")
    m = run_episode(swap, generate_map(0), seed=0, max_ticks=1)
    assert m["collisions"] == 2 and m["frames"][0]["robots"][:2] == [[1, 1], [2, 1]]


def test_moving_into_border_wall_is_collision():
    north = lambda rid, *a: "N" if rid == 0 else "STAY"
    m = run_episode(north, generate_map(0), seed=0, max_ticks=1)
    assert m["collisions"] == 1 and m["frames"][0]["robots"][0] == [1, 1]


def test_kill_robot_edge_cases():  # Review Focus 4
    g = generate_map(0)
    assert run_episode(stay, g, seed=0, kill_robot={"id": 99, "tick": 0})["ticks"] == 200
    m = run_episode(stay, g, seed=0, kill_robot={"id": 1, "tick": 0}, max_ticks=3)
    assert m["frames"][0]["robots"][1] is None


def test_extra_walls_skip_starts_and_targets():  # Review Focus 5
    g0 = generate_map(0)
    free = next((x, y) for x in range(3, 18) for y in range(3, 18)
                if (x, y) not in g0.walls and (x, y) not in g0.targets)
    g = generate_map(0, extra_walls=[g0.starts[0], g0.targets[0], free])
    assert g0.starts[0] not in g.walls and g0.targets[0] not in g.walls and free in g.walls


def test_controller_receives_contract_arguments():
    seen = {}

    def spy(robot_id, pos, local_view, shared_visited, teammates, mem):
        if robot_id == 0 and not seen:
            seen.update(pos=pos, view=local_view, visited=set(shared_visited), mates=dict(teammates))
        mem["n"] = mem.get("n", 0) + 1
        seen.setdefault("mem", {})[robot_id] = mem["n"]
        return "STAY"

    run_episode(spy, generate_map(0), seed=0, max_ticks=3)
    assert seen["pos"] == (1, 1) and len(seen["view"]) == 3 and all(len(r) == 3 for r in seen["view"])
    assert seen["view"][0][1] == "#" and seen["view"][1][2] == "R"  # wall north, robot east
    assert 0 not in seen["mates"] and seen["mates"][1] == (2, 1)
    assert (1, 1) in seen["visited"] and seen["mem"][0] == 3


def test_evaluate_contract_is_json():
    out = evaluate(stay)
    json.dumps(out)
    assert {"status", "score", "frames", "map", "fail_summary", "total_targets",
            "targets_found", "unique_cells", "collisions", "duplicate_visits", "ticks"} <= out.keys()
    assert out["status"] == "completed" and out["total_targets"] == 5
    assert out["fail_summary"].startswith("On the map shown: ")  # summary is seed 0; stats are 3-seed means


def _run_cli(tmp_path, controller_src):
    shutil.copy(ROOT / "sim.py", tmp_path / "sim.py")
    (tmp_path / "controller.py").write_text(controller_src)
    (tmp_path / "cfg.json").write_text(json.dumps(
        {"strategy_name": "t", "walls": [], "kill_robot": None, "noise": 0.0}))
    p = subprocess.run([sys.executable, "sim.py", "cfg.json"], cwd=tmp_path,
                       capture_output=True, text=True, timeout=60)
    return json.loads(p.stdout.strip().splitlines()[-1])


def test_cli_prints_contract(tmp_path):
    out = _run_cli(tmp_path, "def choose_move(*a):\n    return 'STAY'\n")
    assert out["status"] == "completed" and out["strategy_name"] == "t"


def test_cli_reports_crash_on_bad_import(tmp_path):  # Review Focus 3
    out = _run_cli(tmp_path, "import numpy_does_not_exist\n")
    assert out["status"] == "crashed" and out["score"] == 0 and "error" in out


def test_cli_reports_crash_on_missing_function(tmp_path):  # Review Focus 3
    out = _run_cli(tmp_path, "x = 1\n")
    assert out["status"] == "crashed"


# ---- final-review fixes ----
def test_unhashable_return_is_an_error_not_a_crash():  # review #3, Focus 1
    m = run_episode(lambda *a: ["N"], generate_map(0), seed=0, max_ticks=2)
    assert m["controller_errors"] == 4 * 2


def test_system_exit_in_controller_is_an_error_not_a_crash():  # review #11
    def bye(*a):
        raise SystemExit(1)
    m = run_episode(bye, generate_map(0), seed=0, max_ticks=2)
    assert m["controller_errors"] == 4 * 2


def test_controller_using_global_random_is_reproducible():  # review #1: elitism needs determinism
    import random

    def wander(*a):
        return random.choice(["N", "S", "E", "W"])
    assert evaluate(wander)["score"] == evaluate(wander)["score"]


def test_malformed_walls_are_ignored():  # review #10
    g = generate_map(0, extra_walls=[[1], ["a", "b"], None, [5, 5, 5], "xy"])
    assert len(g.targets) == 5


def test_absurd_kill_tick_does_not_crash():  # review #10
    m = run_episode(stay, generate_map(0), seed=0, kill_robot={"id": 2, "tick": 1e400}, max_ticks=3)
    assert m["ticks"] == 3
