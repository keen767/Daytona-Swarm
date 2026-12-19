import ast
from pathlib import Path

import fallback_controller as fallback
from sim import evaluate

SRC = (Path(__file__).resolve().parent.parent / "fallback_controller.py").read_text()


def test_fallback_finds_most_targets_cleanly():
    out = evaluate(fallback.choose_move)
    assert out["targets_found"] >= 4 and out["collisions"] <= 5 and out["controller_errors"] == 0


def test_fallback_survives_killed_robot():
    out = evaluate(fallback.choose_move, kill_robot={"id": 2, "tick": 40})
    assert out["targets_found"] >= 3


def test_fallback_is_stdlib_only():
    allowed = {"collections", "heapq", "math", "random", "itertools", "functools", "typing", "__future__"}
    for node in ast.walk(ast.parse(SRC)):
        if isinstance(node, ast.Import):
            assert all(a.name.split(".")[0] in allowed for a in node.names)
        if isinstance(node, ast.ImportFrom):
            assert node.module.split(".")[0] in allowed
