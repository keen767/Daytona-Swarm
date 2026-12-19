from pathlib import Path

from runner import LocalRunner, SlotInfo, run_all

FALLBACK_SRC = (Path(__file__).resolve().parent.parent / "fallback_controller.py").read_text()
CFG = {"walls": [], "kill_robot": None, "noise": 0.0}


async def test_setup_returns_slot_info():
    r = LocalRunner()
    slots = await r.setup(2)
    assert [s.slot for s in slots] == [0, 1] and all(isinstance(s, SlotInfo) for s in slots)
    assert all(s.sandbox_id.startswith("local-") and s.create_ms >= 0 for s in slots)


async def test_run_all_returns_one_result_per_candidate():
    r = LocalRunner()
    await r.setup(2)
    out = await run_all(r, [("fb", FALLBACK_SRC), ("fb2", FALLBACK_SRC)], CFG)
    assert [o["status"] for o in out] == ["completed", "completed"]
    assert out[0]["strategy_name"] == "fb" and out[1]["strategy_name"] == "fb2"
    assert out[0]["sandbox_id"] == "local-0" and out[0]["exec_ms"] > 0 and out[0]["score"] > 0


async def test_hanging_controller_is_crashed_not_blocking():  # Review Focus 2
    r = LocalRunner()
    await r.setup(2)
    hang = "def choose_move(*a):\n    while True: pass\n"
    out = await run_all(r, [("hang", hang), ("fb", FALLBACK_SRC)], CFG, timeout_s=3)
    assert out[0]["status"] == "crashed" and out[0]["score"] == 0 and "timeout" in out[0]["error"].lower()
    assert out[1]["status"] == "completed"


async def test_config_reaches_the_simulator():
    r = LocalRunner()
    await r.setup(1)
    out = await r.run(0, "fb", FALLBACK_SRC, {"walls": [], "kill_robot": {"id": 2, "tick": 0}, "noise": 0.0})
    assert out["frames"][0]["robots"][2] is None
