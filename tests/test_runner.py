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


async def test_string_hashing_is_reproducible_across_runs():  # review #1: PYTHONHASHSEED pinned
    code = ("MOVES = ['N', 'S', 'E', 'W']\n"
            "def choose_move(robot_id, pos, local_view, shared_visited, teammates, mem):\n"
            "    return MOVES[hash(f'{robot_id}-{pos}') % 4]\n")
    r = LocalRunner()
    await r.setup(1)
    scores = [(await r.run(0, "h", code, CFG))["score"] for _ in range(3)]
    assert len(set(scores)) == 1


class _FakeSandbox:
    def __init__(self, sid, fail_exec=False):
        self.id, self.fail_exec, self.uploads = sid, fail_exec, []
        self.fs = type("FS", (), {"upload_file": lambda _s, data, path: self.uploads.append(path)})()
        sb = self

        class Proc:
            def exec(self, cmd, cwd=None, env=None, timeout=None):
                if sb.fail_exec:
                    raise RuntimeError("Sandbox not found")
                return type("R", (), {"result": '{"status": "completed", "score": 7, "frames": []}', "exit_code": 0})()
        self.process = Proc()


class _FakeDaytona:
    def __init__(self, fail_first_exec=False, fail_create_at=None):
        self.created, self.deleted = [], []
        self.fail_first_exec, self.fail_create_at = fail_first_exec, fail_create_at

    def list(self):
        return []

    def create(self, params=None, timeout=60):
        n = len(self.created)
        if self.fail_create_at is not None and n == self.fail_create_at:
            raise RuntimeError("quota")
        sb = _FakeSandbox(f"sb{n}", fail_exec=self.fail_first_exec and n == 0)
        self.created.append(sb)
        return sb

    def delete(self, sb, timeout=60):
        self.deleted.append(sb.id)


async def test_vanished_sandbox_is_recreated_and_run_retried():  # review #2
    from runner import DaytonaRunner
    fake = _FakeDaytona(fail_first_exec=True)
    r = DaytonaRunner(client=fake)
    await r.setup(1)
    out = await r.run(0, "fb", FALLBACK_SRC, CFG)
    assert out["status"] == "completed" and out["sandbox_id"] == "sb1"
    assert "sim.py" in fake.created[1].uploads


async def test_partial_setup_failure_deletes_created_sandboxes():  # review #9
    from runner import DaytonaRunner
    fake = _FakeDaytona(fail_create_at=2)
    r = DaytonaRunner(client=fake)
    import pytest
    with pytest.raises(RuntimeError):
        await r.setup(4)
    assert sorted(fake.deleted) == sorted(sb.id for sb in fake.created)
