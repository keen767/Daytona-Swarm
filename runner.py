"""Where sim.py runs: a local subprocess (tests/offline) or a Daytona sandbox (demo).

Both runners share one async interface:
    slots = await runner.setup(n)
    result = await runner.run(slot, name, controller_code, config, timeout_s)
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from sim import crashed_result

ROOT = Path(__file__).resolve().parent
SIM_SRC = (ROOT / "sim.py").read_text(encoding="utf-8")
# Pin string hashing so a controller that iterates sets/dicts of strings replays identically.
SANDBOX_ENV = {"PYTHONHASHSEED": "0"}


@dataclass
class SlotInfo:
    slot: int
    sandbox_id: str
    create_ms: int

    def to_json(self) -> dict:
        return asdict(self)


def _ms(t0: float) -> int:
    return round((time.perf_counter() - t0) * 1000)


def _finish(stdout: str, exit_code, name: str, slot: "SlotInfo", exec_ms: int,
            config: dict, error: str | None = None) -> dict:
    out = None
    if error is None:
        lines = [ln for ln in (stdout or "").strip().splitlines() if ln.strip()]
        try:
            out = json.loads(lines[-1]) if lines else None
        except json.JSONDecodeError:
            out = None
        if not isinstance(out, dict):
            error = f"No JSON result (exit code {exit_code})"
    if error is not None:
        out = crashed_result(error, config.get("walls") or [])
    out.update(strategy_name=name, sandbox_id=slot.sandbox_id, create_ms=slot.create_ms, exec_ms=exec_ms)
    return out


class LocalRunner:
    """Runs sim.py in a per-slot temp directory with the local Python."""

    def __init__(self) -> None:
        self.slots: list[SlotInfo] = []
        self.dirs: list[Path] = []

    async def setup(self, n: int) -> list[SlotInfo]:
        self.slots, self.dirs = [], []
        for i in range(n):
            t0 = time.perf_counter()
            d = Path(tempfile.mkdtemp(prefix=f"swarm-{i}-"))
            (d / "sim.py").write_text(SIM_SRC, encoding="utf-8")
            self.dirs.append(d)
            self.slots.append(SlotInfo(i, f"local-{i}", _ms(t0)))
        return self.slots

    async def run(self, slot: int, name: str, code: str, config: dict, timeout_s: int = 30) -> dict:
        d, info = self.dirs[slot], self.slots[slot]
        (d / "controller.py").write_text(code, encoding="utf-8")
        (d / "config.json").write_text(json.dumps({**config, "strategy_name": name}), encoding="utf-8")
        t0 = time.perf_counter()
        env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")} | SANDBOX_ENV
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-s", "-P", "sim.py", "config.json", cwd=str(d), env=env,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        try:
            stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            return _finish("", None, name, info, _ms(t0), config, f"Timeout after {timeout_s}s")
        return _finish(stdout.decode("utf-8", "replace"), proc.returncode, name, info, _ms(t0), config)

    async def close(self) -> None:
        for d in self.dirs:
            shutil.rmtree(d, ignore_errors=True)


class DaytonaRunner:
    """One Daytona sandbox per slot; sim.py uploaded once, controller.py per run."""

    LABEL = {"app": "swarmforge"}

    def __init__(self, client=None) -> None:
        if client is None:
            from daytona import Daytona  # imported lazily so tests never need the SDK or a key

            client = Daytona().v0
        self.client = client
        self.sandboxes: list = []
        self.slots: list[SlotInfo] = []
        self.params = None

    def _stale(self) -> list:
        return [s for s in self.client.list() if (getattr(s, "labels", None) or {}).get("app") == "swarmforge"]

    async def _delete_quietly(self, sandboxes: list) -> None:
        await asyncio.gather(*(asyncio.to_thread(self.client.delete, s) for s in sandboxes),
                             return_exceptions=True)

    async def _create(self, i: int):
        t0 = time.perf_counter()
        sb = await asyncio.to_thread(self.client.create, self.params)
        create_ms = _ms(t0)
        try:
            await asyncio.to_thread(sb.fs.upload_file, SIM_SRC.encode("utf-8"), "sim.py")
        except Exception:
            await self._delete_quietly([sb])
            raise
        return sb, SlotInfo(i, sb.id, create_ms)

    async def setup(self, n: int) -> list[SlotInfo]:
        from daytona.v0 import CreateSandboxFromSnapshotParams

        # Sandboxes left by a server that was killed without shutdown: remove them first, since
        # they count against the account's CPU limit.
        try:
            await self._delete_quietly(await asyncio.to_thread(self._stale))
        except Exception:  # noqa: BLE001 - cleanup is best effort
            pass
        self.params = CreateSandboxFromSnapshotParams(
            labels=self.LABEL,
            network_block_all=True,   # untrusted AI code gets no network at all
            auto_stop_interval=30,    # minutes idle before stopping...
            ephemeral=True,           # ...and stopped sandboxes are deleted, so nothing leaks
        )
        results = await asyncio.gather(*(self._create(i) for i in range(n)), return_exceptions=True)
        errors = [r for r in results if isinstance(r, BaseException)]
        if errors:  # don't leak the sandboxes that did start; they hold CPU quota
            await self._delete_quietly([r[0] for r in results if not isinstance(r, BaseException)])
            raise errors[0]
        self.sandboxes = [sb for sb, _ in results]
        self.slots = [info for _, info in results]
        return self.slots

    async def _exec(self, slot: int, name: str, code: str, config: dict, timeout_s: int):
        sb = self.sandboxes[slot]
        await asyncio.to_thread(sb.fs.upload_file, code.encode("utf-8"), "controller.py")
        cfg = json.dumps({**config, "strategy_name": name}).encode("utf-8")
        await asyncio.to_thread(sb.fs.upload_file, cfg, "config.json")
        return await asyncio.wait_for(
            asyncio.to_thread(sb.process.exec, "python3 sim.py config.json", None, SANDBOX_ENV, timeout_s),
            timeout=timeout_s + 15)

    async def run(self, slot: int, name: str, code: str, config: dict, timeout_s: int = 30) -> dict:
        t0 = time.perf_counter()
        for attempt in (1, 2):
            try:
                res = await self._exec(slot, name, code, config, timeout_s)
                return _finish(res.result, res.exit_code, name, self.slots[slot], _ms(t0), config)
            except asyncio.TimeoutError:
                return _finish("", None, name, self.slots[slot], _ms(t0), config, f"Timeout after {timeout_s}s")
            except Exception as e:  # noqa: BLE001 - a sandbox failure must not sink the other runs
                msg = str(e)
                if "timeout" in msg.lower() or "timed out" in msg.lower():
                    return _finish("", None, name, self.slots[slot], _ms(t0), config, f"Timeout after {timeout_s}s")
                if attempt == 2:
                    return _finish("", None, name, self.slots[slot], _ms(t0), config,
                                   f"{type(e).__name__}: {msg}"[:300])
                # The sandbox may have been auto-stopped/deleted while idle: replace it and retry once.
                try:
                    await self._delete_quietly([self.sandboxes[slot]])
                    self.sandboxes[slot], self.slots[slot] = await self._create(slot)
                except Exception as e2:  # noqa: BLE001
                    return _finish("", None, name, self.slots[slot], _ms(t0), config,
                                   f"{type(e2).__name__}: {e2}"[:300])

    async def close(self) -> None:
        await self._delete_quietly(self.sandboxes)


async def run_all(runner, candidates: list[tuple[str, str]], config: dict, timeout_s: int = 30) -> list[dict]:
    return list(await asyncio.gather(*(
        runner.run(i, name, code, config, timeout_s) for i, (name, code) in enumerate(candidates))))


def make_runner():
    """Daytona unless RUNNER=local is set explicitly: LLM-written code should not run on the host by default."""
    return LocalRunner() if os.environ.get("RUNNER", "daytona").lower() == "local" else DaytonaRunner()
