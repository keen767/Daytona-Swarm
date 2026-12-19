"""LLM side of SwarmForge: Qwen Cloud (or a Nosana-hosted model) writes and evolves controllers.

Any OpenAI-compatible endpoint works; LLM_PROVIDER picks which env vars are used.
Every candidate passes a guardrail (clean_code + validate); anything that fails is
replaced by the hand-written fallback controller so a round always has 4 runnable entries.
"""
from __future__ import annotations

import ast
import asyncio
import logging
import os
import re
import sys
from pathlib import Path

from openai import AsyncOpenAI

log = logging.getLogger("swarmforge.llm")

FALLBACK_SRC = (Path(__file__).resolve().parent / "fallback_controller.py").read_text(encoding="utf-8")

# Per-call LLM timeouts (seconds). Rewrites carry two controllers' code in the prompt, so they take longer.
ROUND1_TIMEOUT_S = 45
MUTATE_TIMEOUT_S = 75

STRATEGIES = ["frontier_repulsion", "sector_partition", "pheromone_trail", "greedy_nearest_unvisited"]

STRATEGY_BRIEFS = {
    "frontier_repulsion": "Frontier exploration with teammate repulsion: walk toward the nearest cell not in "
                          "shared_visited, preferring cells far from teammates.",
    "sector_partition": "Sector partitioning by robot_id: split the 20x20 grid into one region per robot and "
                        "have each robot sweep its own region in a lawn-mower pattern.",
    "pheromone_trail": "Pheromone / anti-backtracking trail follower: keep visit counts in mem and step to the "
                       "neighbouring open cell with the lowest count.",
    "greedy_nearest_unvisited": "Greedy nearest-unvisited: step to any adjacent open cell not in shared_visited; "
                                "if none, wander.",
}

COLLISION_RECIPE = (
    "How collisions work: all robots decide from the same snapshot, then move at once. A move is blocked (and "
    "costs a collision) if it enters a wall, a cell another robot also enters, a swap, or the cell of a robot that "
    "stays. Proven fix: read local_view before moving and never enter '#'; never enter a teammate's current cell; "
    "give lower robot_id the right of way, i.e. never step into a cell that is 4-adjacent to a teammate with a "
    "lower robot_id. If every safe move is blocked, return 'STAY'.")
SEARCH_RECIPE = (
    "Proven search: remember every wall seen in local_view in mem; each tick run BFS over cells not known to be "
    "walls (stay inside 1..18) from pos to the nearest cell not in shared_visited, preferring cells that are closer "
    "to you than to any teammate (Manhattan distance) so robots split the map; step along that path. If a 'T' is "
    "visible, go to it first.")

MUTATION_FOCI = [
    ("collision_free", "Eliminate robot-to-robot and wall collisions while keeping the search behaviour. "
                       + COLLISION_RECIPE),
    ("low_overlap", "Cut duplicate visits and overlap between robots and reach every victim sooner. "
                    + SEARCH_RECIPE + " " + COLLISION_RECIPE),
    ("fault_tolerant", "Stay effective if a teammate goes offline mid-run: it simply disappears from `teammates`, "
                       "so the 'closer to me than to any teammate' split re-divides its area automatically. "
                       + SEARCH_RECIPE + " " + COLLISION_RECIPE),
]

CONTRACT = """You write Python controllers for a multi-robot search-and-rescue swarm.

Write exactly one function, standard library only:

def choose_move(robot_id: int, pos: tuple[int, int], local_view: list[list[str]],
                shared_visited: set[tuple[int, int]], teammates: dict[int, tuple[int, int]],
                mem: dict) -> str:
    # return one of 'N', 'S', 'E', 'W', 'STAY'

World:
- 20x20 grid, coordinates (x, y). 'N' is y-1, 'S' is y+1, 'E' is x+1, 'W' is x-1. Border cells are walls.
- About 12% of interior cells are walls. 4 robots (ids 0-3) start at (1,1), (2,1), (1,2), (2,2).
- 5 hidden targets; a target is found when a robot stands on it. Max 200 ticks; the run ends early when all are found.
- local_view is 3x3 around the robot: local_view[dy+1][dx+1]; row 0 is north, column 0 is west, centre is the robot.
  Legend: '#' wall, '.' open, 'T' unfound target, 'R' another robot. It is the ONLY way to see walls and targets.
- shared_visited: every cell any robot has stood on. teammates: live teammates' positions (excludes yourself).
- mem: a dict private to this robot that persists across ticks (store maps, plans, counters here).
- Moving into a wall, or into the same cell as another robot, or swapping with a robot, is a collision: you stay put.
- An exception or an invalid return value makes the robot STAY.

Score (higher is better):
  1000 * targets_found + 10 * unique_cells_explored - 50 * collisions - 2 * duplicate_cell_visits - 1 * ticks_taken

Rules: standard library only (collections, heapq, math, random, itertools are fine). No I/O, no print, no
global mutable state shared between robots except via the arguments. Each call must be fast (well under 1 ms).
Reply with ONE ```python code block containing the full module and nothing else."""


def clean_code(text: str) -> str:
    text = text or ""
    m = re.search(r"```(?:python|py)?[ \t]*\r?\n(.*?)(?:```|$)", text, re.S)
    if m:
        return m.group(1).strip() + "\n"
    lines = text.splitlines()
    start = re.compile(r"^(import |from |def |class |@|#|\"\"\"|[A-Z_][A-Z0-9_]*\s*=)")
    for i, line in enumerate(lines):
        if start.match(line):
            return "\n".join(lines[i:]).strip() + "\n"
    return text.strip() + "\n"


def validate(code: str) -> bool:
    try:
        tree = ast.parse(code)
        compile(code, "controller.py", "exec")
    except (SyntaxError, ValueError):
        return False
    stdlib = set(sys.stdlib_module_names)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(a.name.split(".")[0] not in stdlib for a in node.names):
            return False
        if isinstance(node, ast.ImportFrom) and (node.level or (node.module or "").split(".")[0] not in stdlib):
            return False
    return any(isinstance(n, ast.FunctionDef) and n.name == "choose_move" for n in tree.body)


def provider_label() -> str:
    return "Nosana" if os.environ.get("LLM_PROVIDER", "qwen").lower() == "nosana" else "Qwen Cloud"


def make_client() -> tuple[AsyncOpenAI, str]:
    if os.environ.get("LLM_PROVIDER", "qwen").lower() == "nosana":
        key, url, model = (os.environ.get("NOSANA_API_KEY") or "none", os.environ.get("NOSANA_BASE_URL"),
                           os.environ.get("NOSANA_MODEL", "qwen2.5-coder:7b"))
    else:
        key, url, model = (os.environ.get("QWEN_API_KEY") or "missing",
                           os.environ.get("QWEN_BASE_URL", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"),
                           os.environ.get("QWEN_MODEL", "qwen-plus"))
    # Fail fast on stage: a stalled endpoint falls back to the baseline instead of eating the demo slot.
    return AsyncOpenAI(api_key=key, base_url=url, timeout=40, max_retries=0), model


def _no_thinking() -> dict:
    """Qwen3-style models think before answering; for code generation that only burns time and tokens."""
    if os.environ.get("LLM_PROVIDER", "qwen").lower() == "nosana":
        return {"chat_template_kwargs": {"enable_thinking": False}}  # vLLM / OpenAI-compatible servers
    return {"enable_thinking": False}  # Qwen Cloud (DashScope)


async def _ask(client, model: str, user_prompt: str, name: str, timeout: float = 45,
               temperature: float = 0.7) -> tuple[str, str]:
    try:
        resp = await client.chat.completions.create(
            model=model, temperature=temperature, max_tokens=3000, extra_body=_no_thinking(), timeout=timeout,
            messages=[{"role": "system", "content": CONTRACT}, {"role": "user", "content": user_prompt}])
        code = clean_code(resp.choices[0].message.content)
        if validate(code):
            return name, code
        log.warning("candidate %s failed validation; using fallback", name)
    except Exception as e:  # noqa: BLE001 - an LLM failure must never stop a round
        log.warning("candidate %s LLM call failed: %s", name, e)
    return f"{name}_fallback", FALLBACK_SRC


async def generate_round1(client, model: str) -> list[tuple[str, str]]:
    prompts = [(s, f"Strategy to implement: {STRATEGY_BRIEFS[s]}\nKeep it deliberately simple and true to "
                   f"this one idea; do not blend in other strategies.") for s in STRATEGIES]
    return list(await asyncio.gather(*(_ask(client, model, p, s, ROUND1_TIMEOUT_S) for s, p in prompts)))


def _report(entry: dict) -> str:
    return (f"### {entry['strategy_name']} — score {entry['score']}, targets {entry['targets_found']}, "
            f"collisions {entry['collisions']}, duplicate visits {entry['duplicate_visits']}\n"
            f"Failure log: {entry['fail_summary']}\n```python\n{entry['code']}\n```")


async def mutate(client, model: str, top: list[dict], n: int = 3) -> list[tuple[str, str]]:
    evidence = "\n\n".join(_report(e) for e in top)
    calls = []
    for focus, instruction in MUTATION_FOCI[:n]:
        prompt = (f"These controllers were tested in parallel sandboxes. Results and failure logs:\n\n{evidence}\n\n"
                  f"Start from the best controller above and change only what is needed to fix its observed "
                  f"failures; keep everything that already scores well. "
                  f"Main goal for this variant: {instruction}")
        calls.append(_ask(client, model, prompt, f"{focus}_v2", MUTATE_TIMEOUT_S, temperature=0.4))
    return list(await asyncio.gather(*calls))
