# SwarmForge — Short Design

Date: 2026-12-19 · Event: Daytona HackSprint Singapore (≈1h45 real build window, 3-min live demo)
Source spec: `daytona-swarm-hackathon-spec.md` (Downloads). This doc records the agreed changes on top of it.

## Intent
An AI swarm coach: Qwen Cloud writes competing multi-robot search-and-rescue controllers, Daytona runs each
one in its own isolated sandbox in parallel on a 20x20 grid, and Qwen evolves a better swarm from the failure
telemetry. Judged on Completeness, Innovation, Real-Life Problem Solving, Sponsored Product Usage.

## Goals
- A demo that cannot get worse on stage: Round 2 score >= Round 1 score, always.
- Visible "messy Round 1 -> clean Round 2" on the canvas in a few seconds.
- Real Daytona sandbox IDs and measured latencies on screen.
- One reliable judge twist: **Kill Robot #2**.

## Non-goals
- Continuous physics, real hardware, more than 4 sandboxes, user accounts, persistence beyond JSON files.

## Anti-goals (failure even if it "works")
- Demo stalls on an LLM call with nothing on screen.
- Round 2 visibly regresses.
- Claiming numbers we did not measure (e.g. "sub-100ms spin-up").

## Approaches considered
1. **Fully live demo** (Round 1 gen + run + evolve + Round 2 + twist in 75s): most impressive if it works,
   but Qwen latency (20-40s per round) makes it too slow and fragile. Rejected.
2. **Pre-run Round 1, live evolve + Round 2, live kill-robot rerun** — *picked*. Round 1 is cached before
   going on stage; the live part is one Qwen call + one parallel Daytona fan-out + one fast rerun with no LLM.
3. **Pure replay** of a recorded run: safest, but loses "live Daytona" credibility. Kept only as `?mode=replay`
   fallback.

## Agreed decisions (from the conversation)
- 4 sandboxes, 4 Round 1 strategies (frontier+repulsion, sector partition by robot_id, pheromone/anti-backtrack,
  greedy nearest-unvisited). The 5th (scout+sweeper) is dropped.
- **Elitism:** Round 2 = best Round 1 controller unchanged + 3 Qwen mutations.
- Round 1 pre-run and cached (`round1.json`); Round 2 runs live.
- Kill Robot #2 reruns the *current* controllers in Daytona with `kill_robot` set — no Qwen call.
- Score uses all 3 seeds (mean); replay frames come from seed 0 only.
- Export = plain file download of the winning `controller.py`.
- Wall-drawing is a stretch feature; cut it if behind at the +90 min checkpoint.
- Show measured sandbox create latency and per-run exec latency, not a marketing number.

## Sponsor integration
| Sponsor | Role | Status |
|---|---|---|
| Daytona | Runs every untrusted controller in its own sandbox, 4 in parallel | Core |
| Qwen Cloud | Generates Round 1 strategies and Round 2 mutations (OpenAI-compatible, `dashscope-intl` base URL) | Core |
| Nosana | Optional second LLM brain: an open Qwen-coder model served on a Nosana GPU job as an OpenAI-compatible endpoint; selected via `LLM_PROVIDER` env. Start the job early; never on the critical path | Stretch |
| Alook | Not integrated into the product (no public API confirmed; appears to be a multi-agent coding platform). Re-check at the workshop | Skip unless the workshop shows a quick hook |

## How it's built (builder calls marked)
- Python 3.11+, FastAPI, `daytona` SDK, `openai` SDK, one static `index.html` with `<canvas>`. No build step.
- Files: `sim.py`, `fallback_controller.py`, `app.py`, `index.html`, `.env` (keys, never committed),
  `round1.json`, `demo_run.json`.
- **Sim rules (builder call):** base zone top-left; 4 robots; 5 targets; ~12% random walls, seeded, with base
  and target cells guaranteed reachable (BFS check, regenerate otherwise). A move into a wall or off-grid =
  stay + 1 collision. Two robots moving into the same cell or swapping = both stay + 1 collision each.
  Entering a cell already in `shared_visited` = 1 duplicate visit. A target is found when a robot stands on it.
  Run ends at 200 ticks or all targets found. Controller exception or invalid return -> `STAY` and the error is
  counted, not fatal. `kill_robot` removes that robot from tick N on.
- **Controller guardrail:** strip code fences, `compile()`, require `def choose_move`; else substitute fallback.
- **Sandbox runner:** pre-create 4 sandboxes at startup (record create latency), upload `sim.py` once, upload
  `controller.py` per run, execute, parse the last stdout line as JSON. Parallel via `asyncio.gather` +
  `asyncio.to_thread`. Any sandbox failure -> card shows `Crashed`, score 0, demo continues.
- **Endpoints:** `GET /`, `POST /api/round1` (pre-run, writes `round1.json`), `POST /api/evolve` (Qwen mutate +
  Round 2), `POST /api/rerun` (`{kill_robot, walls}` on current controllers), `GET /api/state`,
  `GET /api/export`, `?mode=replay` served from `demo_run.json`.

## Left to the builder
Exact Daytona SDK call names (confirm at the workshop), Qwen model ID (`qwen-plus` default; use a coder model if
listed), colors/layout of the dashboard, prompt wording.
