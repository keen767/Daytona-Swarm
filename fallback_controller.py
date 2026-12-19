"""Hand-written baseline swarm controller: frontier exploration with teammate repulsion.

Each robot keeps its own wall/target memory, heads for a visible target if one is in view,
otherwise walks the shortest known-safe path to the nearest unexplored cell that is closer to
it than to any teammate. Standard library only.
"""
from collections import deque

SIZE = 20
STEPS = {"N": (0, -1), "S": (0, 1), "E": (1, 0), "W": (-1, 0)}


def _absorb_view(mem, pos, local_view):
    walls, targets = mem.setdefault("walls", set()), mem.setdefault("targets", set())
    x, y = pos
    for r, row in enumerate(local_view):
        for c, ch in enumerate(row):
            cell = (x + c - 1, y + r - 1)
            if ch == "#":
                walls.add(cell)
            elif ch == "T":
                targets.add(cell)
            elif ch == ".":
                targets.discard(cell)
    targets.discard(pos)


def _bfs(start, blocked, walls):
    parent, dist = {start: None}, {start: 0}
    q = deque([start])
    while q:
        cur = q.popleft()
        for d, (dx, dy) in STEPS.items():
            nxt = (cur[0] + dx, cur[1] + dy)
            if (nxt in dist or nxt in walls or nxt in blocked
                    or not (1 <= nxt[0] <= SIZE - 2 and 1 <= nxt[1] <= SIZE - 2)):
                continue
            parent[nxt], dist[nxt] = (cur, d), dist[cur] + 1
            q.append(nxt)
    return parent, dist


def _first_step(parent, goal):
    move = None
    while parent[goal] is not None:
        goal, move = parent[goal]
    return move


def choose_move(robot_id, pos, local_view, shared_visited, teammates, mem):
    _absorb_view(mem, pos, local_view)
    walls = mem["walls"]

    # Deadlock breaker: if stuck for 3 ticks, take any open step.
    mem["stuck"] = mem.get("stuck", 0) + 1 if mem.get("last") == pos else 0
    mem["last"] = pos
    occupied = set(teammates.values())
    # Give way: never step into a cell a lower-id teammate could also step into this tick.
    for d, (dx, dy) in STEPS.items():
        c = (pos[0] + dx, pos[1] + dy)
        if any(tid < robot_id and abs(c[0] - tx) + abs(c[1] - ty) == 1
               for tid, (tx, ty) in teammates.items()):
            occupied.add(c)
    if mem["stuck"] >= 3:
        mem["stuck"] = 0
        opts = [d for d, (dx, dy) in STEPS.items()
                if (pos[0] + dx, pos[1] + dy) not in walls | occupied]
        if opts:
            return opts[(robot_id + len(shared_visited)) % len(opts)]

    parent, dist = _bfs(pos, occupied, walls)

    reachable_targets = [t for t in mem["targets"] if t in dist]
    if reachable_targets:
        goal = min(reachable_targets, key=lambda t: dist[t])
        return _first_step(parent, goal) or "STAY"

    frontier = [c for c in dist if c not in shared_visited]
    if not frontier:
        return "STAY"

    def mine(c):  # Voronoi split: cells I can reach no later than any teammate
        return all(dist[c] <= abs(c[0] - tx) + abs(c[1] - ty) for tx, ty in teammates.values())

    preferred = [c for c in frontier if mine(c)] or frontier
    goal = min(preferred, key=lambda c: (dist[c], (c[0] * 7 + c[1] * 13 + robot_id) % 5))
    return _first_step(parent, goal) or "STAY"
