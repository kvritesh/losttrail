"""A* search on an 8-connected grid.

Step cost into cell n = step_length * t_cell[n] + penalty[n]  (minutes),
step_length = 1 (orthogonal) or sqrt(2) (diagonal).
Heuristic h = octile_distance * t_min, admissible because no step can cost
less than step_length * t_min.
"""
import heapq
import math

from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

SQ2 = math.sqrt(2.0)
MOVES = ((-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
         (-1, -1, SQ2), (-1, 1, SQ2), (1, -1, SQ2), (1, 1, SQ2))


def octile(a, b):
    dr, dc = abs(a[0] - b[0]), abs(a[1] - b[1])
    return max(dr, dc) + (SQ2 - 1.0) * min(dr, dc)


def _astar(passable, t_cell, penalty, n, start, goal, t_min, use_heuristic=True):
    if start == goal:
        return [start], 0.0
    if not passable[goal[0]][goal[1]]:
        return None, math.inf
    hw = t_min if use_heuristic else 0.0
    g = {start: 0.0}
    parent = {}
    closed = set()
    heap = [(hw * octile(start, goal), 0.0, start)]
    while heap:
        _, gc, cur = heapq.heappop(heap)
        if cur in closed:
            continue
        if cur == goal:
            path = [cur]
            while cur in parent:
                cur = parent[cur]
                path.append(cur)
            return path[::-1], gc
        closed.add(cur)
        r, c = cur
        for dr, dc, length in MOVES:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < n and 0 <= nc < n) or not passable[nr][nc]:
                continue
            if dr and dc and not (passable[r + dr][c] and passable[r][c + dc]):
                continue  # no cutting corners past impassable cells
            ng = gc + length * t_cell[nr][nc] + penalty[nr][nc]
            nxt = (nr, nc)
            if ng < g.get(nxt, math.inf):
                g[nxt] = ng
                parent[nxt] = cur
                heapq.heappush(heap, (ng + hw * octile(nxt, goal), ng, nxt))
    return None, math.inf


def astar(terrain, start, goal, use_heuristic=True):
    """Fastest path on the terrain. Returns (path including start and goal, minutes)."""
    return _astar(terrain._passable_l, terrain._t_l, terrain._pen_l, terrain.size,
                  tuple(start), tuple(goal), terrain.t_min, use_heuristic)


def astar_grid(passable, cost, penalty, start, goal, t_min, use_heuristic=True):
    """A* on raw numpy arrays (used for trail generation and tests)."""
    return _astar(passable.tolist(), cost.tolist(), penalty.tolist(), passable.shape[0],
                  tuple(start), tuple(goal), t_min, use_heuristic)


def _graph(terrain):
    """Sparse directed graph of the same moves and costs A* uses (built once per terrain)."""
    g = getattr(terrain, "_graph", None)
    if g is None:
        n, P, T, pen = terrain.size, terrain._passable_l, terrain._t_l, terrain._pen_l
        rows, cols, w = [], [], []
        for r in range(n):
            for c in range(n):
                if not P[r][c]:
                    continue
                for dr, dc, length in MOVES:
                    nr, nc = r + dr, c + dc
                    if not (0 <= nr < n and 0 <= nc < n) or not P[nr][nc]:
                        continue
                    if dr and dc and not (P[r + dr][c] and P[r][c + dc]):
                        continue
                    rows.append(r * n + c)
                    cols.append(nr * n + nc)
                    w.append(length * T[nr][nc] + pen[nr][nc])
        g = csr_matrix((w, (rows, cols)), shape=(n * n, n * n))
        terrain._graph = g
    return g


def travel_times(terrain, start):
    """Single-source Dijkstra: minutes from `start` to every cell (inf if unreachable)."""
    n = terrain.size
    return dijkstra(_graph(terrain), indices=start[0] * n + start[1]).reshape(n, n)


def step_cost(terrain, a, b):
    length = SQ2 if (a[0] != b[0] and a[1] != b[1]) else 1.0
    return length * terrain.t_cell[b] + terrain.penalty[b]
