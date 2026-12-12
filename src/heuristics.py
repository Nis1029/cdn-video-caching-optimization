"""Heuristics and baselines. All return a boolean placement X (F, N) that respects the capacities.

- greedy: lazy greedy on "latency saving per GB" (the savings function is monotone submodular in the set of
  (video, server) pairs, so marginal gains only decrease and lazy evaluation is exact).
- simulated_annealing: local search from the greedy solution (add / remove / swap moves).
- popular_everywhere: every server stores the globally most requested videos (ignores local demand).
- local_popular: every server stores the videos most requested by the regions it is closest to (no coordination).
- random_placement: random order, fill each server.
"""

from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass

import numpy as np

from src.data import Instance


@dataclass
class HeuristicResult:
    X: np.ndarray
    runtime_s: float
    info: dict


def _fill_in_order(inst: Instance, order_per_server: list[np.ndarray]) -> np.ndarray:
    """Each server n takes videos in the given order while they fit (skipping ones that do not)."""
    X = np.zeros((inst.n_videos, inst.n_servers), dtype=bool)
    for n, order in enumerate(order_per_server):
        free = inst.capacity[n]
        for f in order:
            if inst.size[f] <= free + 1e-9:
                X[f, n] = True
                free -= inst.size[f]
    return X


def popular_everywhere(inst: Instance) -> HeuristicResult:
    t0 = time.perf_counter()
    order = np.argsort(-inst.demand.sum(axis=0), kind="stable")
    X = _fill_in_order(inst, [order] * inst.n_servers)
    return HeuristicResult(X, time.perf_counter() - t0, {})


def local_popular(inst: Instance) -> HeuristicResult:
    t0 = time.perf_counter()
    nearest = np.argmin(inst.d, axis=1)                         # each region's closest server
    orders = []
    for n in range(inst.n_servers):
        mine = nearest == n
        local = inst.demand[mine].sum(axis=0) if mine.any() else inst.demand.sum(axis=0)
        orders.append(np.argsort(-local, kind="stable"))
    X = _fill_in_order(inst, orders)
    return HeuristicResult(X, time.perf_counter() - t0, {})


def random_placement(inst: Instance, seed: int = 0) -> HeuristicResult:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    X = _fill_in_order(inst, [rng.permutation(inst.n_videos) for _ in range(inst.n_servers)])
    return HeuristicResult(X, time.perf_counter() - t0, {})


def greedy(inst: Instance) -> HeuristicResult:
    """Lazy greedy: repeatedly add the (video, server) pair with the largest latency saving per GB that fits."""
    t0 = time.perf_counter()
    F, N = inst.n_videos, inst.n_servers
    lam = inst.demand                                           # (R, F)
    cur = np.repeat(inst.d0[:, None], F, axis=1)                # (R, F) current latency of each request
    free = inst.capacity.astype(float).copy()
    X = np.zeros((F, N), dtype=bool)

    def gain(f: int, n: int) -> float:
        return float(lam[:, f] @ np.maximum(cur[:, f] - inst.d[:, n], 0.0))

    # initial gains for all pairs at once: sum_r lam[r,f] * max(d0[r] - d[r,n], 0)
    g0 = lam.T @ np.maximum(inst.d0[:, None] - inst.d, 0.0)     # (F, N)
    heap = [(-g0[f, n] / inst.size[f], f, n) for f in range(F) for n in range(N) if g0[f, n] > 0]
    heapq.heapify(heap)
    evals = 0
    while heap:
        neg, f, n = heapq.heappop(heap)
        if inst.size[f] > free[n] + 1e-9:
            continue                                            # never fits again (free space only shrinks)
        ratio = gain(f, n) / inst.size[f]
        evals += 1
        if ratio <= 0:
            continue
        if heap and ratio < -heap[0][0] - 1e-15:
            heapq.heappush(heap, (-ratio, f, n))                # stale: re-insert with the updated value
            continue
        X[f, n] = True
        free[n] -= inst.size[f]
        cur[:, f] = np.minimum(cur[:, f], inst.d[:, n])
    return HeuristicResult(X, time.perf_counter() - t0, {"gain_evaluations": evals})


def _video_cost(inst: Instance, f: int, servers: np.ndarray) -> float:
    """Demand-weighted latency of video f when it is stored on `servers` (index array)."""
    lat = inst.d0 if len(servers) == 0 else np.minimum(inst.d0, inst.d[:, servers].min(axis=1))
    return float(inst.demand[:, f] @ lat)


def simulated_annealing(inst: Instance, iters: int = 50000, seed: int = 0, X0: np.ndarray | None = None,
                        t_end_ratio: float = 1e-3, t0_scale: float = 0.01) -> HeuristicResult:
    """SA over placements. Moves on a random server n and video f: remove f if stored; otherwise add f if it fits,
    else evict stored videos of n in random order until f fits (swap). Infeasible moves are rejected (never
    penalized). Geometric cooling from T0 = t0_scale * median |delta| of random probe moves to T0 * t_end_ratio
    (t0_scale = 0.01 chosen on 5 instances with |F| = 50 against the MILP optimum, see docs/decisions.md D12).
    Returns the best placement seen."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    F, N = inst.n_videos, inst.n_servers
    X = (greedy(inst).X if X0 is None else np.asarray(X0, dtype=bool)).copy()
    free = inst.capacity - inst.size @ X.astype(float)
    cost_f = np.array([_video_cost(inst, f, np.flatnonzero(X[f])) for f in range(F)])
    total = cost_f.sum()
    best, best_X = total, X.copy()
    # candidate videos: half uniform, half proportional to demand (most videos are rarely requested)
    pick = 0.5 / F + 0.5 * inst.demand.sum(axis=0) / inst.demand.sum()
    cdf = np.cumsum(pick)
    cdf /= cdf[-1]

    def propose():
        n = int(rng.integers(N))
        f = int(min(np.searchsorted(cdf, rng.random()), F - 1))
        if X[f, n]:
            return [(f, n, False)]
        if inst.size[f] <= free[n] + 1e-9:
            return [(f, n, True)]
        # swap: evict stored videos in random order until f fits (one or several)
        stored = rng.permutation(np.flatnonzero(X[:, n]))
        move, room = [], free[n]
        for g in stored:
            move.append((int(g), n, False))
            room += inst.size[g]
            if inst.size[f] <= room + 1e-9:
                return move + [(f, n, True)]
        return None

    def delta(move) -> tuple[float, dict]:
        new_cost = {}
        for f, n, add in move:
            col = X[f].copy()
            col[n] = add
            new_cost[f] = _video_cost(inst, f, np.flatnonzero(col))
        return sum(c - cost_f[f] for f, c in new_cost.items()), new_cost

    # temperature scale from probe moves
    probes = [abs(delta(m)[0]) for m in (propose() for _ in range(200)) if m is not None]
    probes = [p for p in probes if p > 0]
    T0 = t0_scale * (float(np.median(probes)) if probes else 1e-6)
    cool = t_end_ratio ** (1.0 / max(iters - 1, 1))
    T, accepted = T0, 0
    for _ in range(iters):
        move = propose()
        if move is not None:
            dlt, new_cost = delta(move)
            if dlt <= 0 or rng.random() < math.exp(-dlt / T):
                for f, n, add in move:
                    X[f, n] = add
                    free[n] += -inst.size[f] if add else inst.size[f]
                for f, c in new_cost.items():
                    cost_f[f] = c
                total += dlt
                accepted += 1
                if total < best - 1e-15:
                    best, best_X = total, X.copy()
        T *= cool
    return HeuristicResult(best_X, time.perf_counter() - t0, {"accepted": accepted, "T0": T0})
