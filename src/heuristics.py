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
from src.evaluate import served_latency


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


def greedy(inst: Instance, per_gb: bool = True) -> HeuristicResult:
    """Lazy greedy: repeatedly add the (video, server) pair with the largest latency saving per GB that fits.

    per_gb=False ranks by the absolute saving instead (the "unit-cost" greedy, which prefers large valuable videos);
    `greedy_plus` combines both."""
    t0 = time.perf_counter()
    unit = inst.size if per_gb else np.ones(inst.n_videos)
    F, N = inst.n_videos, inst.n_servers
    lam = inst.demand                                           # (R, F)
    cur = np.repeat(inst.d0[:, None], F, axis=1)                # (R, F) current latency of each request
    free = inst.capacity.astype(float).copy()
    X = np.zeros((F, N), dtype=bool)

    def gain(f: int, n: int) -> float:
        return float(lam[:, f] @ np.maximum(cur[:, f] - inst.d[:, n], 0.0))

    # initial gains for all pairs at once: sum_r lam[r,f] * max(d0[r] - d[r,n], 0)
    g0 = lam.T @ np.maximum(inst.d0[:, None] - inst.d, 0.0)     # (F, N)
    heap = [(-g0[f, n] / unit[f], f, n) for f in range(F) for n in range(N) if g0[f, n] > 0]
    heapq.heapify(heap)
    evals = 0
    while heap:
        neg, f, n = heapq.heappop(heap)
        if inst.size[f] > free[n] + 1e-9:
            continue                                            # never fits again (free space only shrinks)
        ratio = gain(f, n) / unit[f]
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


def _best_and_second(inst: Instance, X: np.ndarray):
    """Per request (r, f): latency of the best holder (origin included), its index (N = origin) and the latency of
    the second-best holder, i.e. the latency if the best server dropped the video."""
    R, N = inst.n_regions, inst.n_servers
    lat = np.where(X[None, :, :], inst.d[:, None, :], np.inf)                   # (R, F, N)
    lat = np.concatenate([lat, np.broadcast_to(inst.d0[:, None, None], (R, X.shape[0], 1))], axis=2)
    part = np.argpartition(lat, 1, axis=2)[:, :, :2]
    l2 = np.take_along_axis(lat, part, axis=2)
    swap = l2[:, :, 1] < l2[:, :, 0]
    a1 = np.where(swap, part[:, :, 1], part[:, :, 0])
    b1 = np.minimum(l2[:, :, 0], l2[:, :, 1])
    b2 = np.maximum(l2[:, :, 0], l2[:, :, 1])
    return b1, a1, b2


def local_search(inst: Instance, X0: np.ndarray, max_iter: int = 5000, pair_candidates: int = 40,
                 time_limit: float = 60.0) -> HeuristicResult:
    """Best-improvement local search on a feasible placement.

    Moves per server n: add a video that fits; swap one stored video for one that fits in the freed space (1-1);
    swap two stored videos for one (2-1, among the `pair_candidates` stored videos whose removal costs least).
    The 2-1 and 1-1 moves repair the classic weak point of ratio greedy for knapsacks (a small video blocks a large,
    more valuable one). Deltas are exact: adding or removing a video only changes the latency of that video's
    requests. Stops at a local optimum (no improving move), after max_iter moves or after time_limit seconds."""
    t0 = time.perf_counter()
    X = np.asarray(X0, dtype=bool).copy()
    lam, size = inst.demand, inst.size
    free = inst.capacity - size @ X.astype(float)
    by_size = np.argsort(size, kind="stable")
    sizes_sorted = size[by_size]
    eps = 1e-10                                   # demand sums to 1: deltas are in ms of mean latency
    moves = {"add": 0, "swap11": 0, "swap21": 0}
    it = 0
    for it in range(max_iter):
        if time.perf_counter() - t0 > time_limit:
            break
        b1, a1, b2 = _best_and_second(inst, X)
        best = (-eps, None)
        for n in range(inst.n_servers):
            gain = (lam * np.maximum(b1 - inst.d[:, n][:, None], 0.0)).sum(axis=0)           # (F,) add f on n
            loss = (lam * np.where(a1 == n, b2 - b1, 0.0)).sum(axis=0)                      # (F,) drop f from n
            g_sorted = gain[by_size]
            # pref_idx[k]: position of the largest gain among the k+1 smallest videos (running argmax)
            at_max = g_sorted >= np.maximum.accumulate(g_sorted)
            pref_idx = np.maximum.accumulate(np.where(at_max, np.arange(len(g_sorted)), 0))

            def best_fit(room):
                k = np.searchsorted(sizes_sorted, np.asarray(room) + 1e-9, side="right") - 1
                ok = k >= 0
                kk = np.where(ok, k, 0)
                f = by_size[pref_idx[kk]]
                return np.where(ok, f, -1), np.where(ok, gain[f], 0.0)

            f, gval = best_fit(free[n])
            if f >= 0 and -gval < best[0]:
                best = (-float(gval), ("add", n, [], int(f)))
            stored = np.flatnonzero(X[:, n])
            if len(stored) == 0:
                continue
            fs, gs = best_fit(free[n] + size[stored])
            d11 = loss[stored] - gs
            k = int(np.argmin(d11))
            if fs[k] >= 0 and d11[k] < best[0]:
                best = (float(d11[k]), ("swap11", n, [int(stored[k])], int(fs[k])))
            cand = stored[np.argsort(loss[stored], kind="stable")[:pair_candidates]]
            if len(cand) >= 2:
                i, j = np.triu_indices(len(cand), 1)
                g1, g2 = cand[i], cand[j]
                fs, gs = best_fit(free[n] + size[g1] + size[g2])
                d21 = loss[g1] + loss[g2] - gs
                k = int(np.argmin(d21))
                if fs[k] >= 0 and d21[k] < best[0]:
                    best = (float(d21[k]), ("swap21", n, [int(g1[k]), int(g2[k])], int(fs[k])))
        if best[1] is None:
            break
        kind, n, out, f = best[1]
        for g in out:
            X[g, n] = False
            free[n] += size[g]
        X[f, n] = True
        free[n] -= size[f]
        moves[kind] += 1
    else:
        it = max_iter
    return HeuristicResult(X, time.perf_counter() - t0, {"moves": moves, "iterations": it})


def greedy_plus(inst: Instance, search: bool = True, **ls_kwargs) -> HeuristicResult:
    """Best of the ratio greedy and the unit-cost greedy, each followed by local search (search=True).

    For a single knapsack, taking the better of the two greedy solutions is the classic fix that gives a constant
    factor (Khuller et al. 1999; Leskovec et al. 2007); with one knapsack per server we claim no guarantee and
    measure the effect instead (experiment E7)."""
    t0 = time.perf_counter()
    best_X, best_val, info = None, np.inf, {}
    for per_gb in (True, False):
        X = greedy(inst, per_gb=per_gb).X
        if search:
            ls = local_search(inst, X, **ls_kwargs)
            X, info[f"ls_{'ratio' if per_gb else 'unit'}"] = ls.X, ls.info
        val = float((inst.demand * served_latency(inst, X)).sum())
        if val < best_val - 1e-15:
            best_X, best_val, info["start"] = X, val, "ratio" if per_gb else "unit"
    return HeuristicResult(best_X, time.perf_counter() - t0, info)
