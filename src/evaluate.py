"""Reference evaluator and brute force. Every method is scored with `evaluate`, so all results share one scale.

A placement is a boolean matrix X of shape (F, N): X[f, n] = video f is stored on server n.
Given X, each request (r, f) is served by the lowest-latency server that holds f, or by the origin.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from src.data import Instance

TOL = 1e-9


@dataclass
class Evaluation:
    latency_ms: float      # mean latency per request (demand-weighted), ms
    hit_ratio: float       # share of requests served by an edge server
    saving_ms: float       # latency_ms(no cache) - latency_ms
    feasible: bool         # capacities respected
    used_gb: np.ndarray    # (N,) disk used per server


def served_latency(inst: Instance, X: np.ndarray) -> np.ndarray:
    """(R, F) latency of each request under placement X."""
    X = np.asarray(X, dtype=bool)
    # d[r, n] where f is on n, inf otherwise -> min over n, compared with the origin
    edge = np.where(X[None, :, :], inst.d[:, None, :], np.inf).min(axis=2)
    return np.minimum(edge, inst.d0[:, None])


def no_cache_latency(inst: Instance) -> float:
    """Mean latency when every request goes to the origin (the constant L_0 of the savings form)."""
    return float((inst.demand * inst.d0[:, None]).sum())


def is_feasible(inst: Instance, X: np.ndarray) -> bool:
    used = inst.size @ np.asarray(X, dtype=float)
    return bool(np.all(used <= inst.capacity + 1e-6))


def evaluate(inst: Instance, X: np.ndarray) -> Evaluation:
    X = np.asarray(X, dtype=bool)
    lat = served_latency(inst, X)
    mean = float((inst.demand * lat).sum())
    hit = float(inst.demand[lat < inst.d0[:, None] - TOL].sum())
    used = inst.size @ X.astype(float)
    return Evaluation(mean, hit, no_cache_latency(inst) - mean, is_feasible(inst, X), used)


def brute_force(inst: Instance) -> tuple[float, np.ndarray]:
    """Exact optimum by enumerating every feasible placement (only for tiny instances, F*N <= ~16)."""
    F, N = inst.n_videos, inst.n_servers
    if F * N > 20:
        raise ValueError("brute force is only meant for F*N <= 20")
    # per server, enumerate subsets that fit; the product over servers is the feasible set
    per_server = []
    for n in range(N):
        fits = [s for s in itertools.product([False, True], repeat=F)
                if inst.size @ np.array(s, dtype=float) <= inst.capacity[n] + 1e-6]
        per_server.append(fits)
    best, best_X = np.inf, None
    for combo in itertools.product(*per_server):
        X = np.array(combo, dtype=bool).T
        val = float((inst.demand * served_latency(inst, X)).sum())
        if val < best - 1e-12:
            best, best_X = val, X
    return best, best_X
