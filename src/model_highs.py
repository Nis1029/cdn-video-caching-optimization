"""The same MILP / LP relaxation as src/model_milp.py, built directly for HiGHS (highspy) with numpy arrays.

Why a second builder (docs/decisions.md D15):
- PuLP builds the model in Python loops, which dominates the runtime on large instances (|F||N||R| up to 10^6
  assignment variables), and its HiGHS interface accepts neither a warm start nor returns duals.
- Here the constraint matrix is assembled in CSR form with vectorized numpy, a feasible start (e.g. the greedy
  placement) can be passed with `warm_start`, and the LP relaxation returns the capacity duals from HiGHS.

Formulation (savings form, identical to src/model_milp.py, disaggregated linking constraints):

    max  sum g[r,f,n] y[r,f,n]                    g = lambda[r,f] (d0[r] - d[r,n]),  only lambda > 0, d < d0
    s.t. sum_n y[r,f,n] <= 1          (r, f)
         y[r,f,n] - x[f,n] <= 0       (r, f, n)
         sum_f s[f] x[f,n] <= C[n]    (n)
         x binary (or in [0, 1] for relax=True), y in [0, 1]

HiGHS minimizes, so the cost vector is -OBJ_SCALE * g. Results are scored with the common evaluator.
"""

from __future__ import annotations

import time

import highspy
import numpy as np

from src.data import Instance
from src.evaluate import evaluate, no_cache_latency
from src.model_milp import OBJ_SCALE, MilpResult


def _assignment_index(inst: Instance):
    """Flat arrays (r, f, n, g) of the assignment variables y[r,f,n] that can be useful."""
    useful = inst.d < inst.d0[:, None]                                  # (R, N)
    mask = (inst.demand > 0)[:, :, None] & useful[:, None, :]           # (R, F, N)
    r, f, n = np.nonzero(mask)
    g = inst.demand[r, f] * (inst.d0[r] - inst.d[r, n])
    return r, f, n, g


def build(inst: Instance, relax: bool = False):
    """Return (HighsLp, index arrays). Column order: x[f,n] (f-major), then y in `_assignment_index` order."""
    F, N, R = inst.n_videos, inst.n_servers, inst.n_regions
    r, f, n, g = _assignment_index(inst)
    nx, ny = F * N, len(g)
    x_col = f * N + n                                                    # x column linked to each y
    y_col = nx + np.arange(ny)

    # rows: [link (ny)] [serve (#(r,f) pairs)] [cap (N)]
    pair = r * F + f
    pair_ids, pair_row = np.unique(pair, return_inverse=True)
    n_serve = len(pair_ids)
    link_rows = np.arange(ny)
    serve_rows = ny + pair_row
    cap_row0 = ny + n_serve

    rows = np.concatenate([link_rows, link_rows, serve_rows, cap_row0 + np.tile(np.arange(N), F)])
    cols = np.concatenate([y_col, x_col, y_col, np.arange(nx)])
    vals = np.concatenate([np.ones(ny), -np.ones(ny), np.ones(ny), np.repeat(inst.size.astype(float), N)])
    order = np.lexsort((cols, rows))
    rows, cols, vals = rows[order], cols[order], vals[order]
    n_rows = cap_row0 + N
    start = np.zeros(n_rows + 1, dtype=np.int64)
    np.add.at(start, rows + 1, 1)
    start = np.cumsum(start)

    lp = highspy.HighsLp()
    lp.num_col_ = nx + ny
    lp.num_row_ = n_rows
    lp.col_cost_ = np.concatenate([np.zeros(nx), -OBJ_SCALE * g])
    lp.col_lower_ = np.zeros(nx + ny)
    lp.col_upper_ = np.ones(nx + ny)
    lp.row_lower_ = np.full(n_rows, -highspy.kHighsInf)
    lp.row_upper_ = np.concatenate([np.zeros(ny), np.ones(n_serve), inst.capacity.astype(float)])
    lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
    lp.a_matrix_.start_ = start.astype(np.int32)
    lp.a_matrix_.index_ = cols.astype(np.int32)
    lp.a_matrix_.value_ = vals
    lp.a_matrix_.num_col_ = nx + ny
    lp.a_matrix_.num_row_ = n_rows
    if not relax:
        lp.integrality_ = [highspy.HighsVarType.kInteger] * nx + [highspy.HighsVarType.kContinuous] * ny
    return lp, dict(r=r, f=f, n=n, nx=nx, ny=ny, cap_row0=cap_row0)


def start_vector(inst: Instance, X: np.ndarray, idx: dict) -> np.ndarray:
    """Full column vector for a placement X: each request is served by the closest server that holds the video."""
    X = np.asarray(X, dtype=bool)
    r, f, n = idx["r"], idx["f"], idx["n"]
    held = np.where(X[None, :, :], inst.d[:, None, :], np.inf)          # (R, F, N)
    best = held.argmin(axis=2)
    has = np.isfinite(held.min(axis=2)) & (held.min(axis=2) < inst.d0[:, None])
    y = (has[r, f] & (best[r, f] == n)).astype(float)
    return np.concatenate([X.astype(float).ravel(), y])


def solve(inst: Instance, relax: bool = False, time_limit: float | None = 300.0, gap_rel: float = 1e-6,
          warm_start: np.ndarray | None = None, threads: int = 1, msg: bool = False) -> MilpResult:
    """Solve the MILP (relax=False) or the LP relaxation (relax=True) with HiGHS.

    warm_start: a feasible placement (F, N) passed to HiGHS as the first incumbent (MILP only).
    LP: `duals` are the capacity shadow prices in ms of latency saved per extra GB (>= 0)."""
    t0 = time.perf_counter()
    lp, idx = build(inst, relax)
    h = highspy.Highs()
    h.setOptionValue("output_flag", bool(msg))
    h.setOptionValue("threads", int(threads))
    if time_limit is not None:
        h.setOptionValue("time_limit", float(time_limit))
    if not relax:
        h.setOptionValue("mip_rel_gap", float(gap_rel))
    h.passModel(lp)
    if warm_start is not None and not relax:
        sol = highspy.HighsSolution()
        sol.col_value = start_vector(inst, warm_start, idx).tolist()
        sol.value_valid = True
        h.setSolution(sol)
    t1 = time.perf_counter()
    h.run()
    t2 = time.perf_counter()

    ms = h.getModelStatus()
    info = h.getInfo()
    sol = h.getSolution()
    F, N = inst.n_videos, inst.n_servers
    have = sol.value_valid and len(sol.col_value) == lp.num_col_
    if ms == highspy.HighsModelStatus.kOptimal:
        status = "optimal"
    elif have and ms in (highspy.HighsModelStatus.kTimeLimit, highspy.HighsModelStatus.kInterrupt,
                         highspy.HighsModelStatus.kIterationLimit, highspy.HighsModelStatus.kSolutionLimit):
        status = "time_limit"          # feasible incumbent, optimality not proven (LP: not solved, value unusable)
    else:
        status = h.modelStatusToString(ms).lower().replace(" ", "_")

    res = MilpResult(status=status, latency_ms=float("nan"), X=None, runtime_s=t2 - t0, solve_s=t2 - t1,
                     n_binary=0 if relax else F * N, n_continuous=idx["ny"] + (F * N if relax else 0),
                     n_constraints=lp.num_row_)
    res.info["build_s"] = t1 - t0
    if status not in ("optimal", "time_limit") or not have:
        return res
    xv = np.asarray(sol.col_value[: idx["nx"]]).reshape(F, N)
    L0 = no_cache_latency(inst)
    if relax:
        if status != "optimal":        # an interrupted LP gives neither a bound nor duals
            return res
        res.X = xv
        res.latency_ms = L0 + info.objective_function_value / OBJ_SCALE
        cap = np.asarray(sol.row_dual[idx["cap_row0"]: idx["cap_row0"] + N])
        res.duals = -cap / OBJ_SCALE
    else:
        res.X = xv > 0.5
        res.latency_ms = evaluate(inst, res.X).latency_ms
        res.info["solver_latency_ms"] = L0 + info.objective_function_value / OBJ_SCALE
        res.info["bound_latency_ms"] = L0 + info.mip_dual_bound / OBJ_SCALE
        res.info["mip_gap"] = info.mip_gap
    return res
