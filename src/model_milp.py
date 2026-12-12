"""MILP (branch and bound with CBC) and its LP relaxation, in the savings form of docs/model.md.

    max  sum g[r,f,n] * y[r,f,n]
    s.t. sum_n y[r,f,n] <= 1          (r, f)          -- "serve"
         y[r,f,n] <= x[f,n]           (r, f, n)       -- "link"
         sum_f s[f] x[f,n] <= C[n]    (n)             -- "cap"
         x binary (relax=False) or x in [0, 1] (relax=True), y in [0, 1]

with g[r,f,n] = lambda[r,f] * (d0[r] - d[r,n]), only for lambda > 0 and d[r,n] < d0[r].
Mean latency = L0 - savings. The dual of "cap" (LP only) is the marginal latency reduction per extra GB on server n.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pulp

from src.data import Instance
from src.evaluate import evaluate, no_cache_latency

# Demand shares are tiny (sum = 1 over |R||F| pairs); scale the objective so coefficients are well above solver
# tolerances. Reported values are divided back.
OBJ_SCALE = 1e4


@dataclass
class MilpResult:
    status: str                    # "optimal", "time_limit" (feasible, not proven optimal), "infeasible", ...
    latency_ms: float              # MILP: evaluated latency of the integer placement; LP: lower bound on latency
    X: np.ndarray | None           # MILP: boolean placement (F, N); LP: fractional x values
    runtime_s: float               # build + solve
    solve_s: float
    n_binary: int
    n_continuous: int
    n_constraints: int
    duals: np.ndarray | None = None  # LP only: d(latency reduction)/d(C_n), ms per GB, shape (N,)
    info: dict = field(default_factory=dict)


def _solver(name: str, time_limit: float | None, msg: bool, warm: bool, gap_rel: float):
    if name == "cbc":
        return pulp.PULP_CBC_CMD(msg=msg, timeLimit=time_limit, gapRel=gap_rel, warmStart=warm)
    if name == "highs":  # HiGHS through highspy: used for comparison only (PuLP does not return its duals)
        return pulp.HiGHS(msg=msg, timeLimit=time_limit, gapRel=gap_rel, threads=1)
    raise ValueError(name)


def solve(inst: Instance, relax: bool = False, time_limit: float | None = 300.0, msg: bool = False,
          warm_start: np.ndarray | None = None, solver: str = "cbc", gap_rel: float = 1e-6,
          aggregated: bool = False) -> MilpResult:
    """Solve the MILP (relax=False) or its LP relaxation (relax=True).

    aggregated=True replaces the per-region linking constraints y[r,f,n] <= x[f,n] by the weaker
    sum_r y[r,f,n] <= |R| x[f,n] (same integer solutions, weaker LP relaxation; used only in experiment E0)."""
    t0 = time.perf_counter()
    F, N, R = inst.n_videos, inst.n_servers, inst.n_regions
    useful = inst.d < inst.d0[:, None]                      # (R, N)
    prob = pulp.LpProblem("cdn_placement", pulp.LpMaximize)

    cat = pulp.LpContinuous if relax else pulp.LpBinary
    x = [[pulp.LpVariable(f"x_{f}_{n}", 0, 1, cat) for n in range(N)] for f in range(F)]
    if warm_start is not None and not relax:
        for f in range(F):
            for n in range(N):
                x[f][n].setInitialValue(int(warm_start[f, n]))

    obj_terms = []
    n_cont = 0
    agg: dict[tuple[int, int], list] = {}
    for r in range(R):
        srv = np.flatnonzero(useful[r])
        if len(srv) == 0:
            continue
        for f in np.flatnonzero(inst.demand[r] > 0):
            lam = inst.demand[r, f]
            ys = []
            if warm_start is not None and not relax:   # serve (r, f) from the closest server holding f
                holding = [n for n in srv if warm_start[f, n]]
                warm_n = min(holding, key=lambda n: inst.d[r, n]) if holding else -1
            for n in srv:
                y = pulp.LpVariable(f"y_{r}_{f}_{n}", 0, 1)
                if warm_start is not None and not relax:
                    y.setInitialValue(1 if n == warm_n else 0)
                ys.append(y)
                obj_terms.append((y, OBJ_SCALE * lam * (inst.d0[r] - inst.d[r, n])))
                if aggregated:
                    agg.setdefault((f, n), []).append(y)
                else:
                    prob += y <= x[f][n], f"link_{r}_{f}_{n}"
            n_cont += len(ys)
            if len(ys) > 1:
                prob += pulp.lpSum(ys) <= 1, f"serve_{r}_{f}"
    prob += pulp.LpAffineExpression(obj_terms)
    for (f, n), ys in agg.items():
        prob += pulp.lpSum(ys) <= R * x[f][n], f"link_{f}_{n}"
    for n in range(N):
        prob += pulp.lpSum(inst.size[f] * x[f][n] for f in range(F)) <= float(inst.capacity[n]), f"cap_{n}"

    t1 = time.perf_counter()
    prob.solve(_solver(solver, time_limit, msg, warm_start is not None and not relax, gap_rel))
    t2 = time.perf_counter()

    L0 = no_cache_latency(inst)
    status_map = {pulp.LpSolutionOptimal: "optimal", pulp.LpSolutionIntegerFeasible: "time_limit",
                  pulp.LpSolutionInfeasible: "infeasible", pulp.LpSolutionUnbounded: "unbounded",
                  pulp.LpSolutionNoSolutionFound: "no_solution"}
    status = status_map.get(prob.sol_status, str(prob.sol_status))
    xv = np.array([[x[f][n].varValue or 0.0 for n in range(N)] for f in range(F)])

    res = MilpResult(status=status, latency_ms=float("nan"), X=None, runtime_s=t2 - t0, solve_s=t2 - t1,
                     n_binary=0 if relax else F * N, n_continuous=n_cont + (F * N if relax else 0),
                     n_constraints=len(prob.constraints))
    if status not in ("optimal", "time_limit"):
        return res
    if relax:
        res.X = xv
        res.latency_ms = L0 - pulp.value(prob.objective) / OBJ_SCALE
        res.duals = np.array([prob.constraints[f"cap_{n}"].pi for n in range(N)], dtype=float) / OBJ_SCALE
    else:
        res.X = xv > 0.5
        res.latency_ms = evaluate(inst, res.X).latency_ms
        res.info["solver_latency_ms"] = L0 - pulp.value(prob.objective) / OBJ_SCALE
        if solver == "highs":  # HiGHS minimizes -savings; its dual bound gives a lower bound on latency
            res.info["bound_latency_ms"] = L0 + prob.solverModel.getInfo().mip_dual_bound / OBJ_SCALE
    return res
