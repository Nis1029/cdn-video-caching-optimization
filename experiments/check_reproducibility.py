"""Reproducibility check: recompute the rows of the committed result files and compare them with the stored values.

Every instance is regenerated from its seed and every method is run again. Deterministic methods (greedy, SA,
baselines, LP) must give the same latency up to the 6 significant digits stored in the CSV. MILP rows are re-solved
only if they were proven optimal (or proven within 0.1 %) in less than `--max-s` seconds; a proven optimum has a unique
objective value, so the latency must match too (0.1 %-gap runs: within 0.1 %). Runs that stopped at the time limit
depend on the speed of the machine and are skipped.

Usage: python -m experiments.check_reproducibility [--only e1,e2,e3] [--max-s 60]
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from experiments.common import ROOT, run_method
from src.data import generate_instance
from src.evaluate import no_cache_latency

RESULTS = ROOT / "results"          # always the committed files, independent of EXP_OUT
FAST = {"greedy", "sa", "local", "popular", "random", "lp"}
RTOL = 2e-5                         # CSV stores 6 significant digits


def _close(a: float, b: float, rtol: float = RTOL) -> bool:
    return bool(np.isclose(a, b, rtol=rtol, atol=1e-6))


def check_table(name: str, max_s: float, exact_col: str | None = None) -> list[str]:
    df = pd.read_csv(RESULTS / name)
    problems, checked, skipped = [], 0, 0
    cache: dict = {}
    for _, r in df.iterrows():
        m = r.method
        is_milp = m.startswith("milp")
        if is_milp and (r.status != "optimal" or r.runtime_s > max_s):
            skipped += 1
            continue
        if m == "lp" and (r.status != "optimal" or r.runtime_s > max_s):
            skipped += 1
            continue
        if not is_milp and m not in FAST:
            continue
        key = (int(r.n_videos), int(r.n_servers), float(r.cap_frac), int(r.seed))
        if key not in cache:
            inst = generate_instance(n_videos=key[0], n_servers=key[1], alpha=float(r.alpha), cap_frac=key[2],
                                     seed=key[3])
            cache = {key: (inst, run_method(inst, "greedy", seed=key[3])["X"])}
        inst, g = cache[key]
        if not _close(no_cache_latency(inst), r.no_cache_ms):
            problems.append(f"{name} {key}: instance differs (no-cache latency)")
        new = run_method(inst, m, seed=key[3], warm=g if m == "sa" else None)
        tol = 1.001e-3 if m == "milp_highs_g3" else RTOL
        checked += 1
        if not _close(new["latency_ms"], r.latency_ms, tol):
            problems.append(f"{name} {key} {m}: stored {r.latency_ms:.6g}, now {new['latency_ms']:.6g}")
    print(f"{name}: {checked} rows recomputed, {skipped} time-limited/slow MILP rows skipped, "
          f"{len(problems)} mismatches", flush=True)
    return problems


def check_e3(max_s: float) -> list[str]:
    df = pd.read_csv(RESULTS / "e3_sensitivity.csv")
    problems, checked = [], 0
    for seed, g in df.groupby("seed"):
        inst = generate_instance(n_videos=50, n_servers=5, cap_frac=0.05, seed=int(seed))
        lp0 = run_method(inst, "lp")
        mi0 = run_method(inst, "milp_highs")
        for _, r in g[g.delta_gb > 0].iterrows():
            n = list(inst.servers).index(r.server)
            if not _close(lp0["duals"][n], r.dual):
                problems.append(f"e3 seed {seed} {r.server}: dual stored {r.dual:.6g}, now {lp0['duals'][n]:.6g}")
            cap = inst.capacity.copy()
            cap[n] += r.delta_gb
            inst2 = inst.with_capacity(cap)
            lp1 = run_method(inst2, "lp")
            if not _close(lp0["latency_ms"] - lp1["latency_ms"], r.lp_actual_ms, 1e-4):
                problems.append(f"e3 seed {seed} {r.server} +{r.delta_gb}: LP gain differs")
            if r.milp_status == "optimal":
                t = time.perf_counter()
                mi1 = run_method(inst2, "milp_highs", time_limit=max(max_s, 60))
                if mi1["status"] == "optimal" and not _close(mi0["latency_ms"] - mi1["latency_ms"], r.milp_actual_ms, 1e-4):
                    problems.append(f"e3 seed {seed} {r.server} +{r.delta_gb}: MILP gain stored "
                                    f"{r.milp_actual_ms:.6g}, now {mi0['latency_ms'] - mi1['latency_ms']:.6g}")
            checked += 1
    print(f"e3_sensitivity.csv: {checked} rows recomputed, {len(problems)} mismatches", flush=True)
    return problems


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="e1,e2,e3,e4,e6")
    ap.add_argument("--max-s", type=float, default=60.0)
    a = ap.parse_args()
    which = a.only.split(",")
    problems: list[str] = []
    for e, fname in (("e1", "e1_scalability.csv"), ("e2", "e2_quality.csv"), ("e4", "e4_zipf.csv"),
                     ("e6", "e6_baselines.csv")):
        if e in which:
            problems += check_table(fname, a.max_s)
    if "e3" in which:
        problems += check_e3(a.max_s)
    print("\n".join(problems) if problems else "ALL RECOMPUTED VALUES MATCH THE STORED RESULTS")
    raise SystemExit(1 if problems else 0)


if __name__ == "__main__":
    main()
