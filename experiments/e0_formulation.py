"""E0 - Formulation strength: LP bound of the disaggregated linking constraints (y[r,f,n] <= x[f,n], used everywhere)
vs. the aggregated version (sum_r y[r,f,n] <= |R| x[f,n]). Both have the same integer optimum."""

from __future__ import annotations

import pandas as pd

from experiments.common import parser, write_csv
from src.data import generate_instance
from src.model_milp import solve


def run(quick: bool = False, seeds: int = 5) -> pd.DataFrame:
    rows = []
    for seed in range(2 if quick else seeds):
        inst = generate_instance(n_videos=50, n_servers=5, seed=seed)
        opt = solve(inst, solver="highs")
        for agg in (False, True):
            lp = solve(inst, relax=True, aggregated=agg)
            rows.append(dict(seed=seed, formulation="aggregated" if agg else "disaggregated", lp_ms=lp.latency_ms,
                             opt_ms=opt.latency_ms, opt_status=opt.status, n_constraints=lp.n_constraints,
                             lp_gap_pct=100 * (opt.latency_ms - lp.latency_ms) / opt.latency_ms))
            print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    write_csv(df.to_dict("records"), "e0_formulation.csv")
    return df


def plot(df=None):
    pass   # reported as numbers in the text


if __name__ == "__main__":
    a = parser(__doc__).parse_args()
    if not a.plot:
        run(a.quick, a.seeds or 5)
