"""E5 - Robustness: the placement is optimized for *estimated* popularity, but evaluated on the true popularity.

Two error sources:
  * sampling: the estimate is the empirical demand of a finite request log of M requests (multinomial sample);
  * drift: popularity changes after planning - a share of the videos gets a new, random global popularity rank.
Regret = latency of the plan made with the estimate minus latency of the plan made with the true demand (both
evaluated on the true demand). Medium instances (|F| = 500, |N| = 5), greedy as planner (it is within a few tenths of
a percent of the LP bound at this size, E2), local-popular as the simple-rule comparison.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.common import (METHOD_COLOR, METHOD_LABEL, RESULTS, mean_minmax, parser, save_fig, setup_style,
                                write_csv)
from src.data import generate_instance, sample_demand
from src.evaluate import evaluate, no_cache_latency
from src.heuristics import greedy, local_popular

LOG_SIZES = [10**3, 10**4, 10**5, 10**6]
DRIFTS = [0.0, 0.1, 0.25, 0.5, 1.0]


def drifted_demand(inst, share: float, rng: np.random.Generator) -> np.ndarray:
    """True demand after drift: a random `share` of the videos swap their popularity among themselves."""
    F = inst.n_videos
    moved = rng.choice(F, size=int(round(share * F)), replace=False)
    perm = np.arange(F)
    perm[moved] = rng.permutation(moved)
    d = inst.demand[:, perm]
    return d / d.sum()


def run(quick: bool = False, seeds: int = 10) -> pd.DataFrame:
    seeds = 2 if quick else seeds
    F = 100 if quick else 500
    rows = []
    for seed in range(seeds):
        inst = generate_instance(n_videos=F, n_servers=5, seed=seed)
        rng = np.random.default_rng(10_000 + seed)
        # (a) sampling error: plan on the empirical demand, evaluate on the true demand
        ideal = {m: evaluate(inst, fn(inst).X).latency_ms for m, fn in (("greedy", greedy), ("local", local_popular))}
        for M in LOG_SIZES:
            est = inst.with_demand(sample_demand(inst, M, rng))
            for m, fn in (("greedy", greedy), ("local", local_popular)):
                lat = evaluate(inst, fn(est).X).latency_ms
                rows.append(dict(kind="sampling", level=M, seed=seed, method=m, latency_ms=lat,
                                 ideal_ms=ideal["greedy"], no_cache_ms=no_cache_latency(inst)))
        # (b) drift: plan on the current demand, evaluate after popularity changed
        for share in DRIFTS:
            true = inst.with_demand(drifted_demand(inst, share, rng))
            ideal_true = evaluate(true, greedy(true).X).latency_ms
            for m, fn in (("greedy", greedy), ("local", local_popular)):
                lat = evaluate(true, fn(inst).X).latency_ms
                rows.append(dict(kind="drift", level=share, seed=seed, method=m, latency_ms=lat,
                                 ideal_ms=ideal_true, no_cache_ms=no_cache_latency(true)))
        print(f"E5 seed={seed} done", flush=True)
    df = pd.DataFrame(rows)
    df["regret_pct"] = 100 * (df.latency_ms - df.ideal_ms) / df.ideal_ms
    df["benefit_kept_pct"] = 100 * (df.no_cache_ms - df.latency_ms) / (df.no_cache_ms - df.ideal_ms)
    write_csv(df.to_dict("records"), "e5_robustness.csv")
    s = df.groupby(["kind", "level", "method"]).agg(regret_pct=("regret_pct", "mean"),
                                                    regret_max=("regret_pct", "max"),
                                                    benefit_kept_pct=("benefit_kept_pct", "mean")).reset_index()
    write_csv(s.to_dict("records"), "e5_summary.csv")
    return df


def plot(df: pd.DataFrame | None = None):
    setup_style()
    import matplotlib.pyplot as plt
    df = pd.read_csv(RESULTS / "e5_robustness.csv") if df is None else df
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.3))
    for ax, kind, xlabel in [(axes[0], "sampling", "request-log size M used for the estimate"),
                             (axes[1], "drift", "share of videos whose popularity changed")]:
        for m in ("greedy", "local"):
            s = df[(df.kind == kind) & (df.method == m)].groupby("level").regret_pct
            mean, err = mean_minmax(s)
            ax.errorbar(mean.index, mean, yerr=err, fmt="-o", ms=3, lw=1, capsize=2,
                        color=METHOD_COLOR[m], label=f"{METHOD_LABEL[m]} on estimate")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("latency above plan with true demand (%)")
    axes[0].set_xscale("log")
    axes[0].legend(frameon=False)
    save_fig(fig, "e5_robustness.pdf")


if __name__ == "__main__":
    a = parser(__doc__).parse_args()
    plot(None if a.plot else run(a.quick, a.seeds or 10))
