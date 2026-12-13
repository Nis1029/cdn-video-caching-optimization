"""E6 - Value of the model: simple placement rules vs. the optimized placement over a range of disk capacities.

|F| = 500, |N| = 5, capacity per server from 1 % to 20 % of the catalogue. Reference = LP bound (lower bound on
latency). The MILP is not run here: it is not proven optimal at |F| = 500 within 300 s (E1).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.common import (METHOD_COLOR, METHOD_LABEL, RESULTS, base_row, parser, run_method, save_fig,
                                setup_style, write_csv)
from src.data import generate_instance

CAPS = [0.01, 0.02, 0.05, 0.10, 0.20]
METHODS = ["lp", "greedy", "sa", "local", "popular", "random"]


def run(quick: bool = False, seeds: int = 5) -> pd.DataFrame:
    seeds = 1 if quick else seeds
    F = 100 if quick else 500
    rows = []
    for cap in CAPS:
        for seed in range(seeds):
            inst = generate_instance(n_videos=F, n_servers=5, cap_frac=cap, seed=seed)
            g = None
            for m in METHODS:
                r = run_method(inst, m, seed=seed, warm=g, time_limit=30 if quick else 300)
                if m == "greedy":
                    g = r["X"]
                rows.append({**base_row(inst), **r})
            print(f"E6 cap={cap} seed={seed} done", flush=True)
    df = pd.DataFrame(rows).drop(columns=["X", "duals"], errors="ignore")
    key = ["cap_frac", "seed"]
    lp = df[df.method == "lp"].set_index(key).latency_ms.rename("lp")
    df = df.join(lp, on=key)
    df["gap_lp_pct"] = 100 * (df.latency_ms - df.lp) / df.lp
    df["reduction_pct"] = 100 * (df.no_cache_ms - df.latency_ms) / df.no_cache_ms
    write_csv(df.to_dict("records"), "e6_baselines.csv")
    s = df.groupby(["cap_frac", "method"]).agg(latency_ms=("latency_ms", "mean"), hit_ratio=("hit_ratio", "mean"),
                                              gap_lp_pct=("gap_lp_pct", "mean"),
                                              gap_lp_max=("gap_lp_pct", "max"),
                                              reduction_pct=("reduction_pct", "mean"),
                                              runtime_s=("runtime_s", "mean"),
                                              n_optimal=("status", lambda x: int((x == "optimal").sum())),
                                              runs=("seed", "count")).reset_index()
    write_csv(s.to_dict("records"), "e6_summary.csv")
    return df


def plot(df: pd.DataFrame | None = None):
    setup_style()
    import matplotlib.pyplot as plt
    df = pd.read_csv(RESULTS / "e6_baselines.csv") if df is None else df
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.3))
    for m in ["greedy", "local", "popular", "random"]:
        s = df[df.method == m].groupby("cap_frac")
        axes[0].plot(100 * s.latency_ms.mean().index, s.latency_ms.mean(), "-o", ms=3, lw=1, color=METHOD_COLOR[m],
                     label=METHOD_LABEL[m])
        if m != "milp_highs":
            axes[1].plot(100 * s.gap_lp_pct.mean().index, s.gap_lp_pct.mean(), "-o", ms=3, lw=1,
                         color=METHOD_COLOR[m], label=METHOD_LABEL[m])
    lp = df[df.method == "lp"].groupby("cap_frac").latency_ms.mean()
    axes[0].plot(100 * lp.index, lp, ":", color=METHOD_COLOR["lp"], label="LP bound")
    nc = df.groupby("cap_frac").no_cache_ms.mean()
    axes[0].axhline(nc.mean(), color="black", lw=0.6, ls="--")
    axes[0].text(100 * nc.index.min(), nc.mean() + 0.5, "no cache (origin only)", fontsize=6)
    axes[0].set_ylabel("mean latency per request (ms)")
    axes[1].set_ylabel("latency above LP bound (%)")
    axes[1].set_yscale("symlog", linthresh=1)
    for ax in axes:
        ax.set_xlabel("capacity per server (% of catalogue)")
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"])
    axes[0].legend(frameon=False, fontsize=6, loc="lower left")
    save_fig(fig, "e6_baselines.pdf")


if __name__ == "__main__":
    a = parser(__doc__).parse_args()
    plot(None if a.plot else run(a.quick, a.seeds or 5))
